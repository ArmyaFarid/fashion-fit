from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from ..model.config import InferenceConfig
from ..model.inference import load_generator, run_inference
from ..preprocessing.pipeline import composite_result, pipeline as preprocess_pipeline
from ..preprocessing.pad import smart_pad, unpad

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR  = Path(os.getenv("DATA_DIR", str(_BASE_DIR / "data")))

_SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = InferenceConfig()
    G, cfg = load_generator(cfg)
    _state["G"]   = G
    _state["cfg"] = cfg
    print(f"Generator loaded on {cfg.device}")

    # Ensure data sub-directories exist so StaticFiles doesn't crash
    for sub in ("image", "cloth", "agnostic", "dense-pose"):
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)

    yield
    _state.clear()


app = FastAPI(title="Fashion-Fit API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve dataset images as static files at /data/<folder>/<filename>
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {upload.filename}")


def _pil_to_jpeg_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _list_images(folder: str) -> list[dict]:
    d = DATA_DIR / folder
    if not d.exists():
        return []
    return [
        {"id": f.name, "url": f"/data/{folder}/{f.name}"}
        for f in sorted(d.iterdir())
        if f.is_file() and f.suffix.lower() in _SUPPORTED_EXT
    ]


# ---------------------------------------------------------------------------
# Routes — health
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "device": _state.get("cfg", InferenceConfig()).device}


# ---------------------------------------------------------------------------
# Routes — custom upload try-on
# ---------------------------------------------------------------------------

@app.post("/try-on")
async def try_on(
    person_image: UploadFile = File(...),
    cloth_image:  UploadFile = File(...),
):
    """
    Virtual try-on with user-uploaded images.
    Full preprocessing pipeline + inference + composite back onto original background.
    """
    person_pil = _read_image(person_image)
    cloth_pil  = _read_image(cloth_image)
    original_size = person_pil.size

    try:
        inputs = preprocess_pipeline(person_pil, cloth_pil)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {e}")

    try:
        result_clean = run_inference(
            _state["G"], _state["cfg"],
            agnostic=inputs["agnostic"],
            cloth=inputs["cloth"],
            dense_pose=inputs["dense_pose"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    final = composite_result(result_clean, inputs["person_padded"], inputs["person_mask"])
    final = unpad(final, original_size)
    return Response(content=_pil_to_jpeg_bytes(final), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Routes — dataset
# ---------------------------------------------------------------------------

@app.get("/dataset/models")
def dataset_models():
    """List available model (person) images from data/image/."""
    return _list_images("image")


@app.get("/dataset/clothes")
def dataset_clothes():
    """List available cloth images from data/cloth/."""
    return _list_images("cloth")


class DatasetTryOnRequest(BaseModel):
    model_id: str
    cloth_id: str


@app.post("/try-on/dataset")
async def try_on_dataset(req: DatasetTryOnRequest):
    """
    Virtual try-on using dataset images.

    Checks whether agnostic and densepose already exist for the selected model:
      - If YES → load them directly (fast path, no heavy preprocessing).
      - If NO  → run the full preprocessing pipeline, save results to
                 data/agnostic/ and data/dense-pose/ for future reuse.

    Cloth is taken from data/cloth/ as-is (assumed to already be on a clean
    background, consistent with VITON-HD dataset format).
    """
    # --- validate paths ---------------------------------------------------
    image_path    = DATA_DIR / "image"      / req.model_id
    cloth_path    = DATA_DIR / "cloth"      / req.cloth_id
    agnostic_path = DATA_DIR / "agnostic"   / req.model_id
    densepose_path= DATA_DIR / "dense-pose" / req.model_id

    if not image_path.exists():
        raise HTTPException(404, f"Model image not found: {req.model_id}")
    if not cloth_path.exists():
        raise HTTPException(404, f"Cloth image not found: {req.cloth_id}")

    G   = _state["G"]
    cfg = _state["cfg"]

    original_size = Image.open(image_path).size

    # --- fast path: all preprocessed data exists --------------------------
    if agnostic_path.exists() and densepose_path.exists():
        try:
            agnostic   = smart_pad(Image.open(agnostic_path).convert("RGB"))
            densepose  = smart_pad(Image.open(densepose_path).convert("RGB"))
            cloth      = smart_pad(Image.open(cloth_path).convert("RGB"))
            result     = run_inference(G, cfg, agnostic, cloth, densepose)
        except Exception as e:
            raise HTTPException(500, f"Inference failed: {e}")

        return Response(content=_pil_to_jpeg_bytes(unpad(result, original_size)), media_type="image/jpeg")

    # --- slow path: run full pipeline and cache ---------------------------
    try:
        person_img = Image.open(image_path).convert("RGB")
        cloth_img  = Image.open(cloth_path).convert("RGB")
        inputs     = preprocess_pipeline(person_img, cloth_img)
    except Exception as e:
        raise HTTPException(500, f"Preprocessing failed: {e}")

    # Cache agnostic and densepose so subsequent calls use the fast path.
    try:
        agnostic_path.parent.mkdir(parents=True, exist_ok=True)
        densepose_path.parent.mkdir(parents=True, exist_ok=True)
        inputs["agnostic"].save(str(agnostic_path))
        inputs["dense_pose"].save(str(densepose_path))
    except Exception:
        pass  # caching failure is non-fatal

    try:
        result_clean = run_inference(
            G, cfg,
            agnostic=inputs["agnostic"],
            cloth=inputs["cloth"],
            dense_pose=inputs["dense_pose"],
        )
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    final = composite_result(result_clean, inputs["person_padded"], inputs["person_mask"])
    final = unpad(final, original_size)
    return Response(content=_pil_to_jpeg_bytes(final), media_type="image/jpeg")
