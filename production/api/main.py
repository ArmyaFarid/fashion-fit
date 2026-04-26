from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from ..model.config import InferenceConfig
from ..model.inference import load_generator, run_inference
from ..preprocessing.pipeline import composite_result, pipeline as preprocess_pipeline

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
    yield
    _state.clear()


app = FastAPI(title="Fashion-Fit API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "device": _state.get("cfg", InferenceConfig()).device}


@app.post("/try-on")
async def try_on(
    person_image: UploadFile = File(...),
    cloth_image:  UploadFile = File(...),
):
    """
    Virtual try-on endpoint.

    Accepts two images (person + clothing).
    Pipeline:
      1. Preprocess — extract person onto clean background, generate agnostic,
         densepose, and cloth inputs.
      2. Inference  — Generator forward pass produces the try-on result.
      3. Composite  — paste result back onto the original scene background.

    Returns the final composite as JPEG.
    """
    person_pil = _read_image(person_image)
    cloth_pil  = _read_image(cloth_image)

    try:
        inputs = preprocess_pipeline(person_pil, cloth_pil)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {e}")

    try:
        result_clean = run_inference(
            _state["G"],
            _state["cfg"],
            agnostic=inputs["agnostic"],
            cloth=inputs["cloth"],
            dense_pose=inputs["dense_pose"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    # Composite the try-on result back onto the original scene background
    final = composite_result(
        result_clean,
        inputs["person_padded"],
        inputs["person_mask"],
    )

    return Response(content=_pil_to_jpeg_bytes(final), media_type="image/jpeg")
