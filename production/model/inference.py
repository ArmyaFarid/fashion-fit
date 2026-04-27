from __future__ import annotations

import io
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from .architecture import Generator
from .config import InferenceConfig

_GDRIVE_FILE_ID = "1TW3xTN5yk75pcsJujbXxSo4_B4o-FeNc"


def _download_checkpoint(dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown not installed — run: pip install gdown")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading checkpoint from Google Drive → {dest}")
    gdown.download(id=_GDRIVE_FILE_ID, output=str(dest), quiet=False)


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------

def _build_transform(cfg: InferenceConfig) -> T.Compose:
    return T.Compose([
        T.Resize((cfg.img_h, cfg.img_w)),
        T.ToTensor(),
        T.Normalize(mean=cfg.norm_mean, std=cfg.norm_std),
    ])


def _to_tensor(image: Image.Image, transform: T.Compose) -> torch.Tensor:
    """PIL RGB → (1, 3, H, W) tensor in [-1, 1]."""
    return transform(image.convert("RGB")).unsqueeze(0)


def _to_pil(tensor: torch.Tensor) -> Image.Image:
    """(1, 3, H, W) tensor in [-1, 1] → PIL RGB."""
    img = tensor.squeeze(0).cpu()
    img = (img * 0.5 + 0.5).clamp(0, 1)
    return T.ToPILImage()(img)


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

_GDRIVE_FILE_ID = "1TW3xTN5yk75pcsJujbXxSo4_B4o-FeNc"


def _download_checkpoint(dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown is required to auto-download the checkpoint: pip install gdown")

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading checkpoint from Google Drive → {dest} …")
    gdown.download(id=_GDRIVE_FILE_ID, output=str(dest), quiet=False)
    if not dest.exists():
        raise RuntimeError("Download completed but file not found — check the Google Drive link.")


def load_generator(cfg: InferenceConfig | None = None) -> tuple[Generator, InferenceConfig]:
    """Load Generator from checkpoint, auto-downloading from Google Drive if missing."""
    if cfg is None:
        cfg = InferenceConfig()

    ckpt_path = Path(cfg.checkpoint_path)
    if not ckpt_path.exists():
        _download_checkpoint(ckpt_path)

    G = Generator(cfg)

    # Temporarily remove the MPS deserializer so checkpoints saved on Apple Silicon
    # load cleanly on CPU-only environments (Linux / Docker).
    import torch.serialization as _ts
    _mps = [e for e in _ts._package_registry if "mps" in getattr(e[1], "__name__", "")]
    for e in _mps:
        _ts._package_registry.remove(e)
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu")
    finally:
        _ts._package_registry.extend(_mps)

    state_dict = checkpoint["G_state_dict"]

    # Strip DataParallel prefix if present
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

    G.load_state_dict(state_dict)
    G.to(cfg.device)
    G.eval()

    return G, cfg


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    G: Generator,
    cfg: InferenceConfig,
    agnostic: Image.Image,
    cloth: Image.Image,
    dense_pose: Image.Image,
) -> Image.Image:
    """
    Run a single forward pass.

    Inputs  : PIL RGB images (any size — will be resized to 256×256 internally)
    Output  : PIL RGB image at 256×256
    """
    transform = _build_transform(cfg)
    device = cfg.device

    t_agnostic    = _to_tensor(agnostic,    transform).to(device)
    t_cloth       = _to_tensor(cloth,       transform).to(device)
    t_dense_pose  = _to_tensor(dense_pose,  transform).to(device)

    with torch.no_grad():
        output = G(t_agnostic, t_cloth, t_dense_pose)

    return _to_pil(output)
