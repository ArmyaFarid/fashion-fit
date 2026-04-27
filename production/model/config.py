import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class InferenceConfig:
    # Image — must match training exactly
    img_h: int = 256
    img_w: int = 256
    in_channels: int = 9        # agnostic(3) + cloth(3) + densepose(3)
    out_channels: int = 3

    # Architecture — must match checkpoint
    ngf: int = 64
    ndf: int = 64

    # Normalisation — must match training dataset transform
    norm_mean: tuple = (0.5, 0.5, 0.5)
    norm_std: tuple  = (0.5, 0.5, 0.5)

    # Runtime
    device: str = os.getenv("DEVICE", (
        "cuda" if __import__("torch").cuda.is_available() else
        "mps"  if __import__("torch").backends.mps.is_available() else
        "cpu"
    ))
    checkpoint_path: str = os.getenv(
        "CHECKPOINT_PATH",
        str(BASE_DIR / "checkpoints" / "model.pth"),
    )
