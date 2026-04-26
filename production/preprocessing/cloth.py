from __future__ import annotations

import platform
import sys

from PIL import Image


def _detect_providers() -> list[str]:
    """Return onnxruntime execution providers in priority order for the current hardware."""
    providers = []

    # NVIDIA CUDA
    try:
        import torch
        if torch.cuda.is_available():
            providers.append("CUDAExecutionProvider")
    except ImportError:
        pass

    # Apple Silicon — CoreML (requires onnxruntime-silicon)
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        providers.append("CoreMLExecutionProvider")

    # CPU fallback — always available
    providers.append("CPUExecutionProvider")

    return providers


def _get_rembg_session():
    try:
        from rembg import new_session
    except ImportError:
        raise ImportError(
            "rembg is not installed.\n"
            "  Mac (Apple Silicon) : pip install rembg onnxruntime-silicon\n"
            "  NVIDIA GPU          : pip install rembg onnxruntime-gpu\n"
            "  CPU (any platform)  : pip install rembg onnxruntime\n"
        )

    providers = _detect_providers()
    active = providers[0].replace("ExecutionProvider", "")
    print(f"  [rembg] using provider: {active}")

    # new_session accepts providers kwarg; falls back gracefully if a provider is unavailable
    return new_session(providers=providers)


_session = None


def remove_cloth_background(cloth_image: Image.Image) -> Image.Image:
    """
    Remove background from a cloth image and return it on a pure white background.

    Auto-selects the best available backend:
      - NVIDIA GPU  → CUDAExecutionProvider
      - Apple Silicon → CoreMLExecutionProvider (if onnxruntime-silicon is installed)
      - CPU fallback  → CPUExecutionProvider
    """
    global _session
    from rembg import remove

    if _session is None:
        _session = _get_rembg_session()

    cloth_rgba = remove(cloth_image.convert("RGBA"), session=_session)

    white_bg = Image.new("RGB", cloth_rgba.size, (255, 255, 255))
    white_bg.paste(cloth_rgba, mask=cloth_rgba.split()[3])

    return white_bg
