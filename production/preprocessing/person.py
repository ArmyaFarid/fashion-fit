from __future__ import annotations

import platform

from PIL import Image

_session = None


def _detect_providers() -> list[str]:
    providers = []
    try:
        import torch
        if torch.cuda.is_available():
            providers.append("CUDAExecutionProvider")
    except ImportError:
        pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _get_session():
    global _session
    if _session is not None:
        return _session

    try:
        from rembg import new_session
    except ImportError:
        raise ImportError("rembg is required: pip install rembg onnxruntime")

    providers = _detect_providers()
    active = providers[0].replace("ExecutionProvider", "")
    print(f"  [person] using provider: {active}")
    # u2net_human_seg is trained specifically on human silhouettes
    _session = new_session("u2net_human_seg", providers=providers)
    return _session


def extract_person(person_image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Segment the person from the background using rembg (u2net_human_seg).

    Returns:
        person_clean : PIL RGB — person composited onto a plain white background.
        person_mask  : PIL L   — silhouette mask (255 = person, 0 = background),
                                 used later to composite the try-on result back
                                 onto the original scene.
    """
    from rembg import remove

    session  = _get_session()
    rgba     = remove(person_image.convert("RGBA"), session=session)
    mask     = rgba.split()[3]          # alpha channel → person silhouette

    white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
    white_bg.paste(rgba.convert("RGB"), mask=mask)

    return white_bg, mask
