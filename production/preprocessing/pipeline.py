from __future__ import annotations

from PIL import Image, ImageFilter

from .agnostic import generate_agnostic
from .cloth import remove_cloth_background
from .densepose import extract_dense_pose
from .pad import smart_pad
from .person import extract_person


def pipeline(person_image: Image.Image, cloth_image: Image.Image) -> dict[str, Image.Image]:
    """
    Full preprocessing pipeline.

    All heavy processing (background removal, segmentation, DensePose) runs on
    the ORIGINAL resolution images for maximum quality. smart_pad (pad + resize
    to 256×256) is applied only at the end, once per output, before feeding
    the model.

    Args:
        person_image : raw person photo (PIL RGB, any size)
        cloth_image  : raw clothing item photo (PIL RGB, any size)

    Returns a dict with:
        agnostic      — 256×256 RGB, clothing region masked with gray
        cloth         — 256×256 RGB, garment on white background
        dense_pose    — 256×256 RGB, DensePose IUV map
        person_padded — 256×256 RGB, original person on its padded background
                        (reference for compositing the result back)
        person_mask   — 256×256 L,   silhouette mask (255=person, 0=background)
    """
    person_image = person_image.convert("RGB")
    cloth_image  = cloth_image.convert("RGB")

    # ------------------------------------------------------------------
    # Phase 1 — all processing at ORIGINAL resolution
    # ------------------------------------------------------------------

    # 1a. Separate person from background; keep mask for later compositing
    person_clean, person_mask = extract_person(person_image)

    # 1b. Remove cloth background
    cloth_clean = remove_cloth_background(cloth_image)

    # 1c. Generate agnostic on the clean person (no background noise for SegFormer)
    agnostic = generate_agnostic(person_clean)

    # 1d. Extract DensePose on the clean person
    dense_pose = extract_dense_pose(person_clean)

    # ------------------------------------------------------------------
    # Phase 2 — pad + resize every output to 256×256 for the model
    # ------------------------------------------------------------------

    return {
        "agnostic":      smart_pad(agnostic),
        "cloth":         smart_pad(cloth_clean),
        "dense_pose":    smart_pad(dense_pose),
        "person_padded": smart_pad(person_image),   # original scene background
        "person_mask":   smart_pad(person_mask),    # silhouette at 256×256 (L mode)
    }


def composite_result(
    result: Image.Image,
    person_padded: Image.Image,
    person_mask: Image.Image,
    feather_radius: int = 3,
) -> Image.Image:
    """
    Paste the model try-on result back onto the original scene background.

    Args:
        result        : 256×256 model output (person wearing new clothes)
        person_padded : 256×256 original padded person image (contains background)
        person_mask   : 256×256 L silhouette mask (255=person)
        feather_radius: Gaussian blur radius to soften mask edges (default 3)

    Returns: 256×256 RGB composited image.
    """
    if feather_radius > 0:
        person_mask = person_mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))

    background = person_padded.copy()
    background.paste(result, mask=person_mask)
    return background
