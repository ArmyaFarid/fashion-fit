from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter

# Labels from mattmdjaga/segformer_b2_clothes (ATR format):
# 0=Background  1=Hat       2=Hair        3=Sunglasses  4=Upper-clothes
# 5=Skirt       6=Pants     7=Dress       8=Belt        9=Left-shoe
# 10=Right-shoe 11=Face     12=Left-leg   13=Right-leg  14=Left-arm
# 15=Right-arm  16=Bag      17=Scarf
#
# VITON-HD Section 3.1 / Supplementary A.1:
#   MASK → upper_clothes (4), left_arm (14), right_arm (15)
#   KEEP → everything else: face, hair, hands, legs, pants, skirt, background
#
# NOTE: ATR arm labels (14, 15) include the hand/wrist region — there is no
# separate hand label in this model.  Hand preservation is handled explicitly
# below via MediaPipe Hands (primary) or a waist-clip fallback (secondary).
_MASK_LABELS       = [4, 14, 15]
_LOWER_BODY_LABELS = [5, 6, 12, 13]   # Skirt, Pants, Left-leg, Right-leg

_processor = None
_model     = None


def _load_model():
    global _processor, _model
    if _processor is not None:
        return _processor, _model

    try:
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
    except ImportError:
        raise ImportError("transformers is required: pip install transformers")

    print("  [agnostic] loading segformer_b2_clothes (first call only)…")
    _processor = SegformerImageProcessor.from_pretrained("mattmdjaga/segformer_b2_clothes")
    _model     = AutoModelForSemanticSegmentation.from_pretrained("mattmdjaga/segformer_b2_clothes")
    _model.eval()
    return _processor, _model


def _mediapipe_hand_mask(image_rgb: np.ndarray) -> np.ndarray:
    """
    Detect hand regions with MediaPipe Hands.
    Returns uint8 mask: 255 = hand pixel to protect, 0 = elsewhere.
    Returns all-zeros if mediapipe is not installed or no hands are found.
    """
    h, w = image_rgb.shape[:2]
    protection = np.zeros((h, w), dtype=np.uint8)

    try:
        from mediapipe.python.solutions import hands as mp_hands
    except ImportError:
        return protection

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3,
    ) as detector:
        result = detector.process(image_rgb)

    if not result.multi_hand_landmarks:
        return protection

    for hand_lms in result.multi_hand_landmarks:
        pts = np.array(
            [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms.landmark],
            dtype=np.int32,
        )
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(protection, hull, 255)

    # Dilate slightly so the full hand boundary is preserved after agnostic dilation
    pad    = max(15, w // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad, pad))
    return cv2.dilate(protection, kernel, iterations=1)


def _waist_clip(mask: np.ndarray, seg_map: np.ndarray) -> np.ndarray:
    """
    Geometric fallback: zero out the arm-label pixels below the lowest
    lower-body label row.  Leaves torso pixels (label 4) untouched.
    """
    lower_rows = np.where(np.isin(seg_map, _LOWER_BODY_LABELS).any(axis=1))[0]
    if not len(lower_rows):
        return mask

    waist_y = int(lower_rows.min())

    # Only clip arm-label pixels, not torso pixels
    torso_mask = (seg_map == 4).astype(np.uint8) * 255
    arm_region = cv2.bitwise_and(mask, cv2.bitwise_not(torso_mask))
    arm_region[waist_y:] = 0

    return cv2.bitwise_or(torso_mask, arm_region)


def generate_agnostic(
    person_image: Image.Image,
    fill_color: tuple[int, int, int] = (128, 128, 128),
    dilation_px: int = 15,
) -> Image.Image:
    """
    Generate the agnostic image following VITON-HD (Choi et al. 2021,
    Section 3.1 / Supplementary A.1).

    Masks upper_clothes + arms (labels 4, 14, 15) with gray (128,128,128).
    Face, hair, hands, legs and lower body are preserved pixel-perfect.

    Hand preservation strategy (SegFormer arm labels include hands):
      1. PRIMARY   — MediaPipe Hands: precise convex-hull mask around each
                     detected hand, subtracted from the arm mask before AND
                     after dilation so the expanding mask can never reclaim them.
      2. FALLBACK  — Waist clip: if mediapipe is unavailable, arm-label pixels
                     below the pants/skirt/legs boundary are zeroed out.

    Args:
        person_image : PIL RGB at any resolution (preprocessing runs at full res).
        fill_color   : RGB fill for masked region (default 128,128,128 = 0 in [-1,1]).
        dilation_px  : Dilation kernel size in pixels; VITON-HD uses ~10-15 px
                       on 768×1024 images — scale if your images are much larger.
    """
    import torch
    import torch.nn.functional as F

    processor, model = _load_model()

    image    = person_image.convert("RGB")
    w, h     = image.size
    image_np = np.array(image)

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits          # (1, C, H/4, W/4)

    seg     = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    seg_map = seg.argmax(dim=1).squeeze(0).numpy()   # (H, W) int64

    # Raw VITON-HD mask
    mask = np.isin(seg_map, _MASK_LABELS).astype(np.uint8) * 255

    # --- hand protection -------------------------------------------------
    hand_prot = _mediapipe_hand_mask(image_np)
    use_mediapipe = hand_prot.any()

    if use_mediapipe:
        # Subtract hand region before dilation
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(hand_prot))
    # --------------------------------------------------------------------

    # Dilate to cover clothing boundary pixels (VITON-HD: ~10-15 px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
    mask   = cv2.dilate(mask, kernel, iterations=1)

    # --- hand protection (post-dilation) ---------------------------------
    if use_mediapipe:
        # Re-subtract so dilation cannot reclaim hand pixels
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(hand_prot))
    else:
        # Geometric fallback: clip arm pixels below waist
        mask = _waist_clip(mask, seg_map)
    # --------------------------------------------------------------------

    # Soft edge for natural blending
    mask_pil = Image.fromarray(mask, mode="L")
    mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=2))

    fill_layer = Image.new("RGB", (w, h), fill_color)
    return Image.composite(fill_layer, image, mask_pil)
