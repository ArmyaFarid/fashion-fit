from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter

# Label indices from mattmdjaga/segformer_b2_clothes:
# 0=Background, 1=Hat, 2=Hair, 3=Sunglasses, 4=Upper-clothes,
# 5=Skirt, 6=Pants, 7=Dress, 8=Belt, 9=Left-shoe, 10=Right-shoe,
# 11=Face, 12=Left-leg, 13=Right-leg, 14=Left-arm, 15=Right-arm,
# 16=Bag, 17=Scarf
_TORSO_LABELS      = [4, 7, 8, 17]   # Upper-clothes, Dress, Belt, Scarf
_ARM_LABELS        = [14, 15]         # Left-arm, Right-arm
_LOWER_BODY_LABELS = [5, 6, 12, 13]  # Skirt, Pants, Left-leg, Right-leg

_processor = None
_model = None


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
    _model = AutoModelForSemanticSegmentation.from_pretrained("mattmdjaga/segformer_b2_clothes")
    _model.eval()
    return _processor, _model


def generate_agnostic(
    person_image: Image.Image,
    fill_color: tuple[int, int, int] = (128, 128, 128),
    overdraw: bool = True,
) -> Image.Image:
    """
    Mask the upper-body clothing + arm region with fill_color.

    Pipeline:
      1. Segment torso labels + arm labels (morphological opening removes hands).
      2. Convex hull over all detected points → fills concave gaps between
         arms, torso and neck so the entire upper body becomes one solid blob.
      3. overdraw=True → extra outward dilation for full-edge coverage.
      4. Hard-clip at the lower-body (pants/skirt/legs) boundary so the mask
         never reaches the hands even after dilation.
    """
    import torch
    import torch.nn.functional as F

    processor, model = _load_model()

    image = person_image.convert("RGB")
    w, h = image.size

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits  # (1, C, H/4, W/4)

    seg = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    seg_map = seg.argmax(dim=1).squeeze(0).numpy()  # (H, W)

    # --- torso mask ---
    torso_mask = np.isin(seg_map, _TORSO_LABELS).astype(np.uint8) * 255

    # --- arm mask: opening removes thin hand/finger extremities ---
    arm_mask = np.isin(seg_map, _ARM_LABELS).astype(np.uint8) * 255
    if arm_mask.any():
        open_px     = max(8, w // 30)
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        arm_mask    = cv2.erode(arm_mask, open_kernel, iterations=1)
        arm_mask    = cv2.dilate(arm_mask, open_kernel, iterations=1)

    combined = cv2.bitwise_or(torso_mask, arm_mask)

    # --- convex hull: merge all upper-body fragments into one solid blob ---
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large = [c for c in contours if cv2.contourArea(c) > w * h * 0.005]
    if large:
        all_pts = np.vstack(large)
        hull    = cv2.convexHull(all_pts)
        cv2.fillConvexPoly(combined, hull, 255)

    # --- overdraw: expand outward so clothing edges are fully buried ---
    if overdraw:
        draw_px     = max(20, w // 14)
        draw_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (draw_px, draw_px))
        combined    = cv2.dilate(combined, draw_kernel, iterations=1)

    # --- hard clip at lower-body boundary (protects hands) ---
    lower_rows = np.where(np.isin(seg_map, _LOWER_BODY_LABELS).any(axis=1))[0]
    if len(lower_rows):
        waist_y            = int(lower_rows.min())
        combined[waist_y:] = 0

    mask   = Image.fromarray(combined, mode="L")
    blur_r = max(3, w // 50)
    mask   = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

    fill_layer = Image.new("RGB", (w, h), fill_color)
    return Image.composite(fill_layer, image, mask)
