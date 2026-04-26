from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_CHECKPOINT_DIR   = Path(__file__).parent.parent / "checkpoints" / "densepose"
_CONFIGS_DIR      = _CHECKPOINT_DIR / "configs"

_BASE_CONFIG_URL  = "https://raw.githubusercontent.com/facebookresearch/detectron2/main/projects/DensePose/configs/Base-DensePose-RCNN-FPN.yaml"
_CONFIG_URL       = "https://raw.githubusercontent.com/facebookresearch/detectron2/main/projects/DensePose/configs/densepose_rcnn_R_50_FPN_s1x.yaml"
_WEIGHTS_URL      = "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl"

_BASE_CONFIG_PATH = _CONFIGS_DIR / "Base-DensePose-RCNN-FPN.yaml"
_CONFIG_PATH      = _CONFIGS_DIR / "densepose_rcnn_R_50_FPN_s1x.yaml"
_WEIGHTS_PATH     = _CHECKPOINT_DIR / "model_final_162be9.pkl"

_predictor = None


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        mb = downloaded / 1_048_576
        total_mb = total_size / 1_048_576
        print(f"\r    {mb:.1f} / {total_mb:.1f} MB ({pct}%)", end="", flush=True)


def download_models() -> None:
    """Download DensePose config files and weights if not already present."""
    _CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    for url, path, label in [
        (_BASE_CONFIG_URL, _BASE_CONFIG_PATH, "base config"),
        (_CONFIG_URL,      _CONFIG_PATH,      "model config"),
    ]:
        if not path.exists():
            print(f"  [densepose] downloading {label}…")
            urllib.request.urlretrieve(url, path)
            print("  done.")

    if not _WEIGHTS_PATH.exists():
        print("  [densepose] downloading weights (~250 MB, first call only)…")
        urllib.request.urlretrieve(_WEIGHTS_URL, _WEIGHTS_PATH, _progress_hook)
        print()


def _load_predictor():
    global _predictor
    if _predictor is not None:
        return _predictor

    try:
        import torch
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from densepose import add_densepose_config
    except ImportError:
        raise ImportError(
            "detectron2 + densepose are required. Install with:\n"
            "  pip install 'git+https://github.com/facebookresearch/detectron2.git'\n"
            "  pip install 'git+https://github.com/facebookresearch/detectron2.git"
            "#subdirectory=projects/DensePose'\n"
        )

    download_models()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(str(_CONFIG_PATH))
    cfg.MODEL.WEIGHTS = str(_WEIGHTS_PATH)
    cfg.MODEL.DEVICE = device
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
    cfg.freeze()

    print(f"  [densepose] loading model on {device}…")
    _predictor = DefaultPredictor(cfg)
    return _predictor


def extract_dense_pose(person_image: Image.Image) -> Image.Image:
    """
    Extract a DensePose IUV fine-segmentation map from a person image.

    Uses detectron2's DensePoseResultsFineSegmentationVisualizer to produce
    the exact color palette used in VITON-HD training data:
      head/neck → yellow, torso → dark blue, arms/forearms → green,
      hands/lower → cyan, background → black.

    Config and weights are downloaded automatically on first call.
    Returns a 256×256 RGB image.
    """
    from densepose.vis.densepose_results import DensePoseResultsFineSegmentationVisualizer
    from densepose.vis.extractor import DensePoseResultExtractor

    predictor = _load_predictor()

    img_np  = np.array(person_image.convert("RGB"), dtype=np.uint8)
    img_bgr = img_np[:, :, ::-1].copy()  # RGB → BGR for detectron2

    outputs   = predictor(img_bgr)
    instances = outputs["instances"]

    H, W   = img_bgr.shape[:2]
    canvas = np.zeros((H, W, 3), dtype=np.uint8)  # black background (BGR)

    if len(instances) > 0 and instances.has("pred_densepose"):
        extractor    = DensePoseResultExtractor()
        densepose_data = extractor(instances)           # (results, boxes_xywh)
        visualizer   = DensePoseResultsFineSegmentationVisualizer()
        canvas       = visualizer.visualize(canvas, densepose_data)

    canvas_rgb = canvas[:, :, ::-1].copy()  # BGR → RGB for PIL
    return Image.fromarray(canvas_rgb, mode="RGB")
