"""
Direct model inference test using already-preprocessed images (training data format).
Bypasses the preprocessing pipeline entirely — just loads the three inputs and runs
the Generator forward pass.

Usage:
    python -m production.model.test_inference \
        --agnostic   path/to/agnostic.jpg \
        --cloth      path/to/cloth.jpg \
        --densepose  path/to/densepose.jpg \
        [--person    path/to/person.jpg]      # optional, included in strip only
        [--checkpoint path/to/model.pth]      # overrides CHECKPOINT_PATH env var
        [--out       ./model_test_output]

Expected input format (matches VITON-HD training data):
    agnostic  — 256×256 RGB, clothing region filled with gray (128,128,128)
    cloth     — 256×256 RGB, garment on white background
    densepose — 256×256 RGB, IUV body-part color map (black background)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw


def _save(image: Image.Image, path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"  ✓  {label:30s} → {path}")


def _strip(images: list[tuple[str, Image.Image]], size: int = 256) -> Image.Image:
    margin  = 8
    strip_w = (size + margin) * len(images) - margin
    strip   = Image.new("RGB", (strip_w, size + 24), (240, 240, 240))
    draw    = ImageDraw.Draw(strip)
    for i, (label, img) in enumerate(images):
        x = i * (size + margin)
        strip.paste(img.resize((size, size), Image.LANCZOS), (x, 24))
        draw.text((x + size // 2, 4), label, fill=(60, 60, 60), anchor="mt")
    return strip


def run_test(
    agnostic_path: str,
    cloth_path: str,
    densepose_path: str,
    person_path: str | None,
    checkpoint_path: str | None,
    out_dir: str,
) -> None:
    out = Path(out_dir)

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    print("\n[Loading inputs]")
    agnostic  = Image.open(agnostic_path).convert("RGB")
    cloth     = Image.open(cloth_path).convert("RGB")
    densepose = Image.open(densepose_path).convert("RGB")
    person    = Image.open(person_path).convert("RGB") if person_path else None

    for label, img, path in [
        ("agnostic",  agnostic,  agnostic_path),
        ("cloth",     cloth,     cloth_path),
        ("densepose", densepose, densepose_path),
    ]:
        print(f"  {label:12s}: {path}  ({img.size[0]}×{img.size[1]})")

    _save(agnostic,  out / "input_agnostic.jpg",  "agnostic")
    _save(cloth,     out / "input_cloth.jpg",      "cloth")
    _save(densepose, out / "input_densepose.jpg",  "densepose")

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    print("\n[Loading Generator]")
    import os
    if checkpoint_path:
        os.environ["CHECKPOINT_PATH"] = checkpoint_path

    from .inference import load_generator, run_inference
    t0 = time.perf_counter()
    G, cfg = load_generator()
    print(f"  device: {cfg.device}  |  elapsed: {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    print("\n[Running inference]")
    t0 = time.perf_counter()
    result = run_inference(G, cfg, agnostic, cloth, densepose)
    elapsed = time.perf_counter() - t0
    print(f"  elapsed: {elapsed:.2f}s")
    _save(result, out / "output.jpg", "try-on result")

    # ------------------------------------------------------------------
    # Summary strip
    # ------------------------------------------------------------------
    print("\n[Summary strip]")
    strip_imgs: list[tuple[str, Image.Image]] = []
    if person:
        strip_imgs.append(("person", person))
    strip_imgs += [
        ("agnostic",  agnostic),
        ("cloth",     cloth),
        ("densepose", densepose),
        ("result",    result),
    ]
    strip = _strip(strip_imgs)
    _save(strip, out / "summary_strip.jpg", "summary strip")

    print(f"\nAll outputs written to: {out.resolve()}")
    print("Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Generator inference on pre-processed images (no preprocessing pipeline)."
    )
    parser.add_argument("--agnostic",   required=True, help="Path to agnostic image (gray-masked torso)")
    parser.add_argument("--cloth",      required=True, help="Path to cloth image (white background)")
    parser.add_argument("--densepose",  required=True, help="Path to densepose IUV map")
    parser.add_argument("--person",     default=None,  help="Optional: original person image (for strip only)")
    parser.add_argument("--checkpoint", default=None,  help="Path to .pth checkpoint (overrides CHECKPOINT_PATH env)")
    parser.add_argument("--out",        default="./model_test_output", help="Output directory")
    args = parser.parse_args()

    missing = [p for p in (args.agnostic, args.cloth, args.densepose) if not Path(p).exists()]
    if args.person and not Path(args.person).exists():
        missing.append(args.person)
    if missing:
        print(f"Error: file(s) not found: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    run_test(
        agnostic_path=args.agnostic,
        cloth_path=args.cloth,
        densepose_path=args.densepose,
        person_path=args.person,
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
