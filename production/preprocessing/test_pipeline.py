"""
Quick preprocessing test — provide image paths, inspect each step.

Usage:
    python -m production.preprocessing.test_pipeline \
        --person path/to/person.jpg \
        --cloth  path/to/cloth.jpg \
        --out    ./test_output          # optional, default: ./preprocessing_test_output
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image


def _save(image: Image.Image, path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"  ✓  {label:40s} → {path}  ({image.size[0]}×{image.size[1]})")


def _step(name: str) -> None:
    print(f"\n[{name}]")


def run_test(person_path: str, cloth_path: str, out_dir: str) -> None:
    out = Path(out_dir)

    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    _step("Loading inputs")
    person_img = Image.open(person_path).convert("RGB")
    cloth_img  = Image.open(cloth_path).convert("RGB")
    print(f"  person : {person_path}  ({person_img.size[0]}×{person_img.size[1]})")
    print(f"  cloth  : {cloth_path}  ({cloth_img.size[0]}×{cloth_img.size[1]})")
    _save(person_img, out / "00_person_original.jpg", "person original")
    _save(cloth_img,  out / "00_cloth_original.jpg",  "cloth original")

    # ==================================================================
    # Phase 1 — all processing at ORIGINAL resolution
    # ==================================================================

    # ------------------------------------------------------------------
    # Step 1 — extract_person (original resolution)
    # ------------------------------------------------------------------
    _step("Step 1 — extract_person  [original resolution]")
    from .person import extract_person
    t0 = time.perf_counter()
    person_clean, person_mask = extract_person(person_img)
    print(f"  elapsed: {time.perf_counter() - t0:.2f}s")
    _save(person_clean, out / "01_person_clean.jpg", "person on white bg (original res)")
    _save(person_mask,  out / "01_person_mask.png",  "person mask (original res)")

    # ------------------------------------------------------------------
    # Step 2 — remove_cloth_background (original resolution)
    # ------------------------------------------------------------------
    _step("Step 2 — remove_cloth_background  [original resolution]")
    from .cloth import remove_cloth_background
    t0 = time.perf_counter()
    cloth_clean = remove_cloth_background(cloth_img)
    print(f"  elapsed: {time.perf_counter() - t0:.2f}s")
    _save(cloth_clean, out / "02_cloth_no_bg.jpg", "cloth no bg (original res)")

    # ------------------------------------------------------------------
    # Step 3 — generate_agnostic (original resolution)
    # ------------------------------------------------------------------
    _step("Step 3 — generate_agnostic  [original resolution]")
    from .agnostic import generate_agnostic
    t0 = time.perf_counter()
    agnostic = generate_agnostic(person_clean)
    print(f"  elapsed: {time.perf_counter() - t0:.2f}s")
    _save(agnostic, out / "03_agnostic.jpg", "agnostic (original res)")

    # ------------------------------------------------------------------
    # Step 4 — extract_dense_pose (original resolution)
    # ------------------------------------------------------------------
    _step("Step 4 — extract_dense_pose  [original resolution]")
    from .densepose import extract_dense_pose
    t0 = time.perf_counter()
    dense_pose = extract_dense_pose(person_clean)
    print(f"  elapsed: {time.perf_counter() - t0:.2f}s")
    _save(dense_pose, out / "04_dense_pose.jpg", "densepose (original res)")

    # ==================================================================
    # Phase 2 — pad + resize to 256×256
    # ==================================================================

    _step("Phase 2 — smart_pad all outputs to 256×256")
    from .pad import smart_pad
    t0 = time.perf_counter()
    agnostic_256   = smart_pad(agnostic)
    cloth_256      = smart_pad(cloth_clean)
    dense_pose_256 = smart_pad(dense_pose)
    person_pad_256 = smart_pad(person_img)
    mask_256       = smart_pad(person_mask)
    print(f"  elapsed: {time.perf_counter() - t0:.2f}s")
    _save(agnostic_256,   out / "05_agnostic_256.jpg",    "agnostic 256×256")
    _save(cloth_256,      out / "05_cloth_256.jpg",       "cloth 256×256")
    _save(dense_pose_256, out / "05_dense_pose_256.jpg",  "densepose 256×256")
    _save(person_pad_256, out / "05_person_padded_256.jpg", "person padded 256×256")
    _save(mask_256,       out / "05_person_mask_256.png", "person mask 256×256")

    # ------------------------------------------------------------------
    # Full pipeline()
    # ------------------------------------------------------------------
    _step("Full pipeline()")
    from .pipeline import pipeline, composite_result
    t0 = time.perf_counter()
    result = pipeline(person_img, cloth_img)
    elapsed = time.perf_counter() - t0
    print(f"  elapsed: {elapsed:.2f}s")
    _save(result["agnostic"],      out / "06_pipeline_agnostic.jpg",      "pipeline → agnostic")
    _save(result["cloth"],         out / "06_pipeline_cloth.jpg",         "pipeline → cloth")
    _save(result["dense_pose"],    out / "06_pipeline_dense_pose.jpg",    "pipeline → dense_pose")
    _save(result["person_padded"], out / "06_pipeline_person_padded.jpg", "pipeline → person_padded")
    _save(result["person_mask"],   out / "06_pipeline_person_mask.png",   "pipeline → person_mask")

    # Composite demo (dummy gray result to verify mask placement)
    dummy  = Image.new("RGB", (256, 256), (180, 180, 200))
    comp   = composite_result(dummy, result["person_padded"], result["person_mask"])
    _save(comp, out / "06_composite_demo.jpg", "composite demo (gray fill)")

    # ------------------------------------------------------------------
    # Summary strip
    # ------------------------------------------------------------------
    _step("Summary strip")
    from PIL import ImageDraw
    strip_imgs = [
        ("person",    person_pad_256),
        ("clean",     smart_pad(person_clean)),
        ("agnostic",  result["agnostic"]),
        ("cloth",     result["cloth"]),
        ("densepose", result["dense_pose"]),
    ]
    size    = 256
    margin  = 8
    strip_w = (size + margin) * len(strip_imgs) - margin
    strip   = Image.new("RGB", (strip_w, size + 24), (240, 240, 240))
    draw    = ImageDraw.Draw(strip)
    for i, (label, img) in enumerate(strip_imgs):
        x = i * (size + margin)
        strip.paste(img.resize((size, size), Image.LANCZOS), (x, 24))
        draw.text((x + size // 2, 4), label, fill=(60, 60, 60), anchor="mt")
    _save(strip, out / "summary_strip.jpg", "summary strip")

    print(f"\nAll outputs written to: {out.resolve()}")
    print("Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the preprocessing pipeline step by step.")
    parser.add_argument("--person", required=True, help="Path to person image")
    parser.add_argument("--cloth",  required=True, help="Path to clothing image")
    parser.add_argument("--out",    default="./preprocessing_test_output",
                        help="Output directory (default: ./preprocessing_test_output)")
    args = parser.parse_args()

    missing = [p for p in (args.person, args.cloth) if not Path(p).exists()]
    if missing:
        print(f"Error: file(s) not found: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    run_test(args.person, args.cloth, args.out)


if __name__ == "__main__":
    main()
