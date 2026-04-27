from __future__ import annotations

from PIL import Image


def smart_pad(image: Image.Image, size: int = 256) -> Image.Image:
    """
    Pad image to square using the dominant border color, then resize to size×size.

    Works with RGB, L (grayscale mask), and RGBA images:
      - RGB  : averages the four corners to pick a background color.
      - L    : pads with 0 (black — outside the person silhouette).
      - RGBA : pads with transparent black.

    Matches the pad_to_square() transform used during VITON-HD training.
    """
    mode = image.mode
    w, h = image.size

    if mode == "RGB":
        corners = [
            image.getpixel((0, 0)),
            image.getpixel((w - 1, 0)),
            image.getpixel((0, h - 1)),
            image.getpixel((w - 1, h - 1)),
        ]
        bg: int | tuple = tuple(int(sum(c[i] for c in corners) / 4) for i in range(3))
    elif mode == "L":
        bg = 0
    elif mode == "RGBA":
        bg = (0, 0, 0, 0)
    else:
        bg = 0

    square = max(w, h)
    canvas = Image.new(mode, (square, square), bg)
    canvas.paste(image, ((square - w) // 2, (square - h) // 2))

    return canvas.resize((size, size), Image.LANCZOS)


def unpad(result: Image.Image, original_size: tuple[int, int]) -> Image.Image:
    """
    Reverse smart_pad: crop the model output back to the original aspect ratio
    and resize to original_size (w, h).

    Works by recomputing the same centered-pad offsets that smart_pad applied,
    then cropping them out of the 256×256 result.
    """
    orig_w, orig_h = original_size
    out_size = result.width  # assumed square (256×256)

    square = max(orig_w, orig_h)
    scale  = out_size / square

    inner_w = round(orig_w * scale)
    inner_h = round(orig_h * scale)
    off_x   = (out_size - inner_w) // 2
    off_y   = (out_size - inner_h) // 2

    cropped = result.crop((off_x, off_y, off_x + inner_w, off_y + inner_h))
    return cropped.resize((orig_w, orig_h), Image.LANCZOS)
