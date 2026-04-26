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
