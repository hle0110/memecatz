"""
Draws the picture shown when the site's link is shared (web/social.jpg, 1200x630)
and the home screen icons (web/apple-touch-icon.png, web/icon-*.png).

  python dev/make_social_image.py

Uses a frame of the licensed dog clip's original recording, at a moment with
only the dog in view. Put it at web/pets/source/stop_source.mp4 first (the
source page is in web/pets/library.json). Needs ffmpeg and the desktop
requirements.
"""

import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOURCE = os.path.join(ROOT, "web", "pets", "source", "stop_source.mp4")
FONT = os.path.join(ROOT, "assets", "DejaVuSans-Bold.ttf")
WIDTH, HEIGHT = 1200, 630
FRAME_SECONDS = 5.0
ACCENT = (120, 224, 143)


def frame():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "frame.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(FRAME_SECONDS), "-i", SOURCE,
                        "-frames:v", "1", "-vf", f"scale={WIDTH}:-2", path], check=True)
        image = Image.open(path).convert("RGB")
    return image.crop((0, image.height - HEIGHT, WIDTH, image.height))


def social_image():
    image = frame()
    draw = ImageDraw.Draw(image)

    def text(y, words, size, color=(255, 255, 255)):
        draw.text((645, y), words, font=ImageFont.truetype(FONT, size), fill=color,
                  stroke_width=3, stroke_fill=(0, 0, 0))

    text(180, "MemeCatz", 92)
    text(310, "Make a face.", 44)
    text(372, "A real cat or dog", 44, ACCENT)
    text(434, "reacts.", 44, ACCENT)
    draw.text((WIDTH - 24, HEIGHT - 16), "Photo: KoolShooters on Pexels", font=ImageFont.truetype(FONT, 18),
              fill=(235, 225, 210), anchor="rs")
    image.save(os.path.join(ROOT, "web", "social.jpg"), quality=86, optimize=True)


def touch_icon():
    # The same dog, cropped to a square around the head.
    head = frame().crop((140, 0, 660, 520))
    for name, size in (("apple-touch-icon.png", 180), ("icon-192.png", 192), ("icon-512.png", 512)):
        head.resize((size, size), Image.LANCZOS).save(os.path.join(ROOT, "web", name), optimize=True)


if __name__ == "__main__":
    if not os.path.isfile(SOURCE):
        sys.exit(f"missing {SOURCE}")
    social_image()
    touch_icon()
    print("wrote web/social.jpg and the icons")
