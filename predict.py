"""Predict the digit in an image file: python predict.py path/to/image.png

MNIST digits are white on black. If your image is dark ink on a light
background (the usual case for a scan or photo), it is inverted automatically.
"""
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from tensorflow import keras


def load(path):
    img = ImageOps.grayscale(Image.open(path))
    arr = np.asarray(img, dtype="float32")
    if np.median(arr) > 127:  # light background -> invert to match MNIST
        arr = 255 - arr
    # Remove background level/noise, stretch ink to full brightness.
    arr = np.clip(arr - np.percentile(arr, 50), 0, None)
    if arr.max() == 0:
        raise SystemExit("No digit found in image.")
    arr = np.where(arr > 0.4 * arr.max(), 255.0, 0.0)
    # Crop to the digit and thicken thin strokes relative to its size.
    ys, xs = np.where(arr > 0)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    img = Image.fromarray(arr.astype("uint8"))
    k = max(1, (max(img.size) // 12) | 1)  # odd filter size
    img = img.filter(ImageFilter.MaxFilter(k))
    # Scale (up or down) to fit 20x20, keeping aspect ratio.
    scale = 20 / max(img.size)
    img = img.resize(
        (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
        Image.LANCZOS,
    )
    # Place so the center of mass is at the middle of 28x28, as in MNIST.
    a = np.asarray(img, dtype="float32")
    cy, cx = [(np.arange(n) * a.sum(axis=1 - i)).sum() / a.sum()
              for i, n in enumerate(a.shape)]
    canvas = Image.new("L", (28, 28))
    canvas.paste(img, (int(round(14 - cx)), int(round(14 - cy))))
    return np.asarray(canvas, dtype="float32")[None, ..., None] / 255.0


if __name__ == "__main__":
    model = keras.models.load_model("digit_model.keras")
    probs = model.predict(load(sys.argv[1]), verbose=0)[0]
    top = probs.argsort()[::-1][:3]
    print(f"Predicted digit: {top[0]} ({probs[top[0]]:.1%} confidence)")
    print("Top 3:", ", ".join(f"{d}: {probs[d]:.1%}" for d in top))
