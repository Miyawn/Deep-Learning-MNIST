import base64
import io
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "model" / "mnist_cnn.keras"))

app = Flask(__name__)


@lru_cache(maxsize=1)
def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run train.py first."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(data_url: str) -> np.ndarray:
    header, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
    _ = header
    image_bytes = base64.b64decode(encoded)

    with Image.open(io.BytesIO(image_bytes)) as image:
        # Canvas from browser usually has black background and white stroke.
        gray = image.convert("L")
        pixels = np.array(gray, dtype=np.float32) / 255.0

    coords = np.argwhere(pixels > 0.1)
    if coords.size == 0:
        normalized = np.zeros((28, 28), dtype=np.float32)
        return normalized.reshape(1, 28, 28, 1)

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = pixels[y_min : y_max + 1, x_min : x_max + 1]

    crop_img = Image.fromarray((cropped * 255).astype(np.uint8), mode="L")
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = crop_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    resized_arr = np.array(resized, dtype=np.float32) / 255.0

    normalized = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    normalized[y_off : y_off + new_h, x_off : x_off + new_w] = resized_arr

    # Shape expected by Keras model: (batch, height, width, channels)
    return normalized.reshape(1, 28, 28, 1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    if not image_data:
        return jsonify({"error": "Missing 'image' payload"}), 400

    try:
        model = load_model()
        x = preprocess_image(image_data)
        probs = model.predict(x, verbose=0)[0]
        prediction = int(np.argmax(probs))
        return jsonify(
            {
                "prediction": prediction,
                "probabilities": [float(p) for p in probs],
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
