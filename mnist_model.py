from pathlib import Path

import numpy as np
import tensorflow as tf


DEFAULT_MODEL_PATH = Path("model/mnist_cnn.keras")


def build_mnist_cnn() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu"),
            tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_trained_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}")
    return tf.keras.models.load_model(model_file)


def preprocess_mnist_image(image_28x28: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_28x28, dtype=np.float32)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected shape (28, 28), got {arr.shape}")
    arr = arr / 255.0 if arr.max() > 1.0 else arr
    return arr.reshape(1, 28, 28, 1)


def predict_digit(model: tf.keras.Model, image_28x28: np.ndarray) -> tuple[int, np.ndarray]:
    x = preprocess_mnist_image(image_28x28)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    return pred, probs


if __name__ == "__main__":
    # Quick self-check: load trained model file from disk.
    loaded = load_trained_model()
    loaded.summary()
