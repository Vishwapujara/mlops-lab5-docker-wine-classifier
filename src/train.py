"""Train the wine cultivar classifier and export it for serving.

Runs inside the `trainer` stage of the Dockerfile. Writes to OUTPUT_DIR:
  model.tflite   - Keras model with feature scaling built in, converted to TF Lite
  metadata.json  - version, features, classes, metrics and training settings

Exits with an error if test accuracy is below MIN_ACCURACY, which fails the `docker build`:
an image with a bad model is never produced.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from schema import CLASSES, FEATURES


def build_model(x_train):
    # The original lab standardised features with a StandardScaler but never saved it, so the
    # served model received unscaled inputs. Here the scaling is a layer inside the model.
    normalize = keras.layers.Normalization(name="standardize")
    normalize.adapt(x_train)
    return keras.Sequential([
        keras.Input(shape=(len(FEATURES),), name="features"),
        normalize,
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])


def to_tflite(model):
    with tempfile.TemporaryDirectory() as tmp:
        model.export(tmp, verbose=False)
        return tf.lite.TFLiteConverter.from_saved_model(tmp).convert()


def tflite_accuracy(model_bytes, x, y):
    """Check the exported file itself, not just the Keras model."""
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    interpreter.resize_tensor_input(inp["index"], x.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()
    return float((interpreter.get_tensor(out["index"]).argmax(axis=1) == y).mean())


def main():
    out = Path(os.environ.get("OUTPUT_DIR", "artifacts"))
    min_accuracy = float(os.environ.get("MIN_ACCURACY", "0.9"))
    epochs = int(os.environ.get("EPOCHS", "150"))
    seed = int(os.environ.get("SEED", "42"))
    keras.utils.set_random_seed(seed)

    wine = load_wine()
    x, y = wine.data.astype("float32"), wine.target
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)

    model = build_model(x_train)
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=epochs, batch_size=16, verbose=0)
    keras_accuracy = float(model.evaluate(x_test, y_test, verbose=0)[1])

    model_bytes = to_tflite(model)
    accuracy = tflite_accuracy(model_bytes, x_test, y_test)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.tflite").write_bytes(model_bytes)
    metadata = {
        "model_version": os.environ.get("MODEL_VERSION", "dev"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "UCI Wine (sklearn.datasets.load_wine)",
        "features": FEATURES, "classes": CLASSES,
        "train_samples": int(len(x_train)), "test_samples": int(len(x_test)),
        "test_accuracy": round(accuracy, 4), "keras_test_accuracy": round(keras_accuracy, 4),
        "min_accuracy": min_accuracy, "epochs": epochs, "seed": seed,
        "tensorflow_version": tf.__version__, "model_size_bytes": len(model_bytes),
        "class_counts_train": np.bincount(y_train).tolist(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))

    if accuracy < min_accuracy:
        print(f"QUALITY GATE FAILED: test accuracy {accuracy:.4f} < MIN_ACCURACY {min_accuracy}", file=sys.stderr)
        sys.exit(1)
    print(f"QUALITY GATE PASSED: test accuracy {accuracy:.4f} >= {min_accuracy}")


if __name__ == "__main__":
    main()
