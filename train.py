"""Train a small CNN on MNIST and export it for the browser.

Usage:  python train.py [--epochs 10]

Writes:
  web/model/model.json   layer list with weight offsets, plus test accuracy
  web/model/weights.bin  all weights as little-endian float32
  tests/fixtures.json    MNIST test images + Keras outputs, used to check the JS model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import keras
from keras import layers

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "web" / "model"
FIXTURES = ROOT / "tests" / "fixtures.json"


def build_model() -> keras.Model:
    # The Random* layers only act during training (they make the model tolerant of
    # off-centre, tilted, thick or thin hand-drawn digits); at inference they pass through.
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.RandomRotation(0.08, fill_mode="constant"),
        layers.RandomTranslation(0.1, 0.1, fill_mode="constant"),
        layers.RandomZoom(0.12, fill_mode="constant"),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])


def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    prep = lambda x: (x.astype("float32") / 255.0)[..., None]
    return (prep(x_train), y_train), (prep(x_test), y_test), x_test


def export(model: keras.Model, out_dir: Path, accuracy: float | None = None) -> dict:
    """Write the inference layers and their weights in the format web/nn.js reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, chunks, offset = [], [], 0

    def add(array):
        nonlocal offset
        array = np.asarray(array, dtype="<f4")
        chunks.append(array.ravel())
        ref = {"offset": offset, "shape": list(array.shape)}
        offset += array.size
        return ref

    for layer in model.layers:
        if isinstance(layer, layers.Conv2D):
            kernel, bias = layer.get_weights()
            if layer.strides != (1, 1) or layer.padding != "valid":
                raise ValueError("Only stride-1 'valid' convolutions are supported.")
            spec.append({"type": "conv2d", "activation": layer.activation.__name__,
                         "kernel": add(kernel), "bias": add(bias)})
        elif isinstance(layer, layers.MaxPooling2D):
            spec.append({"type": "maxpool", "size": layer.pool_size[0]})
        elif isinstance(layer, layers.Flatten):
            spec.append({"type": "flatten"})
        elif isinstance(layer, layers.Dense):
            kernel, bias = layer.get_weights()
            spec.append({"type": "dense", "activation": layer.activation.__name__,
                         "kernel": add(kernel), "bias": add(bias)})
        elif isinstance(layer, (layers.Dropout, layers.RandomRotation,
                                layers.RandomTranslation, layers.RandomZoom)):
            continue  # no effect at inference time
        else:
            raise ValueError(f"Layer type not supported by the browser model: {type(layer).__name__}")

    meta = {"input": [28, 28, 1], "layers": spec, "params": offset, "test_accuracy": accuracy}
    np.concatenate(chunks).astype("<f4").tofile(out_dir / "weights.bin")
    (out_dir / "model.json").write_text(json.dumps(meta, indent=1))
    return meta


def write_fixtures(model, x_test, raw_test, y_test, n_images=300, n_probs=20):
    probs = model.predict(x_test[:n_probs], verbose=0)
    FIXTURES.write_text(json.dumps({
        "images": raw_test[:n_images].reshape(n_images, -1).tolist(),  # 0-255 ints
        "labels": y_test[:n_images].tolist(),
        "keras_probs": np.round(probs, 7).tolist(),
    }))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test), raw_test = load_data()
    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=128, validation_split=0.1,
              callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    _, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy on 10,000 unseen MNIST digits: {accuracy:.4f}")
    meta = export(model, MODEL_DIR, round(float(accuracy), 4))
    write_fixtures(model, x_test, raw_test, y_test)
    print(f"Exported {meta['params']:,} weights to {MODEL_DIR}")


if __name__ == "__main__":
    main()
