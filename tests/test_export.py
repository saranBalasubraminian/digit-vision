import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import build_model, export  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    model = build_model()  # untrained weights are fine for checking the export format
    meta = export(model, out, accuracy=0.5)
    return model, meta, out


def test_layer_sequence(exported):
    _, meta, _ = exported
    assert [l["type"] for l in meta["layers"]] == [
        "conv2d", "maxpool", "conv2d", "maxpool", "flatten", "dense", "dense"]
    assert meta["layers"][-1]["activation"] == "softmax"


def test_all_weights_written(exported):
    model, meta, out = exported
    weights = np.fromfile(out / "weights.bin", dtype="<f4")
    assert meta["params"] == model.count_params() == weights.size
    assert json.loads((out / "model.json").read_text())["test_accuracy"] == 0.5


def test_weights_round_trip(exported):
    model, meta, out = exported
    weights = np.fromfile(out / "weights.bin", dtype="<f4")
    dense = meta["layers"][5]
    ref = dense["kernel"]
    stored = weights[ref["offset"]: ref["offset"] + np.prod(ref["shape"])].reshape(ref["shape"])
    keras_dense = [l for l in model.layers if l.name.startswith("dense")][0]
    np.testing.assert_array_equal(stored, keras_dense.get_weights()[0])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_javascript_model():
    """Runs tests/nn.test.js: JS vs Keras parity and the drawing pipeline."""
    result = subprocess.run(["node", "--test", "--test-reporter=tap", str(ROOT / "tests" / "nn.test.js")],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# skipped 0" in result.stdout, "JS model tests were skipped: run python train.py first"
