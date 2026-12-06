import importlib.util
import json
import sys

import cv2
import numpy as np
import pytest

from src.utils.metrics import confusion_matrix, per_class_scores, quadratic_weighted_kappa, summarize
from tests.conftest import model_weights_available, synthetic_fundus

has_sklearn = importlib.util.find_spec("sklearn") is not None


@pytest.mark.skipif(not has_sklearn, reason="scikit-learn not installed")
def test_numpy_metrics_match_sklearn():
    from sklearn import metrics as skm

    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 5, 300)
        p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 5, 300))
        assert np.isclose(quadratic_weighted_kappa(y, p, 5), skm.cohen_kappa_score(y, p, weights="quadratic"))
        cm = confusion_matrix(y, p, 5)
        assert (cm == skm.confusion_matrix(y, p, labels=range(5))).all()
        ref = skm.precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
        for ours, theirs in zip(per_class_scores(cm), ref):
            assert np.allclose(ours, theirs)
        assert np.isclose(summarize(y, p)["accuracy"], skm.accuracy_score(y, p))


def test_metric_edge_cases():
    assert quadratic_weighted_kappa([0, 1, 2], [0, 1, 2], 5) == 1.0
    assert quadratic_weighted_kappa([], [], 5) == 0.0
    cm = confusion_matrix([0, 0], [0, 0], 5)
    precision, recall, f1, support = per_class_scores(cm)
    assert precision[1] == 0 and recall[1] == 0 and support[0] == 2


@pytest.mark.skipif(not (model_weights_available("best_model.onnx") and importlib.util.find_spec("onnxruntime")),
                    reason="ONNX model not available")
def test_evaluate_script_writes_metrics(tmp_path, monkeypatch):
    from src.models.classification import evaluate

    for label in range(5):
        folder = tmp_path / "data" / "test" / str(label)
        folder.mkdir(parents=True)
        for seed in range(2):
            cv2.imwrite(str(folder / f"img{seed}.jpg"), synthetic_fundus(preprocessed=True, seed=seed + label))
    out = tmp_path / "metrics.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--data-dir", str(tmp_path / "data"), "--output", str(out)])
    evaluate.main()

    data = json.loads(out.read_text())
    assert data["test_images"] == 10 and data["backend"] == "onnx"
    assert len(data["per_class"]) == 5 and len(data["confusion_matrix"]) == 5
    assert 0 <= data["accuracy"] <= 1
