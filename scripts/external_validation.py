"""External validation on IDRiD (CC BY 4.0) - images from a different clinic and camera.

Runs the web-app pipeline (crop -> scale to 1024 px -> CLAHE -> Ben Graham -> ONNX
model) on all 516 IDRiD images, both as full-size camera photos and as small 512 px
uploads, and compares with the previous pipeline that skipped the scale step.
Results are saved to models/trained/external_validation.json (shown on the About page).

    pip install datasets
    python scripts/external_validation.py
"""

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from datasets import load_dataset  # noqa: E402

from scripts.idrid_from_huggingface import grade_from_name  # noqa: E402
from src.config.config import CLASS_NAMES, MODEL_INPUT_SIZE, SOURCE_SIZE  # noqa: E402
from src.inference.predict import OnnxPredictor  # noqa: E402
from src.preprocessing.resize_normalize import preprocess_for_training  # noqa: E402
from src.utils.metrics import confusion_matrix, per_class_scores, summarize  # noqa: E402


def report(name, y, p):
    y, p = np.array(y), np.array(p)
    m = summarize(y, p)
    cm = confusion_matrix(y, p, 5)
    prec, rec, f1, sup = per_class_scores(cm)
    ref_t, ref_p = y >= 2, p >= 2
    sens = float((ref_t & ref_p).sum()) / max(int(ref_t.sum()), 1)
    spec = float((~ref_t & ~ref_p).sum()) / max(int((~ref_t).sum()), 1)
    print(f"\n===== {name}: {len(y)} images")
    print(f"Accuracy {m['accuracy']:.3f} | QWK {m['qwk']:.3f} | referable DR sensitivity {sens:.3f}, specificity {spec:.3f}")
    print("Confusion matrix (rows = true, cols = predicted)\n" + str(cm))
    for n, r, s in zip(CLASS_NAMES, rec, sup):
        print(f"  {n:<14} recall {r:.2f}  ({s} images)")
    return {"accuracy": m["accuracy"], "qwk": m["qwk"], "sensitivity": sens, "specificity": spec,
            "confusion_matrix": cm.tolist()}


def main():
    os.environ.setdefault("DR_THREADS", str(os.cpu_count() or 2))
    predictor = OnnxPredictor()
    predict = lambda img, source: predictor.predict(  # noqa: E731
        preprocess_for_training(img, MODEL_INPUT_SIZE, source))["class_index"]

    truth, sizes = [], []
    preds = {"full_new": [], "full_old": [], "small_new": [], "small_old": []}
    for split in ("train", "test"):
        ds = load_dataset("amin-nejad/idrid-disease-grading", split=split)
        names = ds.features["label"].names
        for k, item in enumerate(ds):
            bgr = cv2.cvtColor(np.array(item["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
            sizes.append(max(bgr.shape[:2]))
            truth.append(grade_from_name(names[item["label"]]))
            scale = 512 / max(bgr.shape[:2])
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            preds["full_new"].append(predict(bgr, SOURCE_SIZE))
            preds["full_old"].append(predict(bgr, 0))
            preds["small_new"].append(predict(small, SOURCE_SIZE))
            preds["small_old"].append(predict(small, 0))
            if (k + 1) % 50 == 0:
                print(f"  {split}: {k + 1}/{len(ds)}", flush=True)

    print(f"\nImage size (longest side): median {int(np.median(sizes))} px")
    print("Grade distribution:", {CLASS_NAMES[g]: truth.count(g) for g in range(5)})
    results = {
        "dataset": "IDRiD (Porwal et al., 2018, CC BY 4.0) - 516 images, different clinic and camera",
        "source_size": SOURCE_SIZE,
        "full_resolution": report(f"Full-size photos, scaled to {SOURCE_SIZE} px (current app)", truth, preds["full_new"]),
        "small_upload": report(f"512 px uploads, scaled to {SOURCE_SIZE} px (current app)", truth, preds["small_new"]),
        "previous_full_resolution": report("Full-size photos, previous pipeline (no scaling)", truth, preds["full_old"]),
        "previous_small_upload": report("512 px uploads, previous pipeline (no scaling)", truth, preds["small_old"]),
    }
    out = os.path.join(ROOT, "models", "trained", "external_validation.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    with open("external_validation_idrid.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
