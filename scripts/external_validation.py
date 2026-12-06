"""External validation on IDRiD (CC BY 4.0) - images from a different clinic and camera.

Runs the exact web-app pipeline (crop -> CLAHE -> Ben Graham -> ONNX model) on all
516 IDRiD images at full camera resolution, and again after shrinking them to
512 px, to show how input resolution affects the result.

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
from src.config.config import CLASS_NAMES, DISPLAY_SIZE, MODEL_INPUT_SIZE  # noqa: E402
from src.inference.predict import OnnxPredictor  # noqa: E402
from src.preprocessing.resize_normalize import prepare_image  # noqa: E402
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
    truth, full_pred, small_pred, sizes = [], [], [], []
    for split in ("train", "test"):
        ds = load_dataset("amin-nejad/idrid-disease-grading", split=split)
        names = ds.features["label"].names
        for k, item in enumerate(ds):
            rgb = np.array(item["image"].convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            sizes.append(max(bgr.shape[:2]))
            truth.append(grade_from_name(names[item["label"]]))
            full = prepare_image(bgr, MODEL_INPUT_SIZE, DISPLAY_SIZE, already_preprocessed=False)
            full_pred.append(predictor.predict(full.model_input)["class_index"])
            scale = 512 / max(bgr.shape[:2])
            small_img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            small = prepare_image(small_img, MODEL_INPUT_SIZE, DISPLAY_SIZE, already_preprocessed=False)
            small_pred.append(predictor.predict(small.model_input)["class_index"])
            if (k + 1) % 50 == 0:
                print(f"  {split}: {k + 1}/{len(ds)}", flush=True)

    print(f"\nImage size (longest side): median {int(np.median(sizes))} px")
    print("Grade distribution:", {CLASS_NAMES[g]: truth.count(g) for g in range(5)})
    results = {
        "full_resolution": report("Full resolution (as uploaded from a fundus camera)", truth, full_pred),
        "downscaled_512": report("Downscaled to 512 px before preprocessing", truth, small_pred),
    }
    with open("external_validation_idrid.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
