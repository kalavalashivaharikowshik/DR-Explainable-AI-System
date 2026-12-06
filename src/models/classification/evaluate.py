"""Evaluate the trained model on the test split and publish the results.

    python -m src.models.classification.evaluate

By default this uses the ONNX model (the exact model the website serves) with
ONNX Runtime, so neither PyTorch nor scikit-learn is required. Use
``--backend torch`` to evaluate the PyTorch checkpoint instead.

Expects images in <data-dir>/test/<class index>/ (0 = No DR ... 4 = Proliferative),
as produced by src/preprocessing/run_preprocessing.py. The results are printed
and saved to models/trained/metrics.json, which the website's About page shows.
"""

import argparse
import datetime
import json
import os
import sys
import time

import cv2
import numpy as np

from src.config.config import (ALLOWED_EXTENSIONS, CLASS_NAMES, METRICS_PATH, MODEL_INPUT_SIZE, MODEL_NAME,
                               MODEL_PATH, ONNX_MODEL_PATH)
from src.utils.metrics import confusion_matrix, per_class_scores, summarize


def list_test_images(data_dir: str, split: str = "test"):
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        sys.exit(f"Test folder not found: {os.path.abspath(split_dir)}\n"
                 "Pass the folder that contains test/0 ... test/4 with --data-dir.")
    items = []
    for label in range(len(CLASS_NAMES)):
        folder = os.path.join(split_dir, str(label))
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS:
                items.append((os.path.join(folder, name), label))
    if not items:
        sys.exit(f"No images found under {os.path.abspath(split_dir)}/0 ... /4")
    return items


def predict_onnx(items, model_path):
    # use all CPU cores for batch evaluation (the web server uses one)
    os.environ.setdefault("DR_THREADS", str(os.cpu_count() or 1))
    from src.inference.predict import OnnxPredictor

    predictor = OnnxPredictor(model_path)
    preds, skipped = [], 0
    start = time.time()
    for k, (path, _) in enumerate(items, 1):
        img = cv2.imread(path)
        if img is None:
            preds.append(None)
            skipped += 1
            continue
        if img.shape[:2] != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE):
            img = cv2.resize(img, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        preds.append(predictor.predict(img)["class_index"])
        if k % 100 == 0 or k == len(items):
            rate = k / max(time.time() - start, 1e-6)
            print(f"\r  {k}/{len(items)} images  ({rate:.1f} img/s, ~{(len(items) - k) / rate:.0f}s left)   ",
                  end="", flush=True)
    print()
    if skipped:
        print(f"  skipped {skipped} unreadable files")
    return preds


def predict_torch(items, model_path):
    import torch
    from PIL import Image

    from src.models.classification.efficientnet_model import get_model
    from src.models.loaders.dataset_loader import val_test_transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    preds = []
    with torch.no_grad():
        for k, (path, _) in enumerate(items, 1):
            x = val_test_transforms(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            preds.append(int(model(x).argmax(1).item()))
            if k % 100 == 0 or k == len(items):
                print(f"\r  {k}/{len(items)} images", end="", flush=True)
    print()
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.environ.get("DR_DATA_DIR", "data/processed"),
                        help="folder containing test/0 ... test/4 (default: data/processed)")
    parser.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    parser.add_argument("--model", default=None, help="model file (default depends on --backend)")
    parser.add_argument("--output", default=METRICS_PATH,
                        help="where to save the results shown on the website's About page")
    args = parser.parse_args()

    items = list_test_images(args.data_dir)
    counts = np.bincount([label for _, label in items], minlength=len(CLASS_NAMES))
    print(f"Evaluating {len(items)} test images "
          f"({', '.join(f'{n}: {c}' for n, c in zip(CLASS_NAMES, counts))}) with the {args.backend} backend")

    if args.backend == "onnx":
        preds = predict_onnx(items, args.model or ONNX_MODEL_PATH)
    else:
        preds = predict_torch(items, args.model or MODEL_PATH)

    pairs = [(label, p) for (_, label), p in zip(items, preds) if p is not None]
    labels_all = np.array([t for t, _ in pairs])
    preds_all = np.array([p for _, p in pairs])

    m = summarize(labels_all, preds_all)
    cm = confusion_matrix(labels_all, preds_all, len(CLASS_NAMES))
    precision, recall, f1, support = per_class_scores(cm)

    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(cm)
    print(f"\n{'Grade':<15}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Images':>10}")
    for name, p, r, f, n in zip(CLASS_NAMES, precision, recall, f1, support):
        print(f"{name:<15}{p:>10.3f}{r:>10.3f}{f:>10.3f}{n:>10d}")
    print(f"\nAccuracy: {m['accuracy']:.4f}")
    print(f"Quadratic weighted kappa: {m['qwk']:.4f}")

    # referable DR (Moderate or worse) vs not - the usual screening decision
    referable_true, referable_pred = labels_all >= 2, preds_all >= 2
    sensitivity = float((referable_true & referable_pred).sum()) / max(int(referable_true.sum()), 1)
    specificity = float((~referable_true & ~referable_pred).sum()) / max(int((~referable_true).sum()), 1)
    print(f"Referable DR: sensitivity {sensitivity:.4f}, specificity {specificity:.4f}")

    results = {
        "model": MODEL_NAME,
        "backend": args.backend,
        "evaluated_on": datetime.date.today().isoformat(),
        "test_images": int(len(labels_all)),
        "accuracy": m["accuracy"],
        "qwk": m["qwk"],
        "referable_dr": {"sensitivity": sensitivity, "specificity": specificity},
        "per_class": [
            {"name": name, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(CLASS_NAMES, precision, recall, f1, support)
        ],
        "confusion_matrix": cm.tolist(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.output} (shown on the website's About page)")


if __name__ == "__main__":
    main()
