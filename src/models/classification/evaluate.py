"""Evaluate the trained model on data/processed/test.

    python -m src.models.classification.evaluate
"""

import argparse
import datetime
import json
import os

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from src.config.config import CLASS_NAMES, METRICS_PATH, MODEL_NAME, MODEL_PATH
from src.models.classification.efficientnet_model import get_model
from src.models.loaders.dataset_loader import get_dataloaders
from src.utils.metrics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--output", default=METRICS_PATH,
                        help="where to save the results shown on the website's About page")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders()

    model = get_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    labels_all, preds_all = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds_all.extend(model(images.to(device)).argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())

    labels_all, preds_all = np.array(labels_all), np.array(preds_all)
    m = summarize(labels_all, preds_all)

    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(confusion_matrix(labels_all, preds_all, labels=range(len(CLASS_NAMES))))
    print("\nClassification report")
    print(classification_report(labels_all, preds_all, labels=range(len(CLASS_NAMES)),
                                target_names=CLASS_NAMES, zero_division=0))
    print(f"Accuracy: {m['accuracy']:.4f}")
    print(f"Quadratic weighted kappa: {m['qwk']:.4f}")

    labels = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels_all, preds_all, labels=labels, zero_division=0)
    # referable DR (Moderate or worse) vs not - the usual screening decision
    referable_true, referable_pred = labels_all >= 2, preds_all >= 2
    tp = int((referable_true & referable_pred).sum())
    sensitivity = tp / max(int(referable_true.sum()), 1)
    specificity = int((~referable_true & ~referable_pred).sum()) / max(int((~referable_true).sum()), 1)

    results = {
        "model": MODEL_NAME,
        "evaluated_on": datetime.date.today().isoformat(),
        "test_images": int(len(labels_all)),
        "accuracy": m["accuracy"],
        "qwk": m["qwk"],
        "referable_dr": {"sensitivity": sensitivity, "specificity": specificity},
        "per_class": [
            {"name": name, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(CLASS_NAMES, precision, recall, f1, support)
        ],
        "confusion_matrix": confusion_matrix(labels_all, preds_all, labels=labels).tolist(),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.output} (shown on the website's About page)")


if __name__ == "__main__":
    main()
