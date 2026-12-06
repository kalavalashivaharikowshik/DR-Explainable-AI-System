"""Download IDRiD (CC BY 4.0) from the Hugging Face mirror and write it in the
original 'B. Disease Grading' layout (images + grading CSV), so that
scripts/prepare_reference_images.py can build the reference library from it.

    pip install datasets
    python scripts/idrid_from_huggingface.py --out idrid_raw
    python scripts/prepare_reference_images.py --idrid idrid_raw

Mirror: https://huggingface.co/datasets/amin-nejad/idrid-disease-grading
Original: https://doi.org/10.21227/H25W98 (Porwal et al., 2018, CC BY 4.0)
"""

import argparse
import csv
import os
import re

from datasets import load_dataset


KEYWORDS = (("nodr", 0), ("mild", 1), ("moderate", 2), ("severe", 3), ("pro", 4))


def grade_from_name(name: str) -> int:
    """Map a label name such as 'a_noDR', 'e_proDR' or '0' to the 0-4 grade."""
    m = re.match(r"\s*(\d)", name)
    if m:
        return int(m.group(1))
    key = re.sub(r"[^a-z]", "", name.lower())
    for word, grade in KEYWORDS:
        if word in key:
            return grade
    raise ValueError(f"Cannot read a grade from label name {name!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="idrid_raw")
    parser.add_argument("--repo", default="amin-nejad/idrid-disease-grading")
    args = parser.parse_args()

    img_dir = os.path.join(args.out, "1. Original Images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for split in ("train", "test"):
        ds = load_dataset(args.repo, split=split)
        names = ds.features["label"].names
        print(f"{split}: {len(ds)} images, label names: {names}")
        for i, item in enumerate(ds):
            name = f"IDRiD_{split}_{i + 1:03d}"
            item["image"].convert("RGB").save(os.path.join(img_dir, f"{name}.jpg"), quality=95)
            rows.append((name, grade_from_name(names[item["label"]])))

    os.makedirs(os.path.join(args.out, "2. Groundtruths"), exist_ok=True)
    with open(os.path.join(args.out, "2. Groundtruths", "IDRiD_Disease_Grading_Labels.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image name", "Retinopathy grade"])
        writer.writerows(rows)
    counts = {g: sum(1 for _, x in rows if x == g) for g in range(5)}
    print(f"Wrote {len(rows)} images to {args.out}; per grade: {counts}")


if __name__ == "__main__":
    main()
