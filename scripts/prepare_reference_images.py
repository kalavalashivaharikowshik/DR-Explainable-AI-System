"""Build the reference-case library from the IDRiD dataset (CC BY 4.0).

IDRiD - Indian Diabetic Retinopathy Image Dataset, Porwal et al., 2018
https://idrid.grand-challenge.org  ·  https://doi.org/10.21227/H25W98
Licence: Creative Commons Attribution 4.0 - free to publish with credit.

Download "B. Disease Grading.zip" from IEEE DataPort (free account), unzip it, then:

    python scripts/prepare_reference_images.py --idrid "D:/Downloads/B. Disease Grading"

This picks a few images of every grade (0 = No DR ... 4 = Proliferative), crops the
black border, resizes them to 512 px and writes them to app/reference_images/<grade>/
together with CREDITS.json, which the website shows under the reference panel.
Only standard project packages (OpenCV, NumPy) are used.

Do NOT use APTOS, EyePACS or Messidor images here: their licences forbid
redistribution, and this folder is published on GitHub and the live website.
"""

import argparse
import csv
import glob
import json
import os
import shutil
import sys

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.config.config import CLASS_NAMES  # noqa: E402
from src.preprocessing.crop_black_borders import crop_black_borders  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "app", "reference_images")
CREDITS = {
    "text": "Reference images: IDRiD (Porwal et al., 2018), CC BY 4.0",
    "url": "https://idrid.grand-challenge.org/",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "citation": ("Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, Meriaudeau F. "
                 "Indian Diabetic Retinopathy Image Dataset (IDRiD). IEEE DataPort, 2018. "
                 "doi:10.21227/H25W98"),
    "changes": "Black border cropped and resized to 512 px.",
}


def find_labels(root):
    """Return ({image name: grade}, [csv files seen], [headers that did not match])."""
    labels, seen, unmatched = {}, [], []
    for path in glob.glob(os.path.join(glob.escape(root), "**", "*.csv"), recursive=True):
        seen.append(path)
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            fields = {k.strip().lower(): k for k in reader.fieldnames if k}
            name_col = fields.get("image name")
            grade_col = next((v for k, v in fields.items() if k.startswith("retinopathy grade")), None)
            if not (name_col and grade_col):
                unmatched.append(f"{os.path.basename(path)}: {reader.fieldnames}")
                continue
            for row in reader:
                name = (row.get(name_col) or "").strip()
                grade = (row.get(grade_col) or "").strip()
                if name and grade.isdigit():
                    labels[name] = int(grade)
    return labels, seen, unmatched


def find_images(root):
    images = {}
    for ext in ("jpg", "jpeg", "png", "tif"):
        for path in glob.glob(os.path.join(glob.escape(root), "**", f"*.{ext}"), recursive=True):
            images[os.path.splitext(os.path.basename(path))[0]] = path
    return images


def evenly_spaced(items, n):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idrid", required=True, help='unzipped "B. Disease Grading" folder')
    parser.add_argument("--per-grade", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    root = os.path.abspath(args.idrid)
    if not os.path.isdir(root):
        sys.exit(f"Folder not found: {root}\n"
                 "Download 'B. Disease Grading' from https://doi.org/10.21227/H25W98, unzip it, "
                 "and pass the unzipped folder with --idrid.")

    labels, seen, unmatched = find_labels(root)
    images = find_images(root)
    print(f"Found {len(seen)} CSV file(s) and {len(images)} image(s) under {root}")
    if not labels:
        if not seen:
            sys.exit("No CSV files found. Is this the unzipped 'B. Disease Grading' folder? "
                     "(It should contain '1. Original Images' and '2. Groundtruths'.) "
                     "If you only have the .zip file, extract it first.")
        sys.exit("CSV files found, but none has the columns 'Image name' and 'Retinopathy grade':\n  "
                 + "\n  ".join(unmatched))
    if not images:
        sys.exit("Grading CSVs found but no images. Make sure '1. Original Images' was extracted too.")

    by_grade = {g: [] for g in range(len(CLASS_NAMES))}
    for name, grade in sorted(labels.items()):
        if name in images and grade in by_grade:
            by_grade[grade].append(name)

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    total = 0
    for grade, names in by_grade.items():
        folder = os.path.join(args.out, str(grade))
        os.makedirs(folder, exist_ok=True)
        chosen = evenly_spaced(names, args.per_grade)
        for name in chosen:
            img = cv2.imread(images[name])
            if img is None:
                continue
            img = crop_black_borders(img)
            h, w = img.shape[:2]
            scale = args.size / max(h, w)
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(folder, f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            total += 1
        print(f"  {grade} {CLASS_NAMES[grade]:<14} {len(chosen)} of {len(names)} available")

    with open(os.path.join(args.out, "CREDITS.json"), "w", encoding="utf-8") as f:
        json.dump(CREDITS, f, indent=2)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Reference images\n\n"
                f"{CREDITS['citation']}\n\n"
                f"Licensed under [{CREDITS['license']}]({CREDITS['license_url']}). "
                f"{CREDITS['changes']}\n")

    print(f"\nSaved {total} images to {args.out}")
    print("Next: git add app/reference_images && git commit -m \"Add IDRiD reference images\" && git push")


if __name__ == "__main__":
    main()
