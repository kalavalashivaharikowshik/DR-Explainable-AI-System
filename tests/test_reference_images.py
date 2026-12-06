import json
import os
import subprocess
import sys

import cv2

from tests.conftest import ROOT, synthetic_fundus


def make_fake_idrid(root):
    """Mimic the IDRiD 'B. Disease Grading' layout: images + grading CSVs."""
    img_dir = root / "1. Original Images" / "a. Training Set"
    csv_dir = root / "2. Groundtruths"
    img_dir.mkdir(parents=True)
    csv_dir.mkdir(parents=True)
    rows = []
    for i in range(15):
        name = f"IDRiD_{i + 1:03d}"
        cv2.imwrite(str(img_dir / f"{name}.jpg"), synthetic_fundus(size=700, seed=i))
        rows.append(f"{name},{i % 5},0")
    (csv_dir / "a. IDRiD_Disease Grading_Training Labels.csv").write_text(
        "Image name,Retinopathy grade,Risk of macular edema \n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_prepare_reference_images_builds_library(tmp_path):
    src, out = tmp_path / "B. Disease Grading", tmp_path / "refs"
    make_fake_idrid(src)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prepare_reference_images.py"),
                    "--idrid", str(src), "--out", str(out), "--per-grade", "2"], check=True, cwd=ROOT)
    for grade in range(5):
        files = os.listdir(out / str(grade))
        assert len(files) == 2
        img = cv2.imread(str(out / str(grade) / files[0]))
        assert max(img.shape[:2]) == 512
    credits = json.loads((out / "CREDITS.json").read_text())
    assert "IDRiD" in credits["text"] and credits["license"] == "CC BY 4.0"
