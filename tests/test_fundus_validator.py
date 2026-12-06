import glob
import os

import cv2
import numpy as np
import pytest

from src.quality_assessment.fundus_validator import check_fundus
from tests.conftest import ROOT, synthetic_fundus

REFERENCE = sorted(glob.glob(os.path.join(ROOT, "app", "reference_images", "*", "*.jpg")))
SCREENSHOTS = sorted(glob.glob(os.path.join(ROOT, "docs", "images", "*.jpg")))


@pytest.mark.skipif(not REFERENCE, reason="no reference images")
@pytest.mark.parametrize("path", REFERENCE, ids=os.path.basename)
def test_real_fundus_photos_are_accepted(path):
    img = cv2.imread(path)
    result = check_fundus(img)
    assert result.is_fundus and result.kind == "raw", result.reason


@pytest.mark.skipif(not REFERENCE, reason="no reference images")
def test_accepts_resized_and_compressed_fundus():
    img = cv2.imread(REFERENCE[-1])
    variants = [cv2.resize(img, None, fx=4, fy=4), cv2.resize(img, (200, 200 * img.shape[0] // img.shape[1])),
                cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], cv2.IMREAD_COLOR)]
    assert all(check_fundus(v).is_fundus for v in variants)


@pytest.mark.parametrize("seed", range(3))
def test_synthetic_raw_and_preprocessed_fundus_accepted(seed):
    assert check_fundus(synthetic_fundus(seed=seed)).kind == "raw"
    assert check_fundus(synthetic_fundus(preprocessed=True, seed=seed)).kind == "preprocessed"


def _negatives():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:600, :800]
    portrait = np.zeros((600, 800, 3), np.uint8)
    portrait[:] = (200, 190, 170)                                   # light wall behind a person
    cv2.ellipse(portrait, (400, 300), (140, 190), 0, 0, 360, (120, 150, 210), -1)   # face
    cv2.rectangle(portrait, (250, 470), (550, 600), (60, 40, 30), -1)               # shirt
    document = np.full((800, 600, 3), 255, np.uint8)
    for y in range(60, 760, 28):
        cv2.line(document, (50, y), (550, y), (40, 40, 40), 3)
    negatives = {
        "noise": rng.integers(0, 255, (600, 800, 3), dtype=np.uint8),
        "grey noise": np.clip(rng.normal(128, 30, (500, 500, 1)), 0, 255).repeat(3, 2).astype(np.uint8),
        "white": np.full((500, 500, 3), 255, np.uint8),
        "black": np.zeros((500, 500, 3), np.uint8),
        "flat grey": np.full((500, 500, 3), 128, np.uint8),
        "flat orange": np.full((500, 500, 3), (30, 110, 220), np.uint8),
        "gradient": np.dstack([(xx / 800 * 255), (yy / 600 * 255), np.full_like(xx, 120)]).astype(np.uint8),
        "portrait": portrait,
        "document": document,
    }
    for path in SCREENSHOTS:   # screenshots of this app, some containing small retina images
        negatives[os.path.basename(path)] = cv2.imread(path)
    return negatives


@pytest.mark.parametrize("name,img", list(_negatives().items()), ids=lambda v: v if isinstance(v, str) else "")
def test_non_fundus_images_are_rejected(name, img):
    result = check_fundus(img)
    assert not result.is_fundus, name
    assert result.reason
