"""Is this image a retinal fundus photograph?

The classifier always answers with one of the five DR grades, even for a selfie
or a screenshot, so uploads are checked first. This is a rule-based check using
properties every fundus image has; it is not a trained detector:

Raw colour fundus photo
  * dark corners around the field of view
  * one large, solid, round-ish bright region (the retina)
  * red-orange colour inside it: red clearly stronger than green, strong saturation

Already preprocessed (Ben Graham) image
  * neutral grey background (detected by looks_preprocessed)
  * colour balanced around grey (red = green = blue within a few percent)
  * a large textured region (retina) - flat or text-like images fail

Tuned on fundus photos from IDRiD and the project's samples, and on portraits,
plant photos, certificates, screenshots, noise and gradients (tests/test_fundus_validator.py).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.preprocessing.resize_normalize import looks_preprocessed, textured_fov_mask


@dataclass
class FundusCheck:
    is_fundus: bool
    kind: str          # "raw", "preprocessed" or "unknown"
    reason: str        # human-readable explanation when rejected


def _small(img: np.ndarray, side: int = 256) -> np.ndarray:
    h, w = img.shape[:2]
    s = side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _check_raw(im: np.ndarray) -> FundusCheck:
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    k = max(4, min(im.shape[:2]) // 20)
    corners = np.concatenate([gray[:k, :k].ravel(), gray[:k, -k:].ravel(),
                              gray[-k:, :k].ravel(), gray[-k:, -k:].ravel()])
    if (corners < 30).mean() < 0.6:
        return FundusCheck(False, "unknown", "no dark border around a round field of view")

    mask = (gray > 20).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return FundusCheck(False, "unknown", "no bright retina region")
    mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    area = mask.mean()
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    solidity = cv2.contourArea(contour) / max(cv2.contourArea(cv2.convexHull(contour)), 1)
    if not (0.3 <= area <= 0.98) or solidity < 0.93:
        return FundusCheck(False, "unknown", "the bright region is not a single round field of view")

    inside = mask.astype(bool)
    b, g, r = im[inside].reshape(-1, 3).astype(np.float64).mean(axis=0)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[inside]
    red_hue = ((hsv[:, 0] < 25) | (hsv[:, 0] > 165)).mean()
    saturation = float(np.median(hsv[:, 1]))
    if r / max(g, 1) < 1.25 or red_hue < 0.7 or saturation < 60:
        return FundusCheck(False, "unknown", "the colours do not match a retina (red-orange fundus)")

    return FundusCheck(True, "raw", "")


def _check_preprocessed(im: np.ndarray) -> FundusCheck:
    b, g, r = im.reshape(-1, 3).astype(np.float64).mean(axis=0)
    if abs(r / max(g, 1) - 1) > 0.05 or abs(g / max(b, 1) - 1) > 0.05 or not (95 <= g <= 165):
        return FundusCheck(False, "unknown", "not the neutral grey look of a preprocessed fundus image")
    retina = textured_fov_mask(_small(im, 512)).mean()
    if not (0.35 <= retina <= 0.99):
        return FundusCheck(False, "unknown", "no round textured retina region")
    return FundusCheck(True, "preprocessed", "")


def check_fundus(img: np.ndarray) -> FundusCheck:
    im = _small(img)
    if looks_preprocessed(im):
        return _check_preprocessed(im)
    return _check_raw(im)
