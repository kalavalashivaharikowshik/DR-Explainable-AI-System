"""Reference cases for side-by-side comparison.

Put example images in data/reference_images/<class index>/ (0 = No DR ... 4 =
Proliferative). If the folder is missing the feature is simply disabled.
"""

import os
import random

from src.config.config import ALLOWED_EXTENSIONS, CLASS_NAMES, REFERENCE_DIR


def list_reference_images(class_index: int):
    folder = os.path.join(REFERENCE_DIR, str(class_index))
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS and not f.startswith(".")
    )


def reference_url(class_index: int, filename: str) -> str:
    return f"/api/reference/{class_index}/{filename}"


def get_reference_images(prediction: str):
    """One example of the predicted grade plus one contrasting example (or None).

    The contrast is Proliferative DR, or No DR when the prediction itself is
    Proliferative, so the two references never show the same grade twice.
    """
    class_index = CLASS_NAMES.index(prediction)
    last = len(CLASS_NAMES) - 1
    contrast_index = 0 if class_index == last else last

    same_files = list_reference_images(class_index)
    contrast_files = list_reference_images(contrast_index)
    same = random.choice(same_files) if same_files else None
    contrast = random.choice(contrast_files) if contrast_files else None

    return {
        "same_class_example": reference_url(class_index, same) if same else None,
        "contrast_example": reference_url(contrast_index, contrast) if contrast else None,
        "contrast_label": CLASS_NAMES[contrast_index],
    }
