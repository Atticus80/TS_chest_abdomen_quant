"""
Dataset adapter for AMOS22 CT dataset.

AMOS22 is used here for liver-related quantification.

The local file structure may vary after download. This adapter receives
explicit image_path and label_path to avoid hard-coding one folder layout.

Common AMOS label mapping usually uses:
liver = 6

Please verify this label value with the downloaded dataset metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np


AMOS_LIVER_LABEL = 6


def load_nifti_array(path: str | Path) -> np.ndarray:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    array = nii.get_fdata()

    return array.astype(np.float32)


def load_nifti_spacing(path: str | Path) -> Tuple[float, float, float]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    spacing = nii.header.get_zooms()[:3]

    return tuple(float(x) for x in spacing)


def extract_label_mask(label_array: np.ndarray, label_value: int) -> np.ndarray:
    return (label_array == label_value).astype(np.uint8)


def load_amos_liver_case(
    image_path: str | Path,
    label_path: str | Path,
    liver_label: int = AMOS_LIVER_LABEL,
) -> tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    image = load_nifti_array(image_path)
    label = load_nifti_array(label_path)
    spacing = load_nifti_spacing(image_path)

    liver_mask = extract_label_mask(label, liver_label)

    if image.shape != liver_mask.shape:
        raise ValueError(
            f"Image and mask shape mismatch: image={image.shape}, mask={liver_mask.shape}"
        )

    unique_labels = np.unique(label).astype(int).tolist()

    if liver_label not in unique_labels:
        raise ValueError(
            f"Liver label {liver_label} not found. "
            f"Available labels in this case: {unique_labels}"
        )

    return image, liver_mask, spacing