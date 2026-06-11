"""
Dataset adapter for AMOS22 CT dataset.

Used by Member B for:
1. Liver fat infiltration quantification
2. Pancreatic parenchymal atrophy quantification

AMOS labels are multi-organ segmentation labels.

Common AMOS label mapping:
- liver = 6
- pancreas = 10

Please verify label mapping if the script reports missing labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np


AMOS_LIVER_LABEL = 6
AMOS_PANCREAS_LABEL = 10


def load_nifti_array(path: str | Path) -> np.ndarray:
    """
    Load a NIfTI file as a numpy array.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    array = nii.get_fdata()

    return array.astype(np.float32)


def load_nifti_spacing(path: str | Path) -> Tuple[float, float, float]:
    """
    Load voxel spacing from a NIfTI header.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    spacing = nii.header.get_zooms()[:3]

    return tuple(float(x) for x in spacing)


def extract_label_mask(label_array: np.ndarray, label_value: int) -> np.ndarray:
    """
    Extract binary mask from a multi-label segmentation.
    """
    return (label_array == label_value).astype(np.uint8)


def load_amos_liver_case(
    image_path: str | Path,
    label_path: str | Path,
    liver_label: int = AMOS_LIVER_LABEL,
) -> tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    Load one AMOS CT case and extract liver mask.

    This function is kept for compatibility with earlier Member A testing.
    """
    image = load_nifti_array(image_path)
    label = load_nifti_array(label_path)
    spacing = load_nifti_spacing(image_path)

    unique_labels = np.unique(label).astype(int).tolist()

    if liver_label not in unique_labels:
        raise ValueError(
            f"Liver label {liver_label} not found. "
            f"Available labels in this case: {unique_labels}"
        )

    liver_mask = extract_label_mask(label, liver_label)

    if image.shape != liver_mask.shape:
        raise ValueError(
            f"Image and liver mask shape mismatch: image={image.shape}, mask={liver_mask.shape}"
        )

    return image, liver_mask, spacing


def load_amos_liver_pancreas_case(
    image_path: str | Path,
    label_path: str | Path,
    liver_label: int = AMOS_LIVER_LABEL,
    pancreas_label: int = AMOS_PANCREAS_LABEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    Load one AMOS CT case and extract liver and pancreas masks.

    Returns
    -------
    image:
        CT image array.
    liver_mask:
        Binary liver mask.
    pancreas_mask:
        Binary pancreas mask.
    spacing:
        Voxel spacing in mm.
    """
    image = load_nifti_array(image_path)
    label = load_nifti_array(label_path)
    spacing = load_nifti_spacing(image_path)

    unique_labels = np.unique(label).astype(int).tolist()

    if liver_label not in unique_labels:
        raise ValueError(
            f"Liver label {liver_label} not found. "
            f"Available labels in this case: {unique_labels}"
        )

    if pancreas_label not in unique_labels:
        raise ValueError(
            f"Pancreas label {pancreas_label} not found. "
            f"Available labels in this case: {unique_labels}"
        )

    liver_mask = extract_label_mask(label, liver_label)
    pancreas_mask = extract_label_mask(label, pancreas_label)

    if image.shape != liver_mask.shape:
        raise ValueError(
            f"Image and liver mask shape mismatch: image={image.shape}, mask={liver_mask.shape}"
        )

    if image.shape != pancreas_mask.shape:
        raise ValueError(
            f"Image and pancreas mask shape mismatch: image={image.shape}, mask={pancreas_mask.shape}"
        )

    return image, liver_mask, pancreas_mask, spacing