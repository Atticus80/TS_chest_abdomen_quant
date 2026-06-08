"""
Dataset adapter for LIDC_IDRI_PROCESSED.

Expected local structure:

data/LIDC_IDRI_PROCESSED/
├── images/
│   ├── LIDC-IDRI-0001_img.nii.gz
│   └── ...
└── masks/
    ├── LIDC-IDRI-0001_msk.nii.gz
    └── ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np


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


def get_lidc_paths(dataset_root: str | Path, case_id: str) -> tuple[Path, Path]:
    dataset_root = Path(dataset_root)

    image_path = dataset_root / "images" / f"{case_id}_img.nii.gz"
    mask_path = dataset_root / "masks" / f"{case_id}_msk.nii.gz"

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if not mask_path.exists():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    return image_path, mask_path


def load_lidc_case(
    dataset_root: str | Path,
    case_id: str,
) -> tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    image_path, mask_path = get_lidc_paths(dataset_root, case_id)

    image = load_nifti_array(image_path)
    mask = load_nifti_array(mask_path)
    spacing = load_nifti_spacing(image_path)

    lung_mask = (mask > 0).astype(np.uint8)

    if image.shape != lung_mask.shape:
        raise ValueError(
            f"Image and mask shape mismatch: image={image.shape}, mask={lung_mask.shape}"
        )

    return image, lung_mask, spacing