"""
Unified quantification interface.

This file imports basic quantification functions from quantify_basic.py.
Later, medium and advanced modules can also be integrated here.
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Tuple

import numpy as np

from .quantify_basic import (
    calculate_lung_volume_baseline,
    calculate_lung_volume_proposed,
    calculate_emphysema_index_baseline,
    calculate_emphysema_index_proposed,
    calculate_liver_fat_baseline,
    calculate_liver_fat_proposed,
    calculate_basic_quantification,
    save_results_json,
    save_results_csv,
)


Spacing = Tuple[float, float, float]


def run_basic_quantification(
    image: np.ndarray,
    lung_mask: Optional[np.ndarray] = None,
    liver_mask: Optional[np.ndarray] = None,
    spacing: Spacing = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """
    Public interface for Member A basic quantification module.

    Parameters
    ----------
    image:
        3D CT image in HU.
    lung_mask:
        Lung segmentation mask.
    liver_mask:
        Liver segmentation mask.
    spacing:
        Voxel spacing in mm.

    Returns
    -------
    results:
        Dictionary containing all basic quantification results.
    """
    return calculate_basic_quantification(
        image=image,
        lung_mask=lung_mask,
        liver_mask=liver_mask,
        spacing=spacing,
    )