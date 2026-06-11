"""
Medium-level quantification module.

Member B module after removing TS model fine-tuning.

Implemented metrics:
1. Liver fat infiltration
   - Baseline: mean HU
   - Proposed: robust HU + low-HU fraction + histogram analysis

2. Pancreatic parenchymal atrophy
   - Baseline: pancreas volume
   - Proposed: volume + density joint analysis

This module uses existing segmentation masks and does not perform model training.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


ArrayLike = np.ndarray
Spacing = Tuple[float, float, float]


def _validate_image_and_mask(image: ArrayLike, mask: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate image and binary mask.
    """
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask) > 0

    if image.shape != mask.shape:
        raise ValueError(f"Image and mask shape mismatch: image={image.shape}, mask={mask.shape}")

    if image.ndim != 3:
        raise ValueError(f"Expected 3D image, got ndim={image.ndim}")

    return image, mask


def _validate_spacing(spacing: Spacing) -> Spacing:
    """
    Validate voxel spacing.
    """
    if spacing is None:
        raise ValueError("spacing cannot be None")

    if len(spacing) != 3:
        raise ValueError(f"spacing should have 3 values, got {spacing}")

    spacing = tuple(float(x) for x in spacing)

    if any(x <= 0 for x in spacing):
        raise ValueError(f"spacing values must be positive, got {spacing}")

    return spacing


def calculate_voxel_volume_ml(spacing: Spacing) -> float:
    """
    Convert voxel spacing in mm to voxel volume in mL.

    1 mL = 1000 mm^3
    """
    spacing = _validate_spacing(spacing)
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    return voxel_volume_mm3 / 1000.0


def calculate_organ_volume_ml(mask: ArrayLike, spacing: Spacing) -> float:
    """
    Calculate organ volume from binary mask.
    """
    mask = np.asarray(mask) > 0
    voxel_count = int(np.sum(mask))
    voxel_volume_ml = calculate_voxel_volume_ml(spacing)
    return float(voxel_count * voxel_volume_ml)


# ============================================================
# 1. Liver fat infiltration
# ============================================================

def calculate_liver_fat_medium_baseline(
    image: ArrayLike,
    liver_mask: ArrayLike,
) -> Dict[str, Any]:
    """
    Baseline liver fat infiltration quantification.

    Method:
    - Calculate mean HU inside the whole liver mask.
    """
    image, liver_mask = _validate_image_and_mask(image, liver_mask)
    liver_values = image[liver_mask]

    if liver_values.size == 0:
        return {
            "metric": "liver_fat_infiltration",
            "method": "medium_baseline",
            "voxel_count": 0,
            "mean_hu": None,
            "std_hu": None,
            "status": "empty_liver_mask",
        }

    mean_hu = float(np.mean(liver_values))
    std_hu = float(np.std(liver_values))

    return {
        "metric": "liver_fat_infiltration",
        "method": "medium_baseline",
        "voxel_count": int(liver_values.size),
        "mean_hu": mean_hu,
        "std_hu": std_hu,
        "status": interpret_liver_hu(mean_hu),
    }


def calculate_liver_fat_medium_proposed(
    image: ArrayLike,
    liver_mask: ArrayLike,
    low_hu_threshold: float = 40.0,
) -> Dict[str, Any]:
    """
    Proposed liver fat infiltration quantification.

    Method:
    - Use all liver voxels as dense ROI sampling.
    - Calculate robust HU statistics.
    - Calculate low-HU fraction.
    - Calculate histogram distribution.

    This approximates multi-ROI + histogram analysis without manually drawing ROIs.
    """
    image, liver_mask = _validate_image_and_mask(image, liver_mask)
    liver_values = image[liver_mask]

    if liver_values.size == 0:
        return {
            "metric": "liver_fat_infiltration",
            "method": "medium_proposed",
            "voxel_count": 0,
            "status": "empty_liver_mask",
        }

    p5 = float(np.percentile(liver_values, 5))
    p25 = float(np.percentile(liver_values, 25))
    p50 = float(np.percentile(liver_values, 50))
    p75 = float(np.percentile(liver_values, 75))
    p95 = float(np.percentile(liver_values, 95))

    robust_values = liver_values[(liver_values >= p5) & (liver_values <= p95)]

    robust_mean_hu = float(np.mean(robust_values))
    robust_std_hu = float(np.std(robust_values))

    low_hu_fraction = float(np.mean(liver_values < low_hu_threshold))
    low_hu_percent = low_hu_fraction * 100.0

    hist_counts, hist_bins = np.histogram(
        liver_values,
        bins=20,
        range=(-100, 150),
    )

    return {
        "metric": "liver_fat_infiltration",
        "method": "medium_proposed",
        "voxel_count": int(liver_values.size),
        "robust_mean_hu": robust_mean_hu,
        "robust_std_hu": robust_std_hu,
        "percentiles": {
            "p5": p5,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p95": p95,
        },
        "low_hu_threshold": float(low_hu_threshold),
        "low_hu_fraction": low_hu_fraction,
        "low_hu_percent": low_hu_percent,
        "histogram": {
            "counts": hist_counts.astype(int).tolist(),
            "bins": hist_bins.astype(float).tolist(),
        },
        "status": interpret_liver_hu(robust_mean_hu),
    }


def interpret_liver_hu(mean_hu: float) -> str:
    """
    Simple engineering-level interpretation for liver HU.

    This is not a clinical diagnosis.
    """
    if mean_hu < 40:
        return "possible_fatty_liver_low_hu"
    if mean_hu < 50:
        return "borderline_low_liver_hu"
    return "normal_or_high_liver_hu"


# ============================================================
# 2. Pancreatic parenchymal atrophy
# ============================================================

def calculate_pancreas_atrophy_baseline(
    pancreas_mask: ArrayLike,
    spacing: Spacing,
) -> Dict[str, Any]:
    """
    Baseline pancreatic parenchymal atrophy quantification.

    Method:
    - Calculate pancreas volume from segmentation mask.
    """
    pancreas_mask = np.asarray(pancreas_mask) > 0
    spacing = _validate_spacing(spacing)

    voxel_count = int(np.sum(pancreas_mask))
    volume_ml = calculate_organ_volume_ml(pancreas_mask, spacing)

    return {
        "metric": "pancreas_parenchymal_atrophy",
        "method": "medium_baseline",
        "voxel_count": voxel_count,
        "volume_ml": volume_ml,
        "status": interpret_pancreas_volume(volume_ml),
    }


def calculate_pancreas_atrophy_proposed(
    image: ArrayLike,
    pancreas_mask: ArrayLike,
    spacing: Spacing,
    low_density_threshold: float = 30.0,
) -> Dict[str, Any]:
    """
    Proposed pancreatic parenchymal atrophy quantification.

    Method:
    - Calculate pancreas volume.
    - Calculate pancreas HU density statistics.
    - Calculate low-density fraction.
    - Combine volume and density for atrophy-related status.
    """
    image, pancreas_mask = _validate_image_and_mask(image, pancreas_mask)
    spacing = _validate_spacing(spacing)

    pancreas_values = image[pancreas_mask]

    if pancreas_values.size == 0:
        return {
            "metric": "pancreas_parenchymal_atrophy",
            "method": "medium_proposed",
            "voxel_count": 0,
            "status": "empty_pancreas_mask",
        }

    volume_ml = calculate_organ_volume_ml(pancreas_mask, spacing)

    mean_hu = float(np.mean(pancreas_values))
    std_hu = float(np.std(pancreas_values))
    median_hu = float(np.median(pancreas_values))

    low_density_fraction = float(np.mean(pancreas_values < low_density_threshold))
    low_density_percent = low_density_fraction * 100.0

    p10 = float(np.percentile(pancreas_values, 10))
    p90 = float(np.percentile(pancreas_values, 90))

    status = interpret_pancreas_atrophy(
        volume_ml=volume_ml,
        mean_hu=mean_hu,
        low_density_percent=low_density_percent,
    )

    return {
        "metric": "pancreas_parenchymal_atrophy",
        "method": "medium_proposed",
        "voxel_count": int(pancreas_values.size),
        "volume_ml": volume_ml,
        "mean_hu": mean_hu,
        "std_hu": std_hu,
        "median_hu": median_hu,
        "p10_hu": p10,
        "p90_hu": p90,
        "low_density_threshold": float(low_density_threshold),
        "low_density_fraction": low_density_fraction,
        "low_density_percent": low_density_percent,
        "status": status,
    }


def interpret_pancreas_volume(volume_ml: float) -> str:
    """
    Simple engineering-level interpretation for pancreas volume.
    """
    if volume_ml <= 0:
        return "invalid_pancreas_volume"
    if volume_ml < 30:
        return "possible_low_pancreas_volume"
    return "volume_in_expected_range"


def interpret_pancreas_atrophy(
    volume_ml: float,
    mean_hu: float,
    low_density_percent: float,
) -> str:
    """
    Combine volume and density for simple atrophy-related status.

    This is not a clinical diagnosis.
    """
    low_volume = volume_ml < 30
    low_density = mean_hu < 30 or low_density_percent > 50

    if low_volume and low_density:
        return "possible_pancreatic_atrophy_with_low_density"
    if low_volume:
        return "possible_pancreatic_atrophy_low_volume"
    if low_density:
        return "possible_pancreatic_fatty_replacement_or_low_density"
    return "no_obvious_atrophy_pattern"


# ============================================================
# Combined interface
# ============================================================

def calculate_medium_quantification(
    image: ArrayLike,
    liver_mask: ArrayLike | None = None,
    pancreas_mask: ArrayLike | None = None,
    spacing: Spacing = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """
    Run all available Member B medium-level quantification metrics.
    """
    results: Dict[str, Any] = {
        "module": "quantify_medium",
        "spacing": tuple(float(x) for x in spacing),
        "results": {},
    }

    if liver_mask is not None:
        results["results"]["liver_fat_medium_baseline"] = calculate_liver_fat_medium_baseline(
            image=image,
            liver_mask=liver_mask,
        )
        results["results"]["liver_fat_medium_proposed"] = calculate_liver_fat_medium_proposed(
            image=image,
            liver_mask=liver_mask,
        )

    if pancreas_mask is not None:
        results["results"]["pancreas_atrophy_baseline"] = calculate_pancreas_atrophy_baseline(
            pancreas_mask=pancreas_mask,
            spacing=spacing,
        )
        results["results"]["pancreas_atrophy_proposed"] = calculate_pancreas_atrophy_proposed(
            image=image,
            pancreas_mask=pancreas_mask,
            spacing=spacing,
        )

    return results