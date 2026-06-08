"""
Basic quantitative analysis module for chest-abdomen CT.

Member A module:
1. Lung volume
2. Emphysema index
3. Liver fat infiltration

Each metric provides:
- baseline method
- proposed method

Input convention:
- image: 3D CT array in HU, shape = (D, H, W) or equivalent 3D shape
- mask: binary segmentation mask, same shape as image
- spacing: voxel spacing in mm, e.g. (1.0, 1.0, 1.0)

Output convention:
- dictionary, easy to save as JSON/CSV
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

import numpy as np
import pandas as pd

try:
    from scipy import ndimage as ndi
except ImportError:
    ndi = None


ArrayLike = np.ndarray
Spacing = Tuple[float, float, float]


# ============================================================
# Basic utility functions
# ============================================================

def _validate_image_and_mask(image: ArrayLike, mask: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validate CT image and segmentation mask.

    Parameters
    ----------
    image:
        3D CT image in HU.
    mask:
        Binary mask with the same shape as image.

    Returns
    -------
    image:
        Float32 image array.
    mask:
        Boolean mask array.
    """
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask)

    if image.shape != mask.shape:
        raise ValueError(f"Image and mask shape mismatch: image={image.shape}, mask={mask.shape}")

    if image.ndim != 3:
        raise ValueError(f"Expected 3D image and mask, got image.ndim={image.ndim}")

    mask = mask > 0

    return image, mask


def _validate_spacing(spacing: Spacing) -> Spacing:
    """
    Validate voxel spacing.

    Parameters
    ----------
    spacing:
        Voxel spacing in mm, usually from medical image metadata.

    Returns
    -------
    spacing:
        Validated spacing tuple.
    """
    if spacing is None:
        raise ValueError("spacing cannot be None. Example: spacing=(1.0, 1.0, 1.0)")

    if len(spacing) != 3:
        raise ValueError(f"spacing should have 3 values, got {spacing}")

    spacing = tuple(float(x) for x in spacing)

    if any(x <= 0 for x in spacing):
        raise ValueError(f"spacing values must be positive, got {spacing}")

    return spacing


def calculate_voxel_volume_ml(spacing: Spacing) -> float:
    """
    Calculate single voxel volume in milliliters.

    1 mL = 1000 mm^3
    """
    spacing = _validate_spacing(spacing)
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    return voxel_volume_mm3 / 1000.0


def clean_binary_mask(
    mask: ArrayLike,
    min_voxels: int = 100,
    closing_iterations: int = 1,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Clean a 3D binary mask using simple morphological operations.

    This is used by proposed methods to reduce segmentation noise.

    Parameters
    ----------
    mask:
        Binary organ mask.
    min_voxels:
        Remove connected components smaller than this value.
    closing_iterations:
        Number of binary closing iterations.
    fill_holes:
        Whether to fill holes slice-wise / volume-wise.

    Returns
    -------
    cleaned_mask:
        Boolean cleaned mask.
    """
    mask = np.asarray(mask) > 0

    if ndi is None:
        # If scipy is not installed, return the original mask.
        # Better than crashing in a demo, because apparently civilization depends on demos.
        return mask

    structure = ndi.generate_binary_structure(rank=3, connectivity=1)

    cleaned = mask.copy()

    if closing_iterations > 0:
        cleaned = ndi.binary_closing(
            cleaned,
            structure=structure,
            iterations=closing_iterations,
        )

    if fill_holes:
        cleaned = ndi.binary_fill_holes(cleaned)

    labeled, num_features = ndi.label(cleaned, structure=structure)

    if num_features == 0:
        return cleaned.astype(bool)

    component_sizes = np.bincount(labeled.ravel())
    keep_labels = np.where(component_sizes >= min_voxels)[0]

    # label 0 is background, do not keep it
    keep_labels = keep_labels[keep_labels != 0]

    cleaned = np.isin(labeled, keep_labels)

    return cleaned.astype(bool)


def _safe_ratio(numerator: float, denominator: float) -> float:
    """
    Calculate ratio safely.
    """
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


# ============================================================
# 1. Lung volume
# ============================================================

def calculate_lung_volume_baseline(
    lung_mask: ArrayLike,
    spacing: Spacing,
) -> Dict[str, Any]:
    """
    Baseline lung volume calculation.

    Method:
    - Count all voxels inside lung mask
    - Convert voxel count to mL using voxel spacing
    """
    spacing = _validate_spacing(spacing)
    lung_mask = np.asarray(lung_mask) > 0

    voxel_count = int(np.sum(lung_mask))
    voxel_volume_ml = calculate_voxel_volume_ml(spacing)
    volume_ml = voxel_count * voxel_volume_ml

    return {
        "metric": "lung_volume",
        "method": "baseline",
        "voxel_count": voxel_count,
        "voxel_volume_ml": voxel_volume_ml,
        "volume_ml": float(volume_ml),
        "volume_liter": float(volume_ml / 1000.0),
    }


def calculate_lung_volume_proposed(
    lung_mask: ArrayLike,
    spacing: Spacing,
    min_voxels: int = 100,
) -> Dict[str, Any]:
    """
    Proposed lung volume calculation.

    Method:
    - Clean lung mask with 3D morphology
    - Remove small noisy components
    - Calculate corrected lung volume
    """
    spacing = _validate_spacing(spacing)
    original_mask = np.asarray(lung_mask) > 0

    cleaned_mask = clean_binary_mask(
        original_mask,
        min_voxels=min_voxels,
        closing_iterations=1,
        fill_holes=True,
    )

    original_voxel_count = int(np.sum(original_mask))
    cleaned_voxel_count = int(np.sum(cleaned_mask))

    voxel_volume_ml = calculate_voxel_volume_ml(spacing)
    volume_ml = cleaned_voxel_count * voxel_volume_ml

    return {
        "metric": "lung_volume",
        "method": "proposed",
        "original_voxel_count": original_voxel_count,
        "cleaned_voxel_count": cleaned_voxel_count,
        "removed_voxel_count": int(original_voxel_count - cleaned_voxel_count),
        "voxel_volume_ml": voxel_volume_ml,
        "volume_ml": float(volume_ml),
        "volume_liter": float(volume_ml / 1000.0),
        "postprocess": {
            "min_voxels": min_voxels,
            "closing_iterations": 1,
            "fill_holes": True,
        },
    }


# ============================================================
# 2. Emphysema index
# ============================================================

def calculate_emphysema_index_baseline(
    image: ArrayLike,
    lung_mask: ArrayLike,
    threshold_hu: float = -950.0,
) -> Dict[str, Any]:
    """
    Baseline emphysema index.

    Method:
    - Inside lung mask, count voxels with HU < -950
    - Emphysema index = low attenuation voxels / lung voxels
    """
    image, lung_mask = _validate_image_and_mask(image, lung_mask)

    lung_values = image[lung_mask]
    lung_voxel_count = int(lung_values.size)

    low_attenuation_count = int(np.sum(lung_values < threshold_hu))
    emphysema_index = _safe_ratio(low_attenuation_count, lung_voxel_count)

    return {
        "metric": "emphysema_index",
        "method": "baseline",
        "threshold_hu": float(threshold_hu),
        "lung_voxel_count": lung_voxel_count,
        "low_attenuation_voxel_count": low_attenuation_count,
        "emphysema_index": float(emphysema_index),
        "emphysema_percent": float(emphysema_index * 100.0),
    }


def calculate_emphysema_index_proposed(
    image: ArrayLike,
    lung_mask: ArrayLike,
    threshold_hu: float = -950.0,
    noise_threshold_hu: float = -1024.0,
    min_voxels: int = 100,
) -> Dict[str, Any]:
    """
    Proposed emphysema index.

    Method:
    - Clean lung mask first
    - Exclude extreme air/noise values, for example HU < -1024
    - Count HU between noise threshold and emphysema threshold

    This is still simple enough for validation, but more stable than pure baseline.
    """
    image, lung_mask = _validate_image_and_mask(image, lung_mask)

    cleaned_lung_mask = clean_binary_mask(
        lung_mask,
        min_voxels=min_voxels,
        closing_iterations=1,
        fill_holes=True,
    )

    lung_values = image[cleaned_lung_mask]
    lung_voxel_count = int(lung_values.size)

    valid_low_attenuation = (lung_values < threshold_hu) & (lung_values >= noise_threshold_hu)
    low_attenuation_count = int(np.sum(valid_low_attenuation))

    emphysema_index = _safe_ratio(low_attenuation_count, lung_voxel_count)

    return {
        "metric": "emphysema_index",
        "method": "proposed",
        "threshold_hu": float(threshold_hu),
        "noise_threshold_hu": float(noise_threshold_hu),
        "lung_voxel_count": lung_voxel_count,
        "low_attenuation_voxel_count": low_attenuation_count,
        "emphysema_index": float(emphysema_index),
        "emphysema_percent": float(emphysema_index * 100.0),
        "postprocess": {
            "min_voxels": min_voxels,
            "mask_cleaning": True,
            "extreme_noise_exclusion": True,
        },
    }


# ============================================================
# 3. Liver fat infiltration
# ============================================================

def calculate_liver_fat_baseline(
    image: ArrayLike,
    liver_mask: ArrayLike,
) -> Dict[str, Any]:
    """
    Baseline liver fat infiltration estimation.

    Method:
    - Calculate mean HU inside liver mask.
    - Lower liver HU may suggest higher fat infiltration.

    Note:
    This is a simple quantitative imaging feature, not a clinical diagnosis.
    """
    image, liver_mask = _validate_image_and_mask(image, liver_mask)

    liver_values = image[liver_mask]
    voxel_count = int(liver_values.size)

    if voxel_count == 0:
        mean_hu = 0.0
        std_hu = 0.0
    else:
        mean_hu = float(np.mean(liver_values))
        std_hu = float(np.std(liver_values))

    return {
        "metric": "liver_fat_infiltration",
        "method": "baseline",
        "voxel_count": voxel_count,
        "mean_hu": mean_hu,
        "std_hu": std_hu,
        "interpretation": interpret_liver_fat_by_hu(mean_hu),
    }


def calculate_liver_fat_proposed(
    image: ArrayLike,
    liver_mask: ArrayLike,
    lower_percentile: float = 5.0,
    upper_percentile: float = 95.0,
    min_voxels: int = 100,
) -> Dict[str, Any]:
    """
    Proposed liver fat infiltration estimation.

    Method:
    - Clean liver mask
    - Remove extreme HU outliers using percentile clipping
    - Calculate robust mean HU
    """
    image, liver_mask = _validate_image_and_mask(image, liver_mask)

    cleaned_liver_mask = clean_binary_mask(
        liver_mask,
        min_voxels=min_voxels,
        closing_iterations=1,
        fill_holes=True,
    )

    liver_values = image[cleaned_liver_mask]
    original_voxel_count = int(np.sum(liver_mask))
    cleaned_voxel_count = int(liver_values.size)

    if cleaned_voxel_count == 0:
        robust_mean_hu = 0.0
        robust_std_hu = 0.0
        lower_bound = 0.0
        upper_bound = 0.0
    else:
        lower_bound = float(np.percentile(liver_values, lower_percentile))
        upper_bound = float(np.percentile(liver_values, upper_percentile))

        clipped_values = liver_values[
            (liver_values >= lower_bound) &
            (liver_values <= upper_bound)
        ]

        robust_mean_hu = float(np.mean(clipped_values)) if clipped_values.size > 0 else 0.0
        robust_std_hu = float(np.std(clipped_values)) if clipped_values.size > 0 else 0.0

    return {
        "metric": "liver_fat_infiltration",
        "method": "proposed",
        "original_voxel_count": original_voxel_count,
        "cleaned_voxel_count": cleaned_voxel_count,
        "robust_mean_hu": robust_mean_hu,
        "robust_std_hu": robust_std_hu,
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "hu_clip_range": [lower_bound, upper_bound],
        "interpretation": interpret_liver_fat_by_hu(robust_mean_hu),
        "postprocess": {
            "min_voxels": min_voxels,
            "mask_cleaning": True,
            "percentile_outlier_removal": True,
        },
    }


def interpret_liver_fat_by_hu(mean_hu: float) -> str:
    """
    Simple rule-based interpretation for liver attenuation.

    This is only for research/demo output.
    It should not be used as a clinical diagnosis.
    """
    if mean_hu <= 40:
        return "possible_fatty_liver_low_hu"
    if mean_hu <= 50:
        return "borderline_low_liver_hu"
    return "normal_or_high_liver_hu"


# ============================================================
# Combined case-level calculation
# ============================================================

def calculate_basic_quantification(
    image: ArrayLike,
    lung_mask: Optional[ArrayLike] = None,
    liver_mask: Optional[ArrayLike] = None,
    spacing: Spacing = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """
    Run all available basic quantification metrics for one CT case.

    Parameters
    ----------
    image:
        CT image in HU.
    lung_mask:
        Lung segmentation mask.
    liver_mask:
        Liver segmentation mask.
    spacing:
        Voxel spacing in mm.

    Returns
    -------
    results:
        Dictionary containing baseline and proposed results.
    """
    results: Dict[str, Any] = {
        "module": "quantify_basic",
        "spacing": tuple(float(x) for x in spacing),
        "results": {},
    }

    if lung_mask is not None:
        results["results"]["lung_volume_baseline"] = calculate_lung_volume_baseline(
            lung_mask=lung_mask,
            spacing=spacing,
        )
        results["results"]["lung_volume_proposed"] = calculate_lung_volume_proposed(
            lung_mask=lung_mask,
            spacing=spacing,
        )
        results["results"]["emphysema_index_baseline"] = calculate_emphysema_index_baseline(
            image=image,
            lung_mask=lung_mask,
        )
        results["results"]["emphysema_index_proposed"] = calculate_emphysema_index_proposed(
            image=image,
            lung_mask=lung_mask,
        )

    if liver_mask is not None:
        results["results"]["liver_fat_baseline"] = calculate_liver_fat_baseline(
            image=image,
            liver_mask=liver_mask,
        )
        results["results"]["liver_fat_proposed"] = calculate_liver_fat_proposed(
            image=image,
            liver_mask=liver_mask,
        )

    return results


# ============================================================
# Output helpers
# ============================================================

def save_results_json(results: Dict[str, Any], output_path: str | Path) -> None:
    """
    Save quantification results to JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


def flatten_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten nested result dictionary for CSV export.
    """
    flat: Dict[str, Any] = {}

    def _flatten(prefix: str, obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                new_prefix = f"{prefix}.{key}" if prefix else str(key)
                _flatten(new_prefix, value)
        elif isinstance(obj, (list, tuple)):
            flat[prefix] = json.dumps(obj, ensure_ascii=False)
        else:
            flat[prefix] = obj

    _flatten("", results)
    return flat


def save_results_csv(results: Dict[str, Any], output_path: str | Path) -> None:
    """
    Save quantification results to CSV.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    flat = flatten_results(results)
    df = pd.DataFrame([flat])
    df.to_csv(output_path, index=False, encoding="utf-8-sig")