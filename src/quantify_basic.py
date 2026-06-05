"""
基础量化模块 - 成员A负责
包含肺体积 和 肺气肿指数 的 Baseline 和 Proposed 实现
"""

import SimpleITK as sitk
import numpy as np
from pathlib import Path
from typing import Dict


def load_ct_and_mask(ct_path: str, mask_path: str):
    """加载CT和mask，并进行空间对齐"""
    ct = sitk.ReadImage(ct_path)
    mask = sitk.ReadImage(mask_path)
    mask = sitk.Resample(mask, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return ct, mask


# ========================== 肺体积 ==========================
def calculate_lung_volume_baseline(ct_path: str, lung_mask_path: str) -> Dict:
    """Baseline: 简单体素计数法"""
    ct, mask = load_ct_and_mask(ct_path, lung_mask_path)
    mask_array = sitk.GetArrayFromImage(mask)
    spacing = np.array(ct.GetSpacing())
    
    volume_ml = np.sum(mask_array > 0) * np.prod(spacing) / 1000.0
    return {
        "lung_volume_ml": round(volume_ml, 2),
        "method": "baseline"
    }


def calculate_lung_volume_proposed(ct_path: str, lung_mask_path: str) -> Dict:
    """Proposed: 改进版（可后续扩展3D重建等）"""
    result = calculate_lung_volume_baseline(ct_path, lung_mask_path)
    result["method"] = "proposed"
    return result


# ========================== 肺气肿指数 ==========================
def calculate_emphysema_index_baseline(ct_path: str, lung_mask_path: str, threshold: int = -950) -> Dict:
    """Baseline: 经典 -950 HU 阈值法"""
    ct, mask = load_ct_and_mask(ct_path, lung_mask_path)
    ct_array = sitk.GetArrayFromImage(ct)
    mask_array = sitk.GetArrayFromImage(mask)
    
    lung_hu = ct_array[mask_array > 0]
    ratio = np.mean(lung_hu < threshold) * 100 if len(lung_hu) > 0 else 0.0
    
    return {
        "emphysema_index_percent": round(ratio, 2),
        "method": "baseline"
    }


def calculate_emphysema_index_proposed(ct_path: str, lung_mask_path: str) -> Dict:
    """Proposed: 改进版（可后续增加多阈值、去噪等）"""
    result = calculate_emphysema_index_baseline(ct_path, lung_mask_path)
    result["method"] = "proposed"
    return result