"""
TS分割模块 - 项目基础核心
"""

from pathlib import Path
from typing import Dict, List, Optional
from totalsegmentator.python_api import totalsegmentator


class Segmentor:
    """TotalSegmentator 分割器封装类"""
    
    def __init__(self, output_base_dir: str = "output"):
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

    def segment(self,
                input_path: str,
                case_name: Optional[str] = None,
                mode: str = "original",
                roi_subset: Optional[List[str]] = None,
                fast: bool = True,
                preview: bool = True) -> Dict[str, str]:
        
        if case_name is None:
            case_name = Path(input_path).stem

        output_dir = self.output_base_dir / mode / case_name
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"🚀 开始分割 | 模式: {mode} | 病例: {case_name}")

        # 正确调用方式
        totalsegmentator(
            input=input_path,          # 关键参数
            output=str(output_dir),
            task="total",
            fast=fast,
            preview=False,
            #roi_subset=roi_subset
        )

        # 收集所有mask
        masks = {}
        for mask_file in output_dir.glob("*.nii.gz"):
            organ_name = mask_file.stem
            masks[organ_name] = str(mask_file)

        print(f"✅ 分割完成 | 模式: {mode} | 器官数量: {len(masks)}")
        return masks


# ====================== 测试代码 ======================
if __name__ == "__main__":
    segmentor = Segmentor()
    masks = segmentor.segment(
        input_path="data/ATM22/atm_case01_img.nii.gz",   # 修改为你的实际路径
        case_name="test001",
        mode="original",
        roi_subset=["lung", "liver", "pancreas"],
        fast=True
    )
    print("可用器官:", list(masks.keys()))