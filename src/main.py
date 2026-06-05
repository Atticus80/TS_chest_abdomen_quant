"""
主流程模块 - 成员C负责
已接入基础量化指标
"""
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
from pathlib import Path
from datetime import datetime

# 导入分割模块
from src.segment import Segmentor

# 导入成员A的基础量化模块
from src.quantify_basic import (
    calculate_lung_volume_baseline,
    calculate_lung_volume_proposed,
    calculate_emphysema_index_baseline,
    calculate_emphysema_index_proposed
)


class QuantPipeline:
    """胸腹部CT量化分析主流程"""
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.segmentor = Segmentor(output_base_dir="output")

    def process_case(self, ct_path: str, case_name: str = None, mode: str = "original"):
        """处理单个病例"""
        if case_name is None:
            case_name = Path(ct_path).stem

        print(f"\n{'='*70}")
        print(f"开始处理病例: {case_name} | 模式: {mode.upper()}")
        print(f"{'='*70}\n")

        # 1. 分割
        masks = self.segmentor.segment(
            input_path=ct_path,
            case_name=case_name,
            mode=mode,
            fast=True,
            preview=False
        )

        results = {
            "case_name": case_name,
            "mode": mode,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        # 2. 量化计算（成员A负责的部分）
        # 智能查找肺mask（兼容多种命名）
        lung_mask = None
        lung_keys = ["lung", "lung_upper_lobe_right", "lung_upper_lobe_left", 
                     "lung_lower_lobe_right", "lung_lower_lobe_left"]
        
        for key in lung_keys:
            if key in masks:
                lung_mask = masks[key]
                break

        if lung_mask:
            print(f"找到肺mask: {Path(lung_mask).name}")
            results.update(calculate_lung_volume_baseline(lung_mask, lung_mask))
            results.update(calculate_emphysema_index_baseline(lung_mask, lung_mask))
            
            print(f"   肺体积: {results.get('lung_volume_ml')} ml")
            print(f"   气肿指数: {results.get('emphysema_index_percent')}%")
        else:
            print("⚠️  未找到肺mask，跳过肺部指标计算")

            # Proposed 版本（可后续扩展）
            # results.update(calculate_lung_volume_proposed(lung_mask, lung_mask))
            # results.update(calculate_emphysema_index_proposed(lung_mask, lung_mask))

        # 3. 保存结果
        result_file = self.output_dir / f"{case_name}_{mode}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        print(f"✅ 处理完成！结果已保存: {result_file}")
        print(f"输出指标数量: {len(results)-3}")   # 减去3个基本字段
        return results


def main():
    parser = argparse.ArgumentParser(description="胸腹部CT量化分析系统")
    parser.add_argument("--input", type=str, required=True, help="CT图像路径")
    parser.add_argument("--case_name", type=str, default=None)
    parser.add_argument("--mode", type=str, default="original", choices=["original", "finetuned"])
    
    args = parser.parse_args()

    pipeline = QuantPipeline()
    pipeline.process_case(args.input, args.case_name, args.mode)


if __name__ == "__main__":
    main()