"""
Run Member A basic quantification on one LIDC-IDRI processed case.

Usage:
python scripts/test_lidc_basic.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lidc import load_lidc_case
from src.quantify import run_basic_quantification
from src.quantify_basic import save_results_json, save_results_csv


def main():
    dataset_root = Path("data/LIDC_IDRI_PROCESSED")
    case_id = "LIDC-IDRI-0001"

    image, lung_mask, spacing = load_lidc_case(
        dataset_root=dataset_root,
        case_id=case_id,
    )

    results = run_basic_quantification(
        image=image,
        lung_mask=lung_mask,
        liver_mask=None,
        spacing=spacing,
    )

    output_json = Path("outputs") / f"{case_id}_basic_quant.json"
    output_csv = Path("outputs") / f"{case_id}_basic_quant.csv"

    save_results_json(results, output_json)
    save_results_csv(results, output_csv)

    print(f"Finished LIDC basic quantification for {case_id}")
    print(f"Saved JSON to: {output_json}")
    print(f"Saved CSV to: {output_csv}")


if __name__ == "__main__":
    main()