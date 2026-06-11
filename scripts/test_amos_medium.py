"""
Run Member B medium-level quantification on one AMOS22 CT case.

This script does not perform TS model fine-tuning.
It only tests liver and pancreas quantification using existing AMOS labels.

Usage:
python scripts/test_amos_medium.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_amos import load_amos_liver_pancreas_case
from src.quantify_basic import save_results_json, save_results_csv
from src.quantify_medium import calculate_medium_quantification


def main():
    # Change these paths if your local AMOS structure is different.
    image_path = Path("data/amos22-ct-dataset/valid/imagesVa/amos_0001.nii.gz")
    label_path = Path("data/amos22-ct-dataset/valid/labelsVa/amos_0001.nii.gz")

    image, liver_mask, pancreas_mask, spacing = load_amos_liver_pancreas_case(
        image_path=image_path,
        label_path=label_path,
        liver_label=6,
        pancreas_label=10,
    )

    results = calculate_medium_quantification(
        image=image,
        liver_mask=liver_mask,
        pancreas_mask=pancreas_mask,
        spacing=spacing,
    )

    case_id = image_path.name.replace(".nii.gz", "")

    output_json = Path("outputs") / f"{case_id}_medium_quant.json"
    output_csv = Path("outputs") / f"{case_id}_medium_quant.csv"

    save_results_json(results, output_json)
    save_results_csv(results, output_csv)

    print(f"Finished AMOS medium quantification for {case_id}")
    print(f"Saved JSON to: {output_json}")
    print(f"Saved CSV to: {output_csv}")


if __name__ == "__main__":
    main()