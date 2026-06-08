"""
Run Member A liver quantification on one AMOS22 CT case.

Before running, update image_path and label_path according to your local dataset structure.

Usage:
python scripts/test_amos_liver_basic.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_amos import load_amos_liver_case
from src.quantify import run_basic_quantification
from src.quantify_basic import save_results_json, save_results_csv


def main():
    # TODO: Change these paths after you download one AMOS case.
    image_path = Path("data/amos22-ct-dataset/valid/imagesVa/amos_0001.nii.gz")
    label_path = Path("data/amos22-ct-dataset/valid/labelsVa/amos_0001.nii.gz")

    image, liver_mask, spacing = load_amos_liver_case(
        image_path=image_path,
        label_path=label_path,
        liver_label=6,
    )

    results = run_basic_quantification(
        image=image,
        lung_mask=None,
        liver_mask=liver_mask,
        spacing=spacing,
    )

    case_id = image_path.name.replace(".nii.gz", "")

    output_json = Path("outputs") / f"{case_id}_amos_liver_basic_quant.json"
    output_csv = Path("outputs") / f"{case_id}_amos_liver_basic_quant.csv"

    save_results_json(results, output_json)
    save_results_csv(results, output_csv)

    print(f"Finished AMOS liver quantification for {case_id}")
    print(f"Saved JSON to: {output_json}")
    print(f"Saved CSV to: {output_csv}")


if __name__ == "__main__":
    main()