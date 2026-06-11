import numpy as np

from src.quantify import run_basic_quantification
from src.quantify_basic import save_results_json, save_results_csv


def main():
    # Create fake 3D CT image
    image = np.random.normal(loc=-700, scale=120, size=(64, 64, 64)).astype(np.float32)

    # Fake lung mask
    lung_mask = np.zeros_like(image, dtype=np.uint8)
    lung_mask[10:50, 10:50, 10:50] = 1

    # Add some emphysema-like voxels
    image[20:30, 20:30, 20:30] = -970

    # Fake liver mask
    liver_mask = np.zeros_like(image, dtype=np.uint8)
    liver_mask[35:55, 20:45, 20:45] = 1
    image[liver_mask > 0] = 45

    spacing = (1.0, 1.0, 1.0)

    results = run_basic_quantification(
        image=image,
        lung_mask=lung_mask,
        liver_mask=liver_mask,
        spacing=spacing,
    )

    save_results_json(results, "outputs/basic_quant_results.json")
    save_results_csv(results, "outputs/basic_quant_results.csv")

    print("Basic quantification finished.")
    print(results)


if __name__ == "__main__":
    main()