
import cv2
import os

INPUT_DIR = "dataset/noisy"
OUTPUT_DIR = "outputs/filter_results/bilateral"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def apply_bilateral(img, diameter=9, sigma_color=75, sigma_space=75):
    """
    Apply Bilateral filtering to a color image.

    Parameters:
        img: Input BGR image
        diameter: Pixel neighborhood diameter
        sigma_color: Filter sigma in color space
        sigma_space: Filter sigma in coordinate space

    Returns:
        Edge-preserving denoised BGR image
    """
    if img is None:
        raise ValueError("Input image is empty.")

    return cv2.bilateralFilter(
        img,
        diameter,
        sigma_color,
        sigma_space
    )


def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_name in sorted(os.listdir(INPUT_DIR)):
        img_path = os.path.join(INPUT_DIR, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            continue

        denoised = apply_bilateral(img)

        save_path = os.path.join(OUTPUT_DIR, img_name)
        cv2.imwrite(save_path, denoised)

    print("Bilateral filtering completed successfully!")


if __name__ == "__main__":
    process_dataset()
