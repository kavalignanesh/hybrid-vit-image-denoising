
import cv2
import os

INPUT_DIR = "dataset/noisy"
OUTPUT_DIR = "outputs/filter_results/gaussian"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def apply_gaussian(img, kernel_size=(5, 5), sigma=0):
    """
    Apply Gaussian filtering to a color image.

    Parameters:
        img: Input BGR image
        kernel_size: Gaussian kernel size
        sigma: Standard deviation (0 = automatic)

    Returns:
        Denoised BGR image
    """
    if img is None:
        raise ValueError("Input image is empty")

    return cv2.GaussianBlur(img, kernel_size, sigma)


def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_name in sorted(os.listdir(INPUT_DIR)):
        img_path = os.path.join(INPUT_DIR, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            continue

        denoised = apply_gaussian(img)

        save_path = os.path.join(OUTPUT_DIR, img_name)
        cv2.imwrite(save_path, denoised)

    print("Gaussian filtering completed successfully!")


if __name__ == "__main__":
    process_dataset()
