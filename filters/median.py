
import cv2
import os

INPUT_DIR = "dataset/noisy"
OUTPUT_DIR = "outputs/filter_results/median"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def apply_median(img, kernel_size=5):
    """
    Apply Median filtering to a color image.

    Parameters:
        img: Input BGR image
        kernel_size: Median filter window size (must be odd)

    Returns:
        Denoised BGR image
    """
    if img is None:
        raise ValueError("Input image is empty.")

    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("Kernel size must be an odd integer >= 3.")

    return cv2.medianBlur(img, kernel_size)


def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_name in sorted(os.listdir(INPUT_DIR)):
        img_path = os.path.join(INPUT_DIR, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            continue

        denoised = apply_median(img)

        save_path = os.path.join(OUTPUT_DIR, img_name)
        cv2.imwrite(save_path, denoised)

    print("Median filtering completed successfully!")


if __name__ == "__main__":
    process_dataset()
