
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CLEAN_DIR = "dataset/clean"
NOISY_DIR = "dataset/noisy"


def evaluate_baseline():
    psnr_values = []
    ssim_values = []

    image_files = sorted(os.listdir(CLEAN_DIR))

    for filename in image_files:
        clean_path = os.path.join(CLEAN_DIR, filename)
        noisy_path = os.path.join(NOISY_DIR, filename)

        clean = cv2.imread(clean_path)
        noisy = cv2.imread(noisy_path)

        if clean is None or noisy is None:
            print(f"Skipping invalid image: {filename}")
            continue

        if clean.shape != noisy.shape:
            print(f"Skipping mismatched image: {filename}")
            continue

        psnr = peak_signal_noise_ratio(
            clean, noisy, data_range=255
        )

        ssim = structural_similarity(
            clean, noisy,
            channel_axis=-1,
            data_range=255
        )

        psnr_values.append(psnr)
        ssim_values.append(ssim)

    if not psnr_values:
        print("No valid image pairs found.")
        return

    print("\n===== BASELINE EVALUATION =====")
    print(f"Images evaluated: {len(psnr_values)}")
    print(f"Average PSNR: {np.mean(psnr_values):.2f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
    print("================================")


if __name__ == "__main__":
    evaluate_baseline()
