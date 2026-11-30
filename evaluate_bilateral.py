
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CLEAN_DIR = "dataset/clean"
OUTPUT_DIR = "outputs/filter_results/bilateral"


def evaluate_bilateral():
    psnr_values = []
    ssim_values = []

    for filename in sorted(os.listdir(CLEAN_DIR)):
        clean_path = os.path.join(CLEAN_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        clean = cv2.imread(clean_path)
        denoised = cv2.imread(output_path)

        if clean is None or denoised is None:
            continue

        if clean.shape != denoised.shape:
            print(f"Shape mismatch: {filename}")
            continue

        psnr = peak_signal_noise_ratio(
            clean, denoised, data_range=255
        )

        ssim = structural_similarity(
            clean, denoised,
            channel_axis=-1,
            data_range=255
        )

        psnr_values.append(psnr)
        ssim_values.append(ssim)

    if not psnr_values:
        print("No valid images found.")
        return

    print("\n===== BILATERAL EVALUATION =====")
    print(f"Images evaluated: {len(psnr_values)}")
    print(f"Average PSNR: {np.mean(psnr_values):.2f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
    print("================================")


if __name__ == "__main__":
    evaluate_bilateral()
