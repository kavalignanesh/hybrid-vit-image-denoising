
import os
import cv2
import numpy as np
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

CLEAN_DIR = "dataset/clean"
VIT_DIR = "outputs/vit_results"

psnr_values = []
ssim_values = []

image_names = sorted(os.listdir(CLEAN_DIR))

for filename in image_names:

    clean_path = os.path.join(CLEAN_DIR, filename)
    vit_path = os.path.join(VIT_DIR, filename)

    clean = cv2.imread(clean_path, cv2.IMREAD_COLOR)
    denoised = cv2.imread(vit_path, cv2.IMREAD_COLOR)

    if clean is None or denoised is None:
        print("Skipping:", filename)
        continue

    if clean.shape != denoised.shape:
        print("Dimension mismatch:", filename)
        continue

    # Convert BGR to RGB
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    denoised = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)

    psnr = peak_signal_noise_ratio(
        clean,
        denoised,
        data_range=255
    )

    ssim = structural_similarity(
        clean,
        denoised,
        channel_axis=-1,
        data_range=255
    )

    psnr_values.append(psnr)
    ssim_values.append(ssim)

print("\n========== ViT Evaluation ==========")

print("Images evaluated:", len(psnr_values))

if psnr_values:
    print(f"Average PSNR: {np.mean(psnr_values):.2f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
else:
    print("No images were evaluated.")
