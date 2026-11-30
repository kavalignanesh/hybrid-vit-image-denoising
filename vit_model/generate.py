
import os
import cv2
from vit_model.inference import vit_denoise

NOISY_DIR = "dataset/noisy"
OUT_DIR = "outputs/vit_results"

os.makedirs(OUT_DIR, exist_ok=True)

image_names = sorted(os.listdir(NOISY_DIR))

for img_name in image_names:

    noisy_path = os.path.join(NOISY_DIR, img_name)

    img = cv2.imread(noisy_path, cv2.IMREAD_COLOR)

    if img is None:
        print("Skipping:", img_name)
        continue

    output_path = os.path.join(OUT_DIR, img_name)

    denoised = vit_denoise(img, output_path)

    print("Processed:", img_name)

print("\nViT dataset processing completed!")
print("Total files found:", len(image_names))
print("Output folder:", OUT_DIR)
