
import cv2
from vit_model.inference import vit_denoise

input_path = "dataset/noisy/0000.png"
output_path = "outputs/vit_test_0000.png"

img = cv2.imread(input_path)

if img is None:
    raise FileNotFoundError(input_path)

denoised = vit_denoise(img, output_path)

print("Input shape:", img.shape)
print("Output shape:", denoised.shape)
print("Output saved:", output_path)
print("ViT inference successful!")
