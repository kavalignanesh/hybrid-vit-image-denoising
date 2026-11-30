
import os
import cv2
from filters.nlm import apply_nlm

INPUT_DIR = "dataset/noisy"
OUTPUT_DIR = "outputs/filter_results/nlm"


def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for filename in sorted(os.listdir(INPUT_DIR)):
        input_path = os.path.join(INPUT_DIR, filename)

        img = cv2.imread(input_path, cv2.IMREAD_COLOR)

        if img is None:
            continue

        denoised = apply_nlm(img)

        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, denoised)

    print("NLM filtering completed successfully!")


if __name__ == "__main__":
    process_dataset()
