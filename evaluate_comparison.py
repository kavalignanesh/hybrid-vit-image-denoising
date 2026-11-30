
import os
import random
import cv2
import torch
import pandas as pd

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

from filters.gaussian import apply_gaussian
from filters.median import apply_median
from filters.Bilateral import apply_bilateral
from filters.nlm import apply_nlm
from vit_model.inference import vit_denoise


CLEAN_DIR = "dataset/clean"
NOISY_DIR = "dataset/noisy"
OUTPUT_DIR = "outputs/comparison_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Recover the original 54/14 split
clean_files = set(
    f for f in os.listdir(CLEAN_DIR)
    if f.lower().endswith(".png")
)

noisy_files = set(
    f for f in os.listdir(NOISY_DIR)
    if f.lower().endswith(".png")
)

image_files = sorted(clean_files.intersection(noisy_files))

random.seed(42)
random.shuffle(image_files)

split_index = int(len(image_files) * 0.80)
validation_files = image_files[split_index:]


def calculate_metrics(reference, result):

    reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    psnr = peak_signal_noise_ratio(
        reference, result, data_range=255
    )

    ssim = structural_similarity(
        reference,
        result,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


def run_methods(noisy):

    return {
        "Noisy": noisy,

        "Gaussian": apply_gaussian(
            noisy.copy(), 5, 0
        ),

        "Median": apply_median(
            noisy.copy(), 5
        ),

        "Bilateral": apply_bilateral(
            noisy.copy(), 9, 75, 75
        ),

        "NLM": apply_nlm(
            noisy.copy(), 10, 10, 7, 21
        ),

        "ViT": vit_denoise(
            noisy.copy()
        )
    }


def main():

    results = []

    print("========== VALIDATION EVALUATION ==========")
    print("Validation images:", len(validation_files))
    print("Device:", torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ))

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    for index, filename in enumerate(validation_files, 1):

        print(f"\nProcessing [{index}/{len(validation_files)}]: {filename}")

        clean = cv2.imread(os.path.join(CLEAN_DIR, filename))
        noisy = cv2.imread(os.path.join(NOISY_DIR, filename))

        if clean is None or noisy is None:
            raise RuntimeError(f"Could not read {filename}")

        if clean.shape != noisy.shape:
            raise ValueError(f"Dimension mismatch: {filename}")

        outputs = run_methods(noisy)

        for method, output in outputs.items():

            if output is None or output.shape != clean.shape:
                raise ValueError(
                    f"Invalid {method} output for {filename}"
                )

            psnr, ssim = calculate_metrics(clean, output)

            results.append({
                "Image": filename,
                "Method": method,
                "PSNR": psnr,
                "SSIM": ssim
            })

            method_dir = os.path.join(
                OUTPUT_DIR, method.lower()
            )

            os.makedirs(method_dir, exist_ok=True)

            cv2.imwrite(
                os.path.join(method_dir, filename),
                output
            )

            print(
                f"{method:10s} PSNR: {psnr:.4f} "
                f"SSIM: {ssim:.4f}"
            )

    df = pd.DataFrame(results)

    df.to_csv(
        os.path.join(OUTPUT_DIR, "individual_results.csv"),
        index=False
    )

    summary = (
        df.groupby("Method")[["PSNR", "SSIM"]]
        .mean()
        .sort_values("PSNR", ascending=False)
    )

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "summary_results.csv")
    )

    print("\n========== FINAL COMPARISON ==========")
    print(summary.round(4).to_string())
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
