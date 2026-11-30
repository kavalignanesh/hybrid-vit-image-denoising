
import os
import cv2
import torch
import numpy as np

from vit_model.model_v2 import ViTDenoiserV2


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "vit_model",
    "weights",
    "best_vit_v2.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_model = None


def load_vit_v2_model():

    global _model

    if _model is not None:
        return _model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"V2 checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    _model = ViTDenoiserV2(
        image_size=checkpoint["image_size"],
        patch_size=checkpoint["patch_size"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"]
    ).to(DEVICE)

    _model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    _model.eval()

    return _model


def vit_v2_denoise(img, save_path=None):

    if img is None:
        raise ValueError("Input image is None")

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    height, width = img.shape[:2]

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0

    pad_h = (64 - height % 64) % 64
    pad_w = (64 - width % 64) % 64

    padded = cv2.copyMakeBorder(
        rgb,
        0, pad_h,
        0, pad_w,
        cv2.BORDER_REFLECT_101
    )

    model = load_vit_v2_model()

    output = np.zeros_like(padded, dtype=np.float32)

    with torch.no_grad():

        for top in range(0, padded.shape[0], 64):

            for left in range(0, padded.shape[1], 64):

                patch = padded[
                    top:top + 64,
                    left:left + 64
                ]

                tensor = torch.from_numpy(
                    patch.copy()
                ).permute(2, 0, 1).unsqueeze(0)

                tensor = tensor.to(DEVICE)

                denoised = model(tensor)

                denoised = denoised.squeeze(0)
                denoised = denoised.permute(1, 2, 0)

                output[
                    top:top + 64,
                    left:left + 64
                ] = denoised.cpu().numpy()

    output = output[:height, :width]

    output = np.clip(
        output * 255.0,
        0,
        255
    ).astype(np.uint8)

    output = cv2.cvtColor(
        output,
        cv2.COLOR_RGB2BGR
    )

    if save_path:
        os.makedirs(
            os.path.dirname(save_path) or ".",
            exist_ok=True
        )
        cv2.imwrite(save_path, output)

    return output
