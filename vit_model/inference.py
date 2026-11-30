
import os
import cv2
import torch
import numpy as np

from vit_model.model import ViTDenoiser


MODEL_PATH = "vit_model/weights/best_vit.pth"
DEVICE = torch.device("cpu")

torch.set_num_threads(4)

_model = None


def load_vit_model():
    global _model

    if _model is not None:
        return _model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained ViT model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    _model = ViTDenoiser(
        image_size=checkpoint["image_size"],
        patch_size=checkpoint["patch_size"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"]
    ).to(DEVICE)

    _model.load_state_dict(checkpoint["model_state_dict"])
    _model.eval()

    return _model


def vit_denoise(img, save_path=None):
    """
    Denoise a BGR image using the trained Vision Transformer.

    Returns a BGR uint8 image.
    """

    if img is None:
        raise ValueError("Input image is None")

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    original_height, original_width = img.shape[:2]

    # Convert BGR to RGB and normalize.
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0

    # Pad dimensions to multiples of 64.
    pad_height = (64 - original_height % 64) % 64
    pad_width = (64 - original_width % 64) % 64

    padded = cv2.copyMakeBorder(
        rgb,
        0,
        pad_height,
        0,
        pad_width,
        cv2.BORDER_REFLECT_101
    )

    model = load_vit_model()

    output = np.zeros_like(padded, dtype=np.float32)

    # Process non-overlapping 64x64 patches.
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

    # Remove padding and restore original dimensions.
    output = output[:original_height, :original_width]

    output = np.clip(output * 255.0, 0, 255).astype(np.uint8)

    # Convert RGB back to BGR.
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        cv2.imwrite(save_path, output)

    return output
