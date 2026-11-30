
import os
import random
import cv2
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from vit_model.model import ViTDenoiser


# ---------------- CONFIGURATION ----------------

CLEAN_DIR = "dataset/clean"
NOISY_DIR = "dataset/noisy"

MODEL_DIR = "vit_model/weights"
MODEL_PATH = os.path.join(MODEL_DIR, "best_vit.pth")

IMAGE_SIZE = 64
PATCH_SIZE = 8

BATCH_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 0.0001

CROPS_PER_IMAGE = 4
TRAIN_RATIO = 0.80
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- REPRODUCIBILITY ----------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

torch.set_num_threads(4)


# ---------------- DATASET ----------------

class DenoisingDataset(Dataset):

    def __init__(self, image_names, training=True):
        self.image_names = image_names
        self.training = training

    def __len__(self):
        if self.training:
            return len(self.image_names) * CROPS_PER_IMAGE

        return len(self.image_names)

    def __getitem__(self, index):

        if self.training:
            image_index = index // CROPS_PER_IMAGE
        else:
            image_index = index

        filename = self.image_names[image_index]

        clean_path = os.path.join(CLEAN_DIR, filename)
        noisy_path = os.path.join(NOISY_DIR, filename)

        clean = cv2.imread(clean_path, cv2.IMREAD_COLOR)
        noisy = cv2.imread(noisy_path, cv2.IMREAD_COLOR)

        if clean is None or noisy is None:
            raise ValueError(f"Cannot load image pair: {filename}")

        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        noisy = cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB)

        height, width, _ = clean.shape

        if self.training:

            top = random.randint(0, height - IMAGE_SIZE)
            left = random.randint(0, width - IMAGE_SIZE)

        else:

            top = (height - IMAGE_SIZE) // 2
            left = (width - IMAGE_SIZE) // 2

        clean = clean[
            top:top + IMAGE_SIZE,
            left:left + IMAGE_SIZE
        ]

        noisy = noisy[
            top:top + IMAGE_SIZE,
            left:left + IMAGE_SIZE
        ]

        # Synchronized augmentation
        if self.training:

            if random.random() < 0.5:
                clean = np.flip(clean, axis=1)
                noisy = np.flip(noisy, axis=1)

            if random.random() < 0.5:
                clean = np.flip(clean, axis=0)
                noisy = np.flip(noisy, axis=0)

            rotations = random.randint(0, 3)

            clean = np.rot90(clean, rotations)
            noisy = np.rot90(noisy, rotations)

        clean = np.ascontiguousarray(clean)
        noisy = np.ascontiguousarray(noisy)

        clean = torch.from_numpy(
            clean.astype(np.float32) / 255.0
        ).permute(2, 0, 1)

        noisy = torch.from_numpy(
            noisy.astype(np.float32) / 255.0
        ).permute(2, 0, 1)

        return noisy, clean


# ---------------- DATA SPLIT ----------------

def prepare_datasets():

    clean_files = set(os.listdir(CLEAN_DIR))
    noisy_files = set(os.listdir(NOISY_DIR))

    image_names = sorted(clean_files.intersection(noisy_files))

    if len(image_names) != 68:
        print("Warning: Expected 68 pairs, found:", len(image_names))

    if len(image_names) < 2:
        raise ValueError("Insufficient matching image pairs.")

    random.shuffle(image_names)

    split_index = int(len(image_names) * TRAIN_RATIO)

    train_names = image_names[:split_index]
    val_names = image_names[split_index:]

    print("Total image pairs:", len(image_names))
    print("Training images:", len(train_names))
    print("Validation images:", len(val_names))
    print("Crops per training image:", CROPS_PER_IMAGE)

    train_dataset = DenoisingDataset(
        train_names,
        training=True
    )

    val_dataset = DenoisingDataset(
        val_names,
        training=False
    )

    return train_dataset, val_dataset


# ---------------- TRAINING ----------------

def train_model():

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_dataset, val_dataset = prepare_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = ViTDenoiser(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=96,
        num_heads=4,
        num_layers=4
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    print("\nTraining started on:", DEVICE)
    print("Total training crops per epoch:", len(train_dataset))

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for noisy, clean in train_loader:

            noisy = noisy.to(DEVICE)
            clean = clean.to(DEVICE)

            optimizer.zero_grad()

            output = model(noisy)

            loss = criterion(output, clean)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for noisy, clean in val_loader:

                noisy = noisy.to(DEVICE)
                clean = clean.to(DEVICE)

                output = model(noisy)

                loss = criterion(output, clean)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "patch_size": PATCH_SIZE,
                    "embed_dim": 96,
                    "num_heads": 4,
                    "num_layers": 4,
                    "best_val_loss": best_val_loss
                },
                MODEL_PATH
            )

            print("Best model saved!")

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)
    print("Model saved at:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
