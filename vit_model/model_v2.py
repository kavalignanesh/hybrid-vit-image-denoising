
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, embed_dim=96, patch_size=8):
        super().__init__()

        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2)
        return x.transpose(1, 2)


class ViTDenoiserV2(nn.Module):

    def __init__(
        self,
        image_size=64,
        patch_size=8,
        embed_dim=96,
        num_heads=4,
        num_layers=4
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size

        self.patch_embedding = PatchEmbedding(
            in_channels=3,
            embed_dim=embed_dim,
            patch_size=patch_size
        )

        num_patches = (image_size // patch_size) ** 2

        self.position_embedding = nn.Parameter(
            torch.zeros(1, num_patches, embed_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=False
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.decoder = nn.Linear(
            embed_dim,
            patch_size * patch_size * 3
        )

        self.refinement = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1)
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(self, x):

        residual = x

        tokens = self.patch_embedding(x)
        tokens = tokens + self.position_embedding

        tokens = self.transformer(tokens)

        patches = self.decoder(tokens)

        batch_size = x.shape[0]
        grid_size = self.image_size // self.patch_size

        patches = patches.reshape(
            batch_size,
            grid_size,
            grid_size,
            3,
            self.patch_size,
            self.patch_size
        )

        patches = patches.permute(0, 3, 1, 4, 2, 5)

        transformer_correction = patches.reshape(
            batch_size,
            3,
            self.image_size,
            self.image_size
        )

        refinement_input = torch.cat(
            [residual, transformer_correction],
            dim=1
        )

        cnn_correction = self.refinement(refinement_input)

        return residual + transformer_correction + cnn_correction
