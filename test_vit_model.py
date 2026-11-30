
import torch
from vit_model.model import ViTDenoiser

model = ViTDenoiser()

dummy_input = torch.randn(2, 3, 64, 64)

with torch.no_grad():
    output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", sum(p.numel() for p in model.parameters()))
print("Device:", next(model.parameters()).device)
