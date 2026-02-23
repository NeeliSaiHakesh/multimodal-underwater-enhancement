import torch
from models.multimodal_model import MultimodalEnhancementModel
from utils import get_device

print("\n========================================")
print(" MULTIMODAL UNDERWATER ENHANCEMENT")
print(" SANITY CHECK")
print("========================================\n")

device = get_device()
print(f"Using device: {device}")

# Create dummy input
rgb = torch.randn(1, 3, 224, 224).to(device)
sonar = torch.randn(1, 1, 224, 224).to(device)

# Load model
model = MultimodalEnhancementModel()
model = model.to(device)
model.eval()

with torch.no_grad():
    output = model(rgb, sonar)

print("\nInput RGB shape:", rgb.shape)
print("Input Sonar shape:", sonar.shape)
print("Output shape:", output.shape)

print("\nSanity check completed successfully.")