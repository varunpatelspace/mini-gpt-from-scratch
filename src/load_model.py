
import torch

from src.model.gpt import MiniGPT


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(
    "checkpoints/best_model.pt",
    map_location=DEVICE,
    weights_only=True
)

model = MiniGPT(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Checkpoint loaded successfully!")
print("Training step:", checkpoint["step"])
print("Best validation loss:", checkpoint["best_val_loss"])

print("Model parameters:",
      sum(p.numel() for p in model.parameters()))
