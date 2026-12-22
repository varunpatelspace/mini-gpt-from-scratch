
import torch
from pathlib import Path

from src.model.gpt import MiniGPT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = "checkpoints/best_model.pt"
OUTPUT_DIR = Path("experiments/generations")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

stoi = checkpoint["tokenizer_stoi"]
itos = {int(k): v for k, v in checkpoint["tokenizer_itos"].items()}

class SavedTokenizer:
    def __init__(self, stoi, itos):
        self.stoi = stoi
        self.itos = itos

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


tokenizer = SavedTokenizer(stoi, itos)

model = MiniGPT(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

prompt = "The"

experiments = [
    ("A", 0.5, 10),
    ("B", 0.7, 20),
    ("C", 0.9, 30),
    ("D", 1.0, 40),
]

input_ids = torch.tensor(
    [tokenizer.encode(prompt)],
    dtype=torch.long,
    device=DEVICE
)

for name, temperature, top_k in experiments:
    torch.manual_seed(42)

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=300,
            temperature=temperature,
            top_k=top_k
        )

    generated_text = tokenizer.decode(
        generated_ids[0].tolist()
    )

    output_file = OUTPUT_DIR / f"experiment_{name}.txt"
    output_file.write_text(generated_text, encoding="utf-8")

    print(f"\n{'=' * 20} Experiment {name} {'=' * 20}")
    print(f"Temperature: {temperature}, Top-K: {top_k}")
    print(generated_text)
    print(f"Saved: {output_file}")
