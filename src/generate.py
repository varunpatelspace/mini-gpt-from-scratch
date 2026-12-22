
import torch

from src.model.gpt import MiniGPT


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "checkpoints/best_model.pt"


# -------------------------
# Load checkpoint
# -------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)


# -------------------------
# Restore tokenizer
# -------------------------

stoi = checkpoint["tokenizer_stoi"]
itos = checkpoint["tokenizer_itos"]

# Reconstruct tokenizer without needing original training text
class SavedTokenizer:

    def __init__(self, stoi, itos):
        self.stoi = stoi
        self.itos = {
            int(k): v for k, v in itos.items()
        }

    def encode(self, text):
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(
                f"Character not in vocabulary: {exc.args[0]!r}"
            ) from exc

    def decode(self, token_ids):
        return "".join(
            self.itos[int(token_id)]
            for token_id in token_ids
        )


tokenizer = SavedTokenizer(stoi, itos)


# -------------------------
# Load model
# -------------------------

model = MiniGPT(**checkpoint["model_config"])

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()


# -------------------------
# Generation
# -------------------------

prompt = "The"

input_ids = torch.tensor(
    [tokenizer.encode(prompt)],
    dtype=torch.long,
    device=DEVICE
)

generated_ids = model.generate(
    input_ids=input_ids,
    max_new_tokens=200,
    temperature=0.8,
    top_k=10
)

generated_text = tokenizer.decode(
    generated_ids[0].tolist()
)

print("\nPrompt:")
print(prompt)

print("\nGenerated text:")
print(generated_text)
