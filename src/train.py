
import os
import torch
import torch.nn as nn

from src.tokenizer.tokenizer import CharTokenizer
from src.model.gpt import MiniGPT
from src.model.dataset import split_data, get_batch


# -------------------------
# Configuration
# -------------------------

torch.manual_seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_PATH = "data/input.txt"
CHECKPOINT_DIR = "checkpoints"

BATCH_SIZE = 16
BLOCK_SIZE = 64

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.1

LEARNING_RATE = 3e-4
MAX_STEPS = 10000000
EVAL_INTERVAL = 500
EVAL_BATCHES = 20

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# -------------------------
# Load text
# -------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

if len(text) == 0:
    raise ValueError("Training text file is empty.")


# -------------------------
# Tokenizer
# -------------------------

tokenizer = CharTokenizer(text)

encoded = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

print("Vocabulary size:", tokenizer.vocab_size)
print("Total tokens:", len(encoded))


# -------------------------
# Train / validation split
# -------------------------

train_data, val_data = split_data(
    encoded,
    train_ratio=0.9
)

if len(train_data) <= BLOCK_SIZE:
    raise ValueError(
        "Training data is too small for the chosen BLOCK_SIZE."
    )

if len(val_data) <= BLOCK_SIZE:
    raise ValueError(
        "Validation data is too small for the chosen BLOCK_SIZE."
    )

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# -------------------------
# Initialize model
# -------------------------

model_config = {
    "vocab_size": tokenizer.vocab_size,
    "embedding_dim": EMBEDDING_DIM,
    "num_heads": NUM_HEADS,
    "num_layers": NUM_LAYERS,
    "max_seq_len": BLOCK_SIZE,
    "dropout": DROPOUT
}

model = MiniGPT(**model_config).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------------
# Evaluation function
# -------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split_name, split_data_tensor in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = torch.zeros(EVAL_BATCHES)

        for k in range(EVAL_BATCHES):

            x, y = get_batch(
                split_data_tensor,
                BATCH_SIZE,
                BLOCK_SIZE,
                DEVICE
            )

            _, loss = model(x, y)

            losses[k] = loss.item()

        results[split_name] = losses.mean().item()

    model.train()

    return results


# -------------------------
# Training loop
# -------------------------

best_val_loss = float("inf")

for step in range(MAX_STEPS):

    if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:

        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train Loss: {losses['train']:.4f} | "
            f"Validation Loss: {losses['val']:.4f}"
        )

        # Save best validation checkpoint
        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_config": model_config,
                "tokenizer_stoi": tokenizer.stoi,
                "tokenizer_itos": tokenizer.itos,
                "step": step,
                "best_val_loss": best_val_loss
            }

            torch.save(
                checkpoint,
                os.path.join(
                    CHECKPOINT_DIR,
                    "best_model.pt_v2"
                )
            )

            print("Best checkpoint saved!")

    # Get training batch
    x, y = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE,
        DEVICE
    )

    # Forward pass
    logits, loss = model(x, y)

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Gradient clipping
    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update parameters
    optimizer.step()


print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
