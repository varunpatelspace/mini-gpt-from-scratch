import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.embeddings import TokenPositionEmbedding
from src.model.transformer_block import TransformerBlock


class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=4,
        max_seq_len=128,
        dropout=0.1,
        hidden_dim=None
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len

        self.embedding = TokenPositionEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            max_seq_len=max_seq_len
        )

        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

    def forward(self, input_ids, targets=None):

        batch_size, seq_len = input_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum {self.max_seq_len}"
            )

        x = self.embedding(input_ids)
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x, _ = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1.")

        was_training = self.training
        self.eval()

        try:
            for _ in range(max_new_tokens):

                context = input_ids[:, -self.max_seq_len:]

                logits, _ = self(context)

                logits = logits[:, -1, :]
                logits = logits / temperature

                if top_k is not None:
                    k = min(top_k, logits.size(-1))

                    values, _ = torch.topk(logits, k)
                    threshold = values[:, [-1]]

                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf")
                    )

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

                input_ids = torch.cat(
                    (input_ids, next_token),
                    dim=1
                )

            return input_ids

        finally:
            self.train(was_training)


if __name__ == "__main__":

    torch.manual_seed(42)

    model = MiniGPT(
        vocab_size=65,
        embedding_dim=128,
        num_heads=4,
        num_layers=4,
        max_seq_len=128,
        dropout=0.1
    )

    input_ids = torch.randint(0, 65, (2, 20))
    targets = torch.randint(0, 65, (2, 20))

    logits, loss = model(input_ids, targets)

    print("Input shape:", input_ids.shape)
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Mini-GPT working!")