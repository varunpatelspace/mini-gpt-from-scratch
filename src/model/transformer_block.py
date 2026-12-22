
import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim=None,
        dropout=0.1
    ):
        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            causal=True
        )

        self.ln2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

    def forward(self, x):

        # First residual connection:
        # Attention + original input
        attention_input = self.ln1(x)

        attention_output, attention_weights = self.attention(
            attention_input
        )

        x = x + attention_output

        # Second residual connection:
        # FeedForward + previous representation
        ff_input = self.ln2(x)

        ff_output = self.feed_forward(ff_input)

        x = x + ff_output

        return x, attention_weights


if __name__ == "__main__":

    torch.manual_seed(42)

    model = TransformerBlock(
        embedding_dim=64,
        num_heads=4,
        hidden_dim=256,
        dropout=0.1
    )

    x = torch.randn(2, 5, 64)

    output, attention_weights = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Attention shape:", attention_weights.shape)

    print("\nTransformer Block working!")

