
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(
        self,
        embedding_dim,
        hidden_dim=None,
        dropout=0.1
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = 4 * embedding_dim

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    model = FeedForward(
        embedding_dim=64,
        hidden_dim=256
    )

    x = torch.randn(2, 5, 64)

    output = model(x)

    print("Input:", x.shape)
    print("Output:", output.shape)
