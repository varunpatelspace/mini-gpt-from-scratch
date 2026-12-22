
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

    def forward(self, token_ids):
        return self.embedding(token_ids)


class PositionalEmbedding(nn.Module):

    def __init__(self, max_seq_len, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

    def forward(self, positions):
        return self.embedding(positions)


class TokenPositionEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        max_seq_len
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = PositionalEmbedding(
            max_seq_len,
            embedding_dim
        )

    def forward(self, token_ids):

        batch_size, seq_len = token_ids.shape

        if seq_len > self.position_embedding.embedding.num_embeddings:
            raise ValueError("Sequence length exceeds maximum")

        positions = torch.arange(
            seq_len,
            device=token_ids.device
        )

        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)

        return token_vectors + position_vectors


if __name__ == "__main__":

    vocab_size = 100
    embedding_dim = 64
    max_seq_len = 128

    model = TokenPositionEmbedding(
        vocab_size,
        embedding_dim,
        max_seq_len
    )

    # Batch of 2 sequences, each with 5 tokens
    token_ids = torch.randint(
        0,
        vocab_size,
        (2, 5)
    )

    output = model(token_ids)

    print("Input shape:", token_ids.shape)
    print("Output shape:", output.shape)
    print("Embeddings generated successfully!")
