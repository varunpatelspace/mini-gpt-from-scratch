
class TokenPositionEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        max_seq_len
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

    def forward(self, token_ids):

        batch_size, seq_len = token_ids.shape

        # Token embeddings
        token_vectors = self.token_embedding(token_ids)

        # Position IDs: 0, 1, 2, ...
        positions = torch.arange(
            seq_len,
            device=token_ids.device
        )

        # Position embeddings
        position_vectors = self.position_embedding(
            positions
        )

        # Add both embeddings
        output = token_vectors + position_vectors

        return output
