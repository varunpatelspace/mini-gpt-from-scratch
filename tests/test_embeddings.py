
import pytest
import torch

from src.model.embeddings import (
    TokenEmbedding,
    PositionalEmbedding,
    TokenPositionEmbedding
)


def test_token_embedding_shape():
    model = TokenEmbedding(100, 64)
    ids = torch.tensor([[1, 2, 3]])

    output = model(ids)

    assert output.shape == (1, 3, 64)


def test_positional_embedding_shape():
    model = PositionalEmbedding(128, 64)
    positions = torch.arange(5)

    output = model(positions)

    assert output.shape == (5, 64)


def test_combined_embedding_shape():
    model = TokenPositionEmbedding(100, 64, 128)
    ids = torch.randint(0, 100, (2, 5))

    output = model(ids)

    assert output.shape == (2, 5, 64)


def test_different_batch_size():
    model = TokenPositionEmbedding(100, 32, 128)
    ids = torch.randint(0, 100, (4, 10))

    output = model(ids)

    assert output.shape == (4, 10, 32)


def test_sequence_length_limit():
    model = TokenPositionEmbedding(100, 32, 4)
    ids = torch.randint(0, 100, (1, 5))

    with pytest.raises(ValueError):
        model(ids)
