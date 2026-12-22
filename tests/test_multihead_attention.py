
import pytest
import torch

from src.model.attention import MultiHeadAttention


def test_output_shape():
    model = MultiHeadAttention(64, 4)

    x = torch.randn(2, 5, 64)

    output, weights = model(x)

    assert output.shape == (2, 5, 64)
    assert weights.shape == (2, 4, 5, 5)


def test_head_dimension():
    model = MultiHeadAttention(64, 4)

    assert model.head_dim == 16


def test_attention_weights_sum_to_one():
    model = MultiHeadAttention(
        64, 4, dropout=0.0
    )

    x = torch.randn(2, 5, 64)

    _, weights = model(x)

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6
    )


def test_causal_mask():
    model = MultiHeadAttention(
        64, 4, causal=True
    )

    x = torch.randn(2, 5, 64)

    _, weights = model(x)

    future_weights = torch.triu(
        weights,
        diagonal=1
    )

    assert torch.allclose(
        future_weights,
        torch.zeros_like(future_weights)
    )


def test_invalid_head_configuration():
    with pytest.raises(ValueError):
        MultiHeadAttention(64, 3)


def test_backward_pass():
    model = MultiHeadAttention(64, 4)

    x = torch.randn(
        2, 5, 64,
        requires_grad=True
    )

    output, _ = model(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None
    assert model.qkv_projection.weight.grad is not None


def test_future_token_does_not_change_past():
    torch.manual_seed(42)

    model = MultiHeadAttention(
        64, 4, causal=True
    )

    model.eval()

    x1 = torch.randn(1, 5, 64)
    x2 = x1.clone()

    x2[:, 4, :] = torch.randn(1, 64)

    out1, _ = model(x1)
    out2, _ = model(x2)

    assert torch.allclose(
        out1[:, :4],
        out2[:, :4],
        atol=1e-6
    )
