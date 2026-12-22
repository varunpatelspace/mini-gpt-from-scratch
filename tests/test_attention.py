
import torch

from src.model.attention import SelfAttention


def test_output_shape():

    model = SelfAttention(64)

    x = torch.randn(2, 5, 64)

    output, weights = model(x)

    assert output.shape == (2, 5, 64)
    assert weights.shape == (2, 5, 5)


def test_attention_weights_sum_to_one():

    model = SelfAttention(64)

    x = torch.randn(2, 5, 64)

    _, weights = model(x)

    sums = weights.sum(dim=-1)

    expected = torch.ones_like(sums)

    assert torch.allclose(sums, expected, atol=1e-6)


def test_causal_mask():

    model = SelfAttention(
        embedding_dim=64,
        causal=True
    )

    x = torch.randn(1, 5, 64)

    _, weights = model(x)

    # All future-token attention weights must be zero
    upper_triangle = torch.triu(
        weights,
        diagonal=1
    )

    assert torch.allclose(
        upper_triangle,
        torch.zeros_like(upper_triangle)
    )


def test_non_causal_attention():

    model = SelfAttention(
        embedding_dim=64,
        causal=False
    )

    x = torch.randn(1, 5, 64)

    output, weights = model(x)

    assert output.shape == (1, 5, 64)
    assert weights.shape == (1, 5, 5)


def test_backward_pass():

    model = SelfAttention(64)

    x = torch.randn(
        2, 5, 64,
        requires_grad=True
    )

    output, _ = model(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None
    assert model.query.weight.grad is not None


def test_future_tokens_do_not_affect_past():

    torch.manual_seed(42)

    model = SelfAttention(
        embedding_dim=64,
        causal=True
    )

    model.eval()

    x1 = torch.randn(1, 5, 64)
    x2 = x1.clone()

    # Change only the last token
    x2[:, 4, :] = torch.randn(1, 64)

    out1, _ = model(x1)
    out2, _ = model(x2)

    # Earlier positions should remain unchanged
    assert torch.allclose(
        out1[:, :4, :],
        out2[:, :4, :],
        atol=1e-6
    )

