
import torch

from src.model.transformer_block import TransformerBlock


def create_model():
    return TransformerBlock(
        embedding_dim=64,
        num_heads=4,
        hidden_dim=256,
        dropout=0.0
    )


def test_output_shape():
    model = create_model()

    x = torch.randn(2, 5, 64)

    output, weights = model(x)

    assert output.shape == (2, 5, 64)


def test_attention_shape():
    model = create_model()

    x = torch.randn(2, 5, 64)

    _, weights = model(x)

    assert weights.shape == (2, 4, 5, 5)


def test_backward_pass():
    model = create_model()

    x = torch.randn(
        2, 5, 64,
        requires_grad=True
    )

    output, _ = model(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None


def test_parameters_receive_gradients():
    model = create_model()

    x = torch.randn(2, 5, 64)

    output, _ = model(x)

    output.mean().backward()

    assert model.attention.qkv_projection.weight.grad is not None

    assert model.feed_forward.network[0].weight.grad is not None


def test_different_sequence_lengths():
    model = create_model()

    for seq_len in [3, 5, 10]:
        x = torch.randn(2, seq_len, 64)

        output, _ = model(x)

        assert output.shape == (2, seq_len, 64)


def test_eval_mode():
    model = create_model()
    model.eval()

    x = torch.randn(2, 5, 64)

    with torch.no_grad():
        output, _ = model(x)

    assert torch.isfinite(output).all()
