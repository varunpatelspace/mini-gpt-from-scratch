
import pytest
import torch

from src.model.gpt import MiniGPT


@pytest.fixture
def model():
    return MiniGPT(
        vocab_size=65,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        max_seq_len=32,
        dropout=0.0
    )


def test_model_output_shape(model):

    input_ids = torch.randint(0, 65, (2, 10))

    logits, loss = model(input_ids)

    assert logits.shape == (2, 10, 65)
    assert loss is None


def test_model_with_targets(model):

    input_ids = torch.randint(0, 65, (2, 10))
    targets = torch.randint(0, 65, (2, 10))

    logits, loss = model(input_ids, targets)

    assert logits.shape == (2, 10, 65)
    assert loss is not None
    assert torch.isfinite(loss)


def test_backward_pass(model):

    input_ids = torch.randint(0, 65, (2, 10))
    targets = torch.randint(0, 65, (2, 10))

    _, loss = model(input_ids, targets)

    loss.backward()

    assert model.lm_head.weight.grad is not None


def test_max_sequence_length(model):

    input_ids = torch.randint(0, 65, (2, 33))

    with pytest.raises(ValueError):
        model(input_ids)


def test_invalid_head_configuration():

    with pytest.raises(ValueError):
        MiniGPT(
            vocab_size=65,
            embedding_dim=65,
            num_heads=4
        )


def test_different_batch_sizes(model):

    for batch_size in [1, 2, 4]:

        input_ids = torch.randint(
            0, 65,
            (batch_size, 12)
        )

        logits, _ = model(input_ids)

        assert logits.shape == (
            batch_size, 12, 65
        )


def test_all_parameters_trainable(model):

    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    assert len(trainable_parameters) > 0
