
import pytest
import torch

from src.model.gpt import MiniGPT


@pytest.fixture
def model():
    return MiniGPT(
        vocab_size=30,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        max_seq_len=16,
        dropout=0.0
    )


def test_generation_output_shape(model):

    prompt = torch.randint(0, 30, (1, 5))

    generated = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert generated.shape == (1, 15)


def test_generation_preserves_prompt(model):

    prompt = torch.randint(0, 30, (1, 5))

    generated = model.generate(
        prompt.clone(),
        max_new_tokens=5
    )

    assert torch.equal(
        generated[:, :5],
        prompt
    )


def test_generation_multiple_batches(model):

    prompt = torch.randint(0, 30, (3, 5))

    generated = model.generate(
        prompt,
        max_new_tokens=4
    )

    assert generated.shape == (3, 9)


def test_generation_token_range(model):

    prompt = torch.randint(0, 30, (1, 5))

    generated = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert torch.all(generated >= 0)
    assert torch.all(generated < 30)


def test_temperature_must_be_positive(model):

    prompt = torch.randint(0, 30, (1, 5))

    with pytest.raises(ValueError):
        model.generate(
            prompt,
            max_new_tokens=5,
            temperature=0
        )


def test_top_k_must_be_positive(model):

    prompt = torch.randint(0, 30, (1, 5))

    with pytest.raises(ValueError):
        model.generate(
            prompt,
            max_new_tokens=5,
            top_k=0
        )


def test_generation_exceeds_context_window(model):

    prompt = torch.randint(0, 30, (1, 5))

    generated = model.generate(
        prompt,
        max_new_tokens=30
    )

    assert generated.shape == (1, 35)


def test_generation_restores_training_mode(model):

    model.train()

    prompt = torch.randint(0, 30, (1, 5))

    model.generate(
        prompt,
        max_new_tokens=2
    )

    assert model.training
