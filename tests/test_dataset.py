
import torch

from src.model.dataset import split_data, get_batch


def test_train_validation_split():

    data = torch.arange(100)

    train, val = split_data(data, 0.9)

    assert len(train) == 90
    assert len(val) == 10


def test_batch_shapes():

    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8,
        device="cpu"
    )

    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


def test_target_is_shifted():

    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8,
        device="cpu"
    )

    assert torch.equal(x[:, 1:], y[:, :-1])


def test_batch_values_are_valid():

    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8,
        device="cpu"
    )

    assert torch.all(y - x == 1)


def test_invalid_short_dataset():

    data = torch.arange(5)

    try:
        get_batch(data, 2, 5, "cpu")
        assert False, "Expected ValueError"
    except ValueError:
        pass
