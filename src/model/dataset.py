
import torch


def split_data(encoded_data, train_ratio=0.9):

    split_index = int(len(encoded_data) * train_ratio)

    train_data = encoded_data[:split_index]
    val_data = encoded_data[split_index:]

    return train_data, val_data


def get_batch(data, batch_size, block_size, device):

    if len(data) <= block_size:
        raise ValueError(
            "Dataset must contain more tokens than block_size"
        )

    # Random starting positions
    starts = torch.randint(
        0,
        len(data) - block_size,
        (batch_size,)
    )

    # Input sequences
    x = torch.stack([
        data[i:i + block_size]
        for i in starts.tolist()
    ])

    # Targets are shifted one token forward
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in starts.tolist()
    ])

    return x.to(device), y.to(device)


if __name__ == "__main__":

    tokens = torch.arange(100)

    x, y = get_batch(
        tokens,
        batch_size=2,
        block_size=5,
        device="cpu"
    )

    print("Input:")
    print(x)

    print("\nTarget:")
    print(y)
