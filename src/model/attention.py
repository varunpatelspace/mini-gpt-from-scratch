import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):

    def __init__(self, embedding_dim, dropout=0.0, causal=True):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.causal = causal

        self.query = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )
        self.key = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )
        self.value = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, seq_len, channels = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.embedding_dim)

        if self.causal:
            mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    device=x.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            scores = scores.masked_fill(
                mask,
                float("-inf")
            )

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        output = attention_weights @ V
        output = self.output_projection(output)

        return output, attention_weights


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        dropout=0.0,
        causal=True
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.causal = causal

        self.qkv_projection = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, seq_len, channels = x.shape

        qkv = self.qkv_projection(x)

        qkv = qkv.reshape(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            self.head_dim
        )

        q, k, v = qkv.permute(
            2, 0, 3, 1, 4
        ).unbind(0)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        if self.causal:
            mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    device=x.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            scores = scores.masked_fill(
                mask,
                float("-inf")
            )

        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        output = weights @ v

        output = output.transpose(1, 2).contiguous()

        output = output.reshape(
            batch_size,
            seq_len,
            self.embedding_dim
        )

        output = self.output_projection(output)
        output = self.output_dropout(output)

        return output, weights


if __name__ == "__main__":

    x = torch.randn(2, 5, 64)

    single_head = SelfAttention(embedding_dim=64)
    single_output, single_weights = single_head(x)

    multi_head = MultiHeadAttention(
        embedding_dim=64,
        num_heads=4
    )
    multi_output, multi_weights = multi_head(x)

    print("Single-head output:", single_output.shape)
    print("Single-head weights:", single_weights.shape)

    print("Multi-head output:", multi_output.shape)
    print("Multi-head weights:", multi_weights.shape)
