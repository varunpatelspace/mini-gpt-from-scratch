

import pytest

from src.tokenizer.tokenizer import CharTokenizer
from src.tokenizer.tokenizer import CharTokenizer


def test_encode_decode():
    text = "hello machine learning"

    tokenizer = CharTokenizer(text)

    encoded = tokenizer.encode("hello")
    decoded = tokenizer.decode(encoded)

    assert decoded == "hello"


def test_vocab_size():
    text = "hello"

    tokenizer = CharTokenizer(text)

    assert tokenizer.vocab_size == len(set(text))


def test_encode_length():
    text = "machine"

    tokenizer = CharTokenizer(text)

    encoded = tokenizer.encode(text)

    assert len(encoded) == len(text)


def test_unknown_character():
    tokenizer = CharTokenizer("hello")

    with pytest.raises(ValueError):
        tokenizer.encode("hello!")


def test_empty_training_text():
    with pytest.raises(ValueError):
        CharTokenizer("")


def test_decode_unknown_id():
    tokenizer = CharTokenizer("hello")

    with pytest.raises(ValueError):
        tokenizer.decode([999])
