

class CharTokenizer:

    def __init__(self, text):
        if not text:
            raise ValueError("Training text cannot be empty")

        # Build vocabulary
        self.chars = sorted(set(text))

        # Character to Integer
        self.stoi = {
            ch: i for i, ch in enumerate(self.chars)
        }

        # Integer to Character
        self.itos = {
            i: ch for i, ch in enumerate(self.chars)
        }

        self.vocab_size = len(self.chars)

    def encode(self, text):
        """Convert text into token IDs."""

        unknown = set(text) - set(self.stoi)

        if unknown:
            raise ValueError(
                f"Unknown characters: {unknown}"
            )

        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids):
        """Convert token IDs back into text."""

        try:
            return "".join(
                self.itos[token_id]
                for token_id in token_ids
            )
        except KeyError as error:
            raise ValueError(
                f"Unknown token ID: {error.args[0]}"
            ) from error

    def get_vocab(self):
        """Return character vocabulary."""
        return self.stoi.copy()


if __name__ == "__main__":

    text = "hello machine learning"

    tokenizer = CharTokenizer(text)

    encoded = tokenizer.encode("hello")
    decoded = tokenizer.decode(encoded)

    print("Vocabulary:", tokenizer.chars)
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Original text:", "hello")
    print("Encoded:", encoded)
    print("Decoded:", decoded)
