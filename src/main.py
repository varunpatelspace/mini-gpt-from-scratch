
from src.tokenizer.tokenizer import CharTokenizer

text = """
Artificial Intelligence is transforming the world.
Machine Learning helps computers learn from data.
Deep Learning uses neural networks.
"""

tokenizer = CharTokenizer(text)

# Encode
encoded = tokenizer.encode(text)

# Decode
decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.chars)

print("\nVocabulary size:")
print(tokenizer.vocab_size)

print("\nFirst 30 token IDs:")
print(encoded[:30])

print("\nDecoded text:")
print(decoded)

# Verify
assert decoded == text

print("\nTokenizer verification successful!")
