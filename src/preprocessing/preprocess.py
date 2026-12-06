
from src.preprocessing.normalizer import normalize_text
from src.preprocessing.tokenizer import tokenize_text


def preprocess_text(text: str) -> dict:
    """
    Apply the complete preprocessing pipeline
    to a Tunisian Arabizi message.
    """

    normalized_text = normalize_text(text)
    tokens = tokenize_text(normalized_text)

    return {
        "original_text": text,
        "normalized_text": normalized_text,
        "tokens": tokens
    }
