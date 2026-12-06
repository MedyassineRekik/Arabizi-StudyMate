
import re
from typing import List


def tokenize_text(text: str) -> List[str]:
    """
    Split a normalized Tunisian Arabizi message into tokens.
    Preserves digits inside Arabizi words.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())

    return tokens
