
import re
import unicodedata


def normalize_text(text: str) -> str:
    """
    Normalize a Tunisian Arabizi message.

    - Convert text to lowercase.
    - Normalize Unicode characters.
    - Remove unnecessary punctuation.
    - Preserve Arabizi digits.
    - Normalize whitespace.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Lowercase
    text = text.lower()

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Keep letters, digits, and spaces
    # This preserves Arabizi digits such as 3, 7, and 9.
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove underscores
    text = text.replace("_", " ")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
