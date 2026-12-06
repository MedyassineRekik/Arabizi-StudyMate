
import json
from pathlib import Path

import joblib
from scipy.sparse import save_npz

from src.embeddings.tfidf_vectorizer import (
    create_tfidf_vectorizer,
    fit_vectorizer,
    transform_texts
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "data" / "vectorized"

SPLIT_NAMES = ["train", "validation", "test"]


def load_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def get_texts(records):
    """Convert token lists into text strings for TF-IDF."""
    return [" ".join(record["tokens"]) for record in records]


def save_labels(records, split_name):
    """Save intent and emotion labels in the same record order."""

    labels = {
        "intent": [record["intent"] for record in records],
        "emotion": None
    }

    emotion_records = load_jsonl(
        SPLITS_DIR / split_name / "emotion.jsonl"
    )

    if [r["id"] for r in records] != [r["id"] for r in emotion_records]:
        raise ValueError(f"ID mismatch in {split_name} split.")

    labels["emotion"] = [
        record["emotion"] for record in emotion_records
    ]

    output_path = OUTPUT_DIR / split_name / "labels.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(labels, file, ensure_ascii=False, indent=4)


def main():
    # Load all splits
    intent_data = {
        name: load_jsonl(
            SPLITS_DIR / name / "intent.jsonl"
        )
        for name in SPLIT_NAMES
    }

    # Extract tokenized texts
    texts = {
        name: get_texts(intent_data[name])
        for name in SPLIT_NAMES
    }

    # Fit only on training data
    vectorizer = create_tfidf_vectorizer()
    X_train = fit_vectorizer(vectorizer, texts["train"])

    # Transform validation and test with the same vocabulary
    X_validation = transform_texts(
        vectorizer, texts["validation"]
    )

    X_test = transform_texts(
        vectorizer, texts["test"]
    )

    matrices = {
        "train": X_train,
        "validation": X_validation,
        "test": X_test
    }

    # Save vectorizer
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        vectorizer,
        OUTPUT_DIR / "tfidf_vectorizer.joblib"
    )

    # Save matrices and labels
    for split_name, matrix in matrices.items():
        split_output = OUTPUT_DIR / split_name
        split_output.mkdir(parents=True, exist_ok=True)

        save_npz(
            split_output / "X.npz",
            matrix
        )

        save_labels(
            intent_data[split_name],
            split_name
        )

        print(
            f"{split_name}: "
            f"{matrix.shape[0]} messages, "
            f"{matrix.shape[1]} features"
        )

    print("\nTF-IDF vectorization completed successfully!")
    print("Vocabulary size:", len(vectorizer.get_feature_names_out()))


if __name__ == "__main__":
    main()
