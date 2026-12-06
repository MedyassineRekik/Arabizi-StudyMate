
import json
from pathlib import Path

from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INTENT_FILE = PROJECT_ROOT / "data" / "processed" / "intent_dataset_processed.jsonl"
EMOTION_FILE = PROJECT_ROOT / "data" / "processed" / "emotion_dataset_processed.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


def load_jsonl(file_path):
    """Load records from a JSONL file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_jsonl(records, file_path):
    """Save records into a JSONL file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_splits(intent_records, emotion_records):
    """Create identical train, validation and test splits for both tasks."""

    intent_by_id = {record["id"]: record for record in intent_records}
    emotion_by_id = {record["id"]: record for record in emotion_records}

    if len(intent_by_id) != len(intent_records):
        raise ValueError("Duplicate IDs found in intent dataset.")

    if len(emotion_by_id) != len(emotion_records):
        raise ValueError("Duplicate IDs found in emotion dataset.")

    if set(intent_by_id) != set(emotion_by_id):
        raise ValueError("Intent and emotion datasets do not contain the same IDs.")

    ids = list(intent_by_id.keys())
    labels = [intent_by_id[record_id]["intent"] for record_id in ids]

    # First split: 70% training, 30% temporary
    train_ids, temporary_ids = train_test_split(
        ids,
        test_size=1 - TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    temporary_labels = [
        intent_by_id[record_id]["intent"]
        for record_id in temporary_ids
    ]

    # Second split: 15% validation, 15% test
    validation_ids, test_ids = train_test_split(
        temporary_ids,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=temporary_labels
    )

    splits = {
        "train": train_ids,
        "validation": validation_ids,
        "test": test_ids
    }

    return {
        split_name: {
            "intent": [intent_by_id[i] for i in split_ids],
            "emotion": [emotion_by_id[i] for i in split_ids]
        }
        for split_name, split_ids in splits.items()
    }


def main():
    intent_records = load_jsonl(INTENT_FILE)
    emotion_records = load_jsonl(EMOTION_FILE)

    print(f"Intent records: {len(intent_records)}")
    print(f"Emotion records: {len(emotion_records)}")

    splits = create_splits(intent_records, emotion_records)

    for split_name, datasets in splits.items():
        save_jsonl(
            datasets["intent"],
            OUTPUT_DIR / split_name / "intent.jsonl"
        )
        save_jsonl(
            datasets["emotion"],
            OUTPUT_DIR / split_name / "emotion.jsonl"
        )

        print(
            f"{split_name}: "
            f"{len(datasets['intent'])} intent records, "
            f"{len(datasets['emotion'])} emotion records"
        )

    print("\nDataset splitting completed successfully!")


if __name__ == "__main__":
    main()
