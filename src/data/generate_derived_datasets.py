
import json
from pathlib import Path
from collections import Counter

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "master_dataset.jsonl"
DERIVED_DIR = PROJECT_ROOT / "data" / "derived"

# Intent-to-response strategy mapping
RESPONSE_STRATEGIES = {
    "study_tips": "give_study_method",
    "study_planning": "create_simple_plan",
    "motivation": "give_encouragement",
    "exam_stress": "give_stress_advice"
}


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return records


def save_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def generate_datasets():

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    # Load original dataset
    master_records = load_jsonl(RAW_PATH)

    if not master_records:
        raise ValueError("The master dataset is empty.")

    intent_records = []
    emotion_records = []
    response_records = []

    seen_ids = set()

    for index, record in enumerate(master_records, start=1):

        required_fields = {
            "id", "group_id", "text",
            "intent", "emotion"
        }

        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Record {index} is missing: {missing_fields}"
            )

        record_id = record["id"]

        if record_id in seen_ids:
            raise ValueError(
                f"Duplicate ID detected: {record_id}"
            )

        seen_ids.add(record_id)

        intent = record["intent"]
        emotion = record["emotion"]

        if intent not in RESPONSE_STRATEGIES:
            raise ValueError(
                f"Unknown intent in record {record_id}: {intent}"
            )

        # Dataset for intent classification
        intent_records.append({
            "id": record["id"],
            "group_id": record["group_id"],
            "text": record["text"],
            "intent": intent
        })

        # Dataset for emotion classification
        emotion_records.append({
            "id": record["id"],
            "group_id": record["group_id"],
            "text": record["text"],
            "emotion": emotion
        })

        # Dataset for response strategy
        response_records.append({
            "id": record["id"],
            "group_id": record["group_id"],
            "text": record["text"],
            "intent": intent,
            "emotion": emotion,
            "response_strategy": RESPONSE_STRATEGIES[intent]
        })

    # Save the three datasets
    save_jsonl(
        intent_records,
        DERIVED_DIR / "intent_dataset.jsonl"
    )

    save_jsonl(
        emotion_records,
        DERIVED_DIR / "emotion_dataset.jsonl"
    )

    save_jsonl(
        response_records,
        DERIVED_DIR / "response_dataset.jsonl"
    )

    # Display results
    print("\n===== DERIVED DATASETS GENERATED =====")

    print("Master records:", len(master_records))
    print("Intent records:", len(intent_records))
    print("Emotion records:", len(emotion_records))
    print("Response records:", len(response_records))

    print("\n===== INTENT DISTRIBUTION =====")
    for label, count in sorted(
        Counter(r["intent"] for r in intent_records).items()
    ):
        print(f"{label}: {count}")

    print("\n===== EMOTION DISTRIBUTION =====")
    for label, count in sorted(
        Counter(r["emotion"] for r in emotion_records).items()
    ):
        print(f"{label}: {count}")

    print("\nAll three datasets were generated successfully.")


if __name__ == "__main__":
    generate_datasets()
