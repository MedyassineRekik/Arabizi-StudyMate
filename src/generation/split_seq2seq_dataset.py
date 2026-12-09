"""
Split data/seq2seq/dataset_v1.jsonl into train / validation / test by group_id.

Rules:
    - all examples of a group (and so of a message) stay in the same split;
    - stratified by intent;
    - deterministic (SEED).

Run from project root:
    python -m src.generation.split_seq2seq_dataset
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "data" / "seq2seq" / "dataset_v1.jsonl"
OUT_DIR = ROOT / "data" / "seq2seq"
REPORT_PATH = ROOT / "reports" / "seq2seq_split_report.json"

RATIOS = {"train": 0.80, "validation": 0.10, "test": 0.10}
SEED = 42


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_jsonl(records, path):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def assign_groups(groups):
    """Return {group_id: split_name}, stratified by the group's intent."""
    by_intent = defaultdict(list)
    for group_id, items in groups.items():
        by_intent[items[0]["intent"]].append(group_id)

    rng = random.Random(SEED)
    assignment = {}
    for intent in sorted(by_intent):
        group_ids = sorted(by_intent[intent])
        rng.shuffle(group_ids)
        n = len(group_ids)
        n_test = max(1, round(n * RATIOS["test"]))
        n_val = max(1, round(n * RATIOS["validation"]))
        for group_id in group_ids[:n_test]:
            assignment[group_id] = "test"
        for group_id in group_ids[n_test:n_test + n_val]:
            assignment[group_id] = "validation"
        for group_id in group_ids[n_test + n_val:]:
            assignment[group_id] = "train"
    return assignment


def main():
    examples = load_jsonl(IN_PATH)
    print(f"Exemples charges : {len(examples)}")

    groups = defaultdict(list)
    for example in examples:
        groups[example["group_id"]].append(example)

    assignment = assign_groups(groups)

    splits = {name: [] for name in RATIOS}
    for example in examples:
        splits[assignment[example["group_id"]]].append(example)

    for name, records in splits.items():
        save_jsonl(records, OUT_DIR / f"{name}.jsonl")

    # Leakage checks
    train_messages = {e["message"].lower() for e in splits["train"]}
    train_groups = {e["group_id"] for e in splits["train"]}
    train_targets = {e["target"] for e in splits["train"]}

    leaked_messages = [
        e["id"] for name in ("validation", "test")
        for e in splits[name] if e["message"].lower() in train_messages
    ]
    leaked_groups = [
        g for name in ("validation", "test")
        for g in {e["group_id"] for e in splits[name]} if g in train_groups
    ]

    report = {
        "seed": SEED,
        "ratios": RATIOS,
        "total_examples": len(examples),
        "total_groups": len(groups),
        "splits": {
            name: {
                "examples": len(records),
                "groups": len({e["group_id"] for e in records}),
                "by_intent": dict(Counter(e["intent"] for e in records)),
                "by_emotion": dict(Counter(e["emotion"] for e in records)),
                "targets_also_in_train": (
                    None if name == "train"
                    else sum(1 for e in records if e["target"] in train_targets)
                ),
            }
            for name, records in splits.items()
        },
        "leaked_messages": leaked_messages,
        "leaked_groups": leaked_groups,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if leaked_messages or leaked_groups:
        print("\nATTENTION : fuite detectee entre les splits.")
    else:
        print("\nAucune fuite message/groupe entre les splits.")


if __name__ == "__main__":
    main()