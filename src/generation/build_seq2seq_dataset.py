"""
Build a local Seq2Seq dataset (v1) without any external API.

Pipeline:
    data/raw/master_dataset.jsonl (299 messages)
        -> ChromaDB search (same embeddings as the app), filtered by intent
        -> target = emotion opener + first sentences of the KB document
        -> quality checks (arabic script, length, duplicates)
        -> data/seq2seq/dataset_v1.jsonl
        -> reports/seq2seq_dataset_v1_report.json

Run from project root:
    python -m src.generation.build_seq2seq_dataset --top-k 2
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.vector_store import VectorStore  # noqa: E402


RAW_PATH = ROOT / "data" / "raw" / "master_dataset.jsonl"
OUT_PATH = ROOT / "data" / "seq2seq" / "dataset_v1.jsonl"
REPORT_PATH = ROOT / "reports" / "seq2seq_dataset_v1_report.json"

ACADEMIC_INTENTS = {"study_tips", "study_planning", "motivation", "exam_stress"}

# Short Tunisian Arabizi openers, chosen by emotion.
OPENERS = {
    "stressed": [
        "Fhemtek, normal t7ess bel stress.",
        "Ma t5afech, el stress 7aja normale w tnajem tetsarref m3ah.",
        "Hani m3ak, 5oudh nafes chwaya.",
    ],
    "sad": [
        "Fhemtek, normal t7ess hakka.",
        "Ma tsakkarch 3la rou7ek, kol wa7ed y3adi b fatra s3iba.",
        "Hani m3ak, el 7ala hedhi ma tdoumch.",
    ],
    "happy": [
        "Behi barcha, kammel 3la hal rythme!",
        "Yeser behi, nchallah dima hakka.",
    ],
       "neutral": [
        "",
        "Chouf,",
    ],
}

TYPOGRAPHY = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2011": "-", "\u2013": "-", "\u2014": "-", "\u00a0": " ",
}

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
MIN_WORDS = 8
MAX_WORDS = 70
REQUIRED_FIELDS = {"id", "group_id", "text", "intent", "emotion"}


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}") from error
    return records


def clean_text(text):
    for bad, good in TYPOGRAPHY.items():
        text = text.replace(bad, good)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def first_sentences(text, max_sentences=2):
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    return " ".join(parts[:max_sentences])

def shorten_sentence(text, max_words=32):
    words = clean_text(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(" ,.;:") + "."


def extract_method_name(title):
    title = clean_text(title)
    if not title:
        return "tari9a hedhi"
    return title

def pick_opener(emotion, key):
    options = OPENERS.get(emotion, [""])
    index = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % len(options)
    return options[index]


def strip_leading_method(core, method):
    """Remove the method name when the document starts with it ('X ya3ni ...')."""
    pattern = re.compile(
        r"^" + re.escape(method) + r"\s*(ya3ni|hiya|houwa|:|-)?\s*",
        re.IGNORECASE,
    )
    stripped = pattern.sub("", core, count=1).strip()
    if len(stripped.split()) < 4:
        return core
    return stripped[0].upper() + stripped[1:]


def build_target(emotion, title, content, key):
    method = extract_method_name(title)
    core = shorten_sentence(first_sentences(content, max_sentences=1), max_words=34)
    core = strip_leading_method(core, method)
    opener = pick_opener(emotion, key)

    templates = [
        f"{opener} Tnajem testa3mel {method}: {core}",
        f"{opener} Jarreb {method}: {core}",
        f"{opener} El fekra hiya {method}. {core}",
    ]

    index = int(hashlib.md5((key + '|template').encode('utf-8')).hexdigest(), 16) % len(templates)
    return clean_text(templates[index])

def format_input(intent, emotion, message, context):
    """Single place that defines the Seq2Seq input format."""
    return (
        f"intent: {intent} | emotion: {emotion} | "
        f"message: {message} | context: {context}"
    )


def check_target(target):
    if not target:
        return "empty"
    if ARABIC_RE.search(target):
        return "arabic_script"
    n_words = len(target.split())
    if n_words < MIN_WORDS:
        return "too_short"
    if n_words > MAX_WORDS:
        return "too_long"
    return None


def retrieve_contexts(store, message, intent, top_k, n_candidates):
    selected = []
    for item in store.search(message, n_results=n_candidates):
        metadata = item["metadata"]
        if metadata.get("category") != intent:
            continue
        if not metadata.get("content", "").strip():
            continue
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=30)
    args = parser.parse_args()

    records = load_jsonl(RAW_PATH)
    print(f"Messages charges : {len(records)}")

    store = VectorStore()
    if store.collection.count() == 0:
        print("Vector store vide. Lance d'abord : python build_knowledge_base.py")
        sys.exit(1)
    print(f"Documents dans ChromaDB : {store.collection.count()}")

    examples = []
    rejected = Counter()
    no_context = []
    seen = set()

    for record in records:
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            rejected["missing_fields"] += 1
            continue

        intent = record["intent"]
        emotion = record["emotion"]
        message = clean_text(record["text"])

        if intent not in ACADEMIC_INTENTS:
            rejected["unknown_intent"] += 1
            continue

        contexts = retrieve_contexts(store, message, intent, args.top_k, args.candidates)
        if not contexts:
            no_context.append(record["id"])
            rejected["no_context"] += 1
            continue

        for rank, item in enumerate(contexts, start=1):
            metadata = item["metadata"]
            context = clean_text(metadata["content"])
            target = build_target(
                    emotion,
                    metadata.get("title", ""),
                    metadata["content"],
                     f"{record['id']}|{item['id']}",
                )
            reason = check_target(target)
            if reason:
                rejected[reason] += 1
                continue

            key = (message.lower(), target)
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)

            examples.append({
                "id": f"{record['id']}_C{rank}",
                "message_id": record["id"],
                "group_id": record["group_id"],
                "message": message,
                "intent": intent,
                "emotion": emotion,
                "context_doc_id": item["id"],
                "context_title": metadata.get("title", ""),
                "context": context,
                "retrieval_rank": rank,
                "retrieval_distance": round(float(item["distance"]), 4),
                "input_text": format_input(intent, emotion, message, context),
                "target": target,
                "source": "synthetic_template",
                "validated": False,
            })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    target_words = [len(e["target"].split()) for e in examples]
    distances = [e["retrieval_distance"] for e in examples]
    report = {
        "messages": len(records),
        "examples": len(examples),
        "top_k": args.top_k,
        "rejected": dict(rejected),
        "messages_without_context": no_context,
        "by_intent": dict(Counter(e["intent"] for e in examples)),
        "by_emotion": dict(Counter(e["emotion"] for e in examples)),
        "unique_targets": len({e["target"] for e in examples}),
        "unique_docs_used": len({e["context_doc_id"] for e in examples}),
        "unique_groups": len({e["group_id"] for e in examples}),
        "avg_target_words": round(sum(target_words) / max(len(target_words), 1), 1),
        "avg_retrieval_distance": round(sum(distances) / max(len(distances), 1), 4),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDataset : {OUT_PATH.relative_to(ROOT)}")
    print(f"Rapport : {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()