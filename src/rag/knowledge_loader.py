
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"


def load_knowledge_base():
    documents = []

    files = sorted(KNOWLEDGE_BASE_DIR.rglob("*.jsonl"))

    if not files:
        raise FileNotFoundError(
            f"No JSONL files found in {KNOWLEDGE_BASE_DIR}"
        )

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    document = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in {file_path}, line {line_number}"
                    ) from error

              

                document["_source_file"] = file_path.name
                documents.append(document)

    return documents
