
import json
from pathlib import Path

from src.preprocessing.preprocess import preprocess_text


def process_jsonl(input_path: str, output_path: str):
    input_file = Path(input_path)
    output_file = Path(output_path)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    with input_file.open("r", encoding="utf-8") as infile, \
         output_file.open("w", encoding="utf-8") as outfile:

        for line in infile:
            if not line.strip():
                continue

            record = json.loads(line)

            result = preprocess_text(record["text"])

            record["normalized_text"] = result["normalized_text"]
            record["tokens"] = result["tokens"]

            outfile.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            processed_count += 1

    print(f"Processed {processed_count} records.")
    print(f"Output saved to: {output_file}")
