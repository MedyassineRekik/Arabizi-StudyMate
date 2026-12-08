"""Compare 3 Whisper settings on the recorded audio samples.

Usage (from project root):
    python -m src.speech.whisper_experiment
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from faster_whisper import WhisperModel

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = ROOT / "data" / "audio_samples"
REFERENCES = AUDIO_DIR / "references.csv"
REPORT = ROOT / "reports" / "whisper_experiment.json"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}

ARABIZI_PROMPT = "chnowa na3mel bech na9ra behi? 3andi barcha revision w n7eb na3mel planning."

SETTINGS = {
    "A_ar_no_prompt": {"language": "ar"},
    "B_ar_arabizi_prompt": {"language": "ar", "initial_prompt": ARABIZI_PROMPT},
    "C_auto_language": {"language": None},
}


def load_references() -> dict[str, str]:
    if not REFERENCES.exists():
        return {}
    with open(REFERENCES, encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row["reference"] for row in csv.DictReader(f)}


def find_audio_files() -> list[Path]:
    return sorted(p for p in AUDIO_DIR.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)


def transcribe(model: WhisperModel, path: Path, options: dict) -> tuple[str, str]:
    segments, info = model.transcribe(str(path), beam_size=5, vad_filter=True, **options)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, info.language


def main() -> None:
    load_dotenv(ROOT / ".env")
    model_size = os.getenv("WHISPER_MODEL_SIZE", "small")

    audio_files = find_audio_files()
    if not audio_files:
        print(f"Aucun fichier audio trouve dans {AUDIO_DIR}")
        return

    references = load_references()
    print(f"Chargement du modele Whisper '{model_size}' (CPU, int8)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    results = []
    for path in audio_files:
        entry = {"file": path.name, "reference": references.get(path.stem, ""), "outputs": {}}
        print("=" * 60)
        print(f"{path.name}  | reference: {entry['reference']}")
        for name, options in SETTINGS.items():
            start = time.time()
            text, detected = transcribe(model, path, options)
            elapsed = round(time.time() - start, 1)
            entry["outputs"][name] = {"text": text, "detected_language": detected, "seconds": elapsed}
            print(f"  [{name}] ({detected}, {elapsed}s) {text}")
        results.append(entry)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    print(f"Resultats sauvegardes dans {REPORT}")


if __name__ == "__main__":
    main()
