"""Evaluate the speech chain: character similarity + intent/emotion agreement.

Usage (from project root):
    python -m src.speech.evaluate_speech
"""
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

from src.application.nlu_pipeline import StudyMatePipeline

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "transliteration_experiment.json"


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def main() -> None:
    rows = json.loads(REPORT.read_text(encoding="utf-8"))
    pipeline = StudyMatePipeline()

    sim_sum, intent_ok, emotion_ok = 0.0, 0, 0
    for row in rows:
        from_text = pipeline.process_message(row["reference"])
        from_voice = pipeline.process_message(row["llm"])
        sim = similarity(row["reference"].lower(), row["llm"])
        same_intent = from_text["intent"] == from_voice["intent"]
        same_emotion = from_text["emotion"] == from_voice["emotion"]
        sim_sum += sim
        intent_ok += same_intent
        emotion_ok += same_emotion
        print("=" * 60)
        print(f"{row['file']} | similarite caracteres: {sim:.0%}")
        print(f"  texte : {from_text['intent']:<14} {from_text['emotion']:<9} <- {row['reference']}")
        print(f"  voix  : {from_voice['intent']:<14} {from_voice['emotion']:<9} <- {row['llm']}")
        print(f"  meme intent: {same_intent} | meme emotion: {same_emotion}")

    n = len(rows)
    print("=" * 60)
    print(f"Similarite moyenne: {sim_sum / n:.0%}")
    print(f"Intent identique (voix vs texte): {intent_ok}/{n}")
    print(f"Emotion identique (voix vs texte): {emotion_ok}/{n}")


if __name__ == "__main__":
    main()