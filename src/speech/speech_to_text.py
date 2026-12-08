"""Single entry point of the speech module: audio -> Arabizi text.

Usage (from project root):
    python -m src.speech.speech_to_text data/audio_samples/s06.aac
"""
import sys
from pathlib import Path

from src.speech.transcriber import TranscriptionError, transcribe_audio
from src.speech.transliterator import transliterate_with_fallback


def speech_to_arabizi(audio: str | Path | bytes) -> dict:
    """Convert an audio file path or raw audio bytes into Tunisian Arabizi text.

    Returns a dict with: ok, error, arabic_text, arabizi_text, method
    ('llm' or 'rules'). It never raises: problems are reported in 'error'.
    """
    output = {"ok": False, "error": None, "arabic_text": "", "arabizi_text": "", "method": None}

    try:
        output["arabic_text"] = transcribe_audio(audio)
    except TranscriptionError as error:
        output["error"] = str(error)
        return output

    if not output["arabic_text"]:
        output["error"] = "Aucune parole detectee. Reessaie en parlant plus pres du micro."
        return output

    arabizi, method = transliterate_with_fallback(output["arabic_text"])
    if not arabizi.strip():
        output["error"] = "La transcription n'a donne aucun texte exploitable."
        return output

    output["arabizi_text"] = arabizi
    output["method"] = method
    output["ok"] = True
    return output


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print("Usage: python -m src.speech.speech_to_text <fichier_audio>")
        sys.exit(1)
    outcome = speech_to_arabizi(Path(sys.argv[1]))
    for key, value in outcome.items():
        print(f"{key:12}: {value}")