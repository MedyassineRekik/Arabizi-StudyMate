"""Voice pipeline: audio -> Whisper -> Arabizi -> NLU -> response.

Usage (from project root):
    python -m src.speech.voice_pipeline data/audio_samples/s06.aac
"""
import sys
from pathlib import Path

from src.application.nlu_pipeline import StudyMatePipeline
from src.speech.transcriber import TranscriptionError, transcribe_audio
from src.speech.transliterator import transliterate_with_fallback



class VoicePipeline:
    """Chain speech recognition, transliteration and the existing text pipeline."""

    def __init__(self, nlu_pipeline: StudyMatePipeline | None = None) -> None:
        self.nlu = nlu_pipeline or StudyMatePipeline()

    def process_audio(self, audio: str | Path | bytes) -> dict:
        """Process an audio file path or raw audio bytes.

        Returns a dict with: ok, error, arabic_text, arabizi_text,
        transliteration_method and result (the NLU output, or None).
        """
        output = {
            "ok": False,
            "error": None,
            "arabic_text": "",
            "arabizi_text": "",
            "transliteration_method": None,
            "result": None,
        }

        try:
            output["arabic_text"] = transcribe_audio(audio)
        except TranscriptionError as error:
            output["error"] = str(error)
            return output

        if not output["arabic_text"]:
            output["error"] = "Aucune parole detectee. Reessaie en parlant plus pres du micro."
            return output

        arabizi, method = transliterate_with_fallback(output["arabic_text"])
        output["arabizi_text"] = arabizi
        output["transliteration_method"] = method

        if not arabizi.strip():
            output["error"] = "La transcription n'a donne aucun texte exploitable."
            return output

        try:
            output["result"] = self.nlu.process_message(arabizi)
        except Exception as error:
            output["error"] = f"Erreur du pipeline NLU: {error}"
            return output

        output["ok"] = True
        return output


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print("Usage: python -m src.speech.voice_pipeline <fichier_audio>")
        sys.exit(1)

    pipeline = VoicePipeline()
    outcome = pipeline.process_audio(Path(sys.argv[1]))

    print("Arabe (Whisper) :", outcome["arabic_text"])
    print("Arabizi         :", outcome["arabizi_text"], f"({outcome['transliteration_method']})")
    if not outcome["ok"]:
        print("Erreur          :", outcome["error"])
        sys.exit(1)

    result = outcome["result"]
    print("Intent          :", result["intent"])
    print("Emotion         :", result["emotion"])
    print("Strategie       :", result["strategy"])
    print("Reponse         :", result["response"])