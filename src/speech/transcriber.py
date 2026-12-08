"""Speech-to-text with faster-whisper (Arabic-script output).

Usage (from project root):
    python -m src.speech.transcriber data/audio_samples/s06.aac
"""
import io
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[2]
_MODEL: WhisperModel | None = None


class TranscriptionError(Exception):
    """Raised when audio cannot be transcribed."""


def _get_model() -> WhisperModel:
    """Load the Whisper model once and reuse it."""
    global _MODEL
    if _MODEL is None:
        load_dotenv(ROOT / ".env")
        size = os.getenv("WHISPER_MODEL_SIZE", "small").strip()
        _MODEL = WhisperModel(size, device="cpu", compute_type="int8")
    return _MODEL


def transcribe_audio(audio: str | Path | bytes, language: str = "ar") -> str:
    """Transcribe an audio file path or raw audio bytes into text.

    Raises TranscriptionError if the audio is missing, empty or unreadable.
    Returns an empty string if no speech is detected.
    """
    if isinstance(audio, (bytes, bytearray)):
        if len(audio) == 0:
            raise TranscriptionError("Audio vide.")
        source = io.BytesIO(audio)
    else:
        path = Path(audio)
        if not path.is_file():
            raise TranscriptionError(f"Fichier audio introuvable: {path}")
        if path.stat().st_size == 0:
            raise TranscriptionError(f"Fichier audio vide: {path}")
        source = str(path)

    try:
        segments, _ = _get_model().transcribe(
            source, language=language, beam_size=5, vad_filter=True
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as error:
        raise TranscriptionError(f"Echec de la transcription: {error}") from error


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print("Usage: python -m src.speech.transcriber <fichier_audio>")
        sys.exit(1)
    target = Path(sys.argv[1])
    try:
        print("Depuis le chemin :", transcribe_audio(target))
        print("Depuis les octets:", transcribe_audio(target.read_bytes()))
    except (TranscriptionError, OSError) as error:
        print("Erreur:", error)