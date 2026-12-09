from src.speech.speech_to_text import speech_to_arabizi
from src.application.conversational_pipeline import ConversationalPipeline

AUDIO = "data/audio_samples/s01.aac"

with open(AUDIO, "rb") as f:
    audio_bytes = f.read()

outcome = speech_to_arabizi(audio_bytes)
print("OK :", outcome["ok"])
print("Arabe :", outcome["arabic_text"])
print("Arabizi :", outcome["arabizi_text"])
print("Méthode :", outcome["method"])

if outcome["ok"]:
    pipeline = ConversationalPipeline()
    result = pipeline.answer_question(outcome["arabizi_text"])
    print("Intent :", result["intent"])
    print("Emotion :", result["emotion"])
    print("Réponse :", result["response"][:300])
else:
    print("Erreur :", outcome["error"])