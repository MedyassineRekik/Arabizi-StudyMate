
"""
Arabizi StudyMate - NLU Pipeline
Version 0: Integration of preprocessing,
TF-IDF, intent classification, emotion
classification and response generation.
"""

from pathlib import Path

import joblib

from src.preprocessing.preprocess import preprocess_text
from src.generation.response_generator import generate_response


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTORIZER_PATH = (
    PROJECT_ROOT / "data" / "vectorized" / "tfidf_vectorizer.joblib"
)

INTENT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "intent_classifier.joblib"
)

EMOTION_MODEL_PATH = (
    PROJECT_ROOT / "models" / "emotion_classifier.joblib"
)


class StudyMatePipeline:

    def __init__(self):
        """Load the trained components once."""

        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.intent_model = joblib.load(INTENT_MODEL_PATH)
        self.emotion_model = joblib.load(EMOTION_MODEL_PATH)

    def process_message(self, message: str) -> dict:
        """Process one user message and generate a response."""

        if not isinstance(message, str) or not message.strip():
            raise ValueError("The message cannot be empty.")

        # 1. Preprocessing
        processed = preprocess_text(message)

        # 2. Convert tokens into the format expected by TF-IDF
        tokenized_text = " ".join(processed["tokens"])

        if not tokenized_text:
            raise ValueError(
                "The message contains no valid tokens after preprocessing."
            )

        # 3. Transform using the already trained vectorizer
        message_vector = self.vectorizer.transform([tokenized_text])

        # 4. Predict intent and emotion
        intent = self.intent_model.predict(message_vector)[0]
        emotion = self.emotion_model.predict(message_vector)[0]

        # 5. Generate the response
        result = generate_response(intent, emotion)

        # 6. Return all pipeline results
        return {
            "original_text": processed["original_text"],
            "normalized_text": processed["normalized_text"],
            "tokens": processed["tokens"],
            "intent": intent,
            "emotion": emotion,
            "strategy": result["strategy"],
            "response": result["response"]
        }
