
import json

from src.rag.vector_store import VectorStore


class Retriever:

    def __init__(self):
        self.vector_store = VectorStore()

    def retrieve(
        self,
        query,
        intent=None,
        emotion=None,
        top_k=4
    ):
        candidates = self.vector_store.search(
            query,
            n_results=15
        )

        relevant = []

        for item in candidates:
            metadata = item["metadata"]

            compatible_intents = json.loads(
                metadata.get("compatible_intents", "[]")
            )

            compatible_emotions = json.loads(
                metadata.get("compatible_emotions", "[]")
            )

            category = metadata.get("category", "")

            # Academic documents use their category as their intent.
            if not compatible_intents and category in {
                "study_tips",
                "study_planning",
                "motivation",
                "exam_stress"
            }:
                compatible_intents = [category]

            if intent and compatible_intents:
                if intent not in compatible_intents:
                    continue

            if emotion and compatible_emotions:
                if emotion not in compatible_emotions:
                    continue

            relevant.append(item)

            if len(relevant) >= top_k:
                break

        return relevant
