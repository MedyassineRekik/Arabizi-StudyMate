
from pathlib import Path
import joblib

from src.preprocessing.preprocess import preprocess_text

from src.rag.retriever import Retriever
from src.rag.knowledge_loader import load_knowledge_base
from src.rag.document_processor import process_documents
from src.rag.vector_store import VectorStore

from src.generation.response_generator import ResponseGenerator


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


class ConversationalPipeline:

    def __init__(self):

        # 1. Load trained NLP components
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.intent_model = joblib.load(INTENT_MODEL_PATH)
        self.emotion_model = joblib.load(EMOTION_MODEL_PATH)

        # 2. Initialize RAG and generation components
        self.retriever = Retriever()
        self.generator = ResponseGenerator()

    @staticmethod
    def initialize_knowledge_base():

        documents = load_knowledge_base()
        processed_documents = process_documents(documents)

        if not processed_documents:
            raise ValueError("No documents available for indexing.")

        vector_store = VectorStore()
        total = vector_store.build(processed_documents)

        return total

    def answer_question(self, message):

        if not isinstance(message, str) or not message.strip():
            raise ValueError("The message cannot be empty.")

        # 1. Preprocessing
        processed = preprocess_text(message)

        tokenized_text = " ".join(processed["tokens"])

        if not tokenized_text:
            raise ValueError(
                "The message contains no valid tokens after preprocessing."
            )

        # 2. TF-IDF transformation
        message_vector = self.vectorizer.transform([tokenized_text])

        # 3. Intent and emotion classification
        intent = self.intent_model.predict(message_vector)[0]
        emotion = self.emotion_model.predict(message_vector)[0]

        # 4. RAG retrieval
        retrieved_documents = self.retriever.retrieve(
            query=message,
            intent=intent,
            emotion=emotion,
            top_k=4
        )

        # 5. Groq response generation
        response = self.generator.generate(
            question=message,
            intent=intent,
            emotion=emotion,
            documents=retrieved_documents
        )

        # 6. Return complete results
        return {
            "original_text": processed["original_text"],
            "normalized_text": processed["normalized_text"],
            "tokens": processed["tokens"],
            "intent": intent,
            "emotion": emotion,
            "retrieved_documents": retrieved_documents,
            "response": response
        }
