
import json
import chromadb
from pathlib import Path

from src.rag.embeddings import EmbeddingModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
COLLECTION_NAME = "arabizi_studymate"


class VectorStore:

    def __init__(self):
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(VECTOR_STORE_DIR)
        )

        self.embedding_model = EmbeddingModel()

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def build(self, documents):
        if not documents:
            raise ValueError("No documents to index.")

        # Rebuild the collection to avoid duplicate or outdated entries.
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        texts = [doc["text"] for doc in documents]
        embeddings = self.embedding_model.encode_documents(texts)

        ids = [doc["id"] for doc in documents]

        metadatas = []

        for doc in documents:
            metadatas.append({
                "category": str(doc["category"]),
                "compatible_intents": json.dumps(
                    doc["compatible_intents"]
                ),
                "compatible_emotions": json.dumps(
                    doc["compatible_emotions"]
                ),
                "content": doc["content"],
                "title": doc["title"],
                "source": str(doc["source"]),
                "source_file": str(doc["source_file"])
            })

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return self.collection.count()

    def search(self, query, n_results=10):
        total = self.collection.count()

        if total == 0:
            return []

        query_embedding = self.embedding_model.encode_query(query)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(n_results, total),
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []

        for i in range(len(results["ids"][0])):
            retrieved.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved
