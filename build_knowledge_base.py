
from src.application.conversational_pipeline import ConversationalPipeline


def main():
    print("=" * 55)
    print("       ARABIZI STUDYMATE - KNOWLEDGE BASE")
    print("=" * 55)

    print("\n[1/1] Loading documents and building ChromaDB...")

    total = ConversationalPipeline.initialize_knowledge_base()

    print("\nSUCCESS!")
    print(f"Documents indexed: {total}")
    print("Vector database: data/vector_store/")


if __name__ == "__main__":
    main()
