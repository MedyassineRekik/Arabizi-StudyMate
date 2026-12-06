
from src.application.nlu_pipeline import StudyMatePipeline


def main():
    # Initialize the pipeline once
    pipeline = StudyMatePipeline()

    # Test messages
    test_messages = [
        "3andi barcha revision w ma na3refch kifech nbda",
        "n7eb net3alem kifech na9ra b tari9a behya",
        "ena far7an khater kamalt revision",
        "7ass rou7i stressé 9bal l'examen"
    ]

    for index, message in enumerate(test_messages, start=1):

        print("\n" + "=" * 60)
        print(f"TEST {index}")
        print("User:", message)

        try:
            result = pipeline.process_message(message)

            print("Normalized:", result["normalized_text"])
            print("Tokens:", result["tokens"])
            print("Predicted intent:", result["intent"])
            print("Predicted emotion:", result["emotion"])
            print("Strategy:", result["strategy"])
            print("StudyMate:", result["response"])

        except Exception as error:
            print("ERROR:", error)

    print("\n" + "=" * 60)
    print("Pipeline testing completed.")


if __name__ == "__main__":
    main()
