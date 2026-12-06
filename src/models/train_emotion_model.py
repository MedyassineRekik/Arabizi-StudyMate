
import json
from pathlib import Path

import joblib
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "vectorized"
MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42


def load_emotion_labels(split_name):
    """Load emotion labels for a given split."""

    file_path = DATA_DIR / split_name / "labels.json"

    with open(file_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    return labels["emotion"]


def main():

    # 1. Load training data
    X_train = load_npz(DATA_DIR / "train" / "X.npz")
    y_train = load_emotion_labels("train")

    # 2. Load validation data
    X_validation = load_npz(DATA_DIR / "validation" / "X.npz")
    y_validation = load_emotion_labels("validation")

    print("Training data:", X_train.shape)
    print("Validation data:", X_validation.shape)

    # 3. Create the Logistic Regression model
    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    # 4. Train the model
    print("\nTraining Emotion Classifier...")
    model.fit(X_train, y_train)

    # 5. Evaluate on validation data
    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)

    print("\n========== EMOTION CLASSIFICATION ==========")
    print(f"Validation Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0
        )
    )

    # 6. Save the trained model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "emotion_classifier.joblib"

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully: {model_path}")


if __name__ == "__main__":
    main()
