from pathlib import Path
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "student_performance_model.joblib"

FEATURES = ["study_hours", "attendance", "previous_marks", "assignment_completion"]
TARGET = "performance"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required].copy()
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET] = data[TARGET].astype("string").str.strip().str.title()
    data = data.dropna(subset=[TARGET])
    data = data[data[TARGET].isin(["Good", "Average", "Poor"])]

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=5, random_state=42
        ))
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nConfusion matrix (labels: Average, Good, Poor):")
    print(confusion_matrix(y_test, predictions, labels=["Average", "Good", "Poor"]))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    main()
