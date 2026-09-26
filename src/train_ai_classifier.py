"""Train and evaluate the local AI-usage classifier."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "ai_usage_training.csv"
MODEL_PATH = ROOT / "models" / "ai_usage_classifier.joblib"


def build_classifier_pipeline() -> Pipeline:
    """Build a compact text pipeline that can be saved as one artifact.

    Character TF-IDF turns distinctive code tokens, punctuation, and short call
    patterns into numeric features even when snippets are only one line long.
    Logistic regression is appropriate here because it is fast, interpretable,
    and provides probabilities needed for a conservative governance threshold.
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_model(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> Pipeline:
    dataframe = pd.read_csv(data_path)
    if set(dataframe.columns) != {"text", "label"}:
        raise ValueError("Training data must contain exactly the columns: text,label")
    if dataframe["label"].nunique() != 2:
        raise ValueError("Training data must contain both labels 0 and 1")

    # Stratification keeps positive and negative examples represented in both splits.
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        dataframe["text"],
        dataframe["label"],
        test_size=0.2,
        random_state=42,
        stratify=dataframe["label"],
    )
    pipeline = build_classifier_pipeline()
    pipeline.fit(train_texts, train_labels)
    predictions = pipeline.predict(test_texts)

    print(f"Accuracy: {accuracy_score(test_labels, predictions):.3f}")
    print(f"Precision: {precision_score(test_labels, predictions, zero_division=0):.3f}")
    print(f"Recall: {recall_score(test_labels, predictions, zero_division=0):.3f}")
    print(f"F1 score: {f1_score(test_labels, predictions, zero_division=0):.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(test_labels, predictions))
    # Precision matters because false positives can trigger unnecessary governance review;
    # recall matters because missed AI implementations can bypass that review.
    print("Classification report:")
    print(classification_report(test_labels, predictions, zero_division=0))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved model to {model_path}")
    return pipeline


if __name__ == "__main__":
    train_model()