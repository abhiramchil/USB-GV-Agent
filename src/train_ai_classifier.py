"""Train and evaluate the local AI-usage classifier."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ai_classifier import HIGH_CONFIDENCE_THRESHOLD, REJECT_THRESHOLD


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "ai_usage_training.csv"
MODEL_PATH = ROOT / "models" / "ai_usage_classifier.joblib"
METRICS_PATH = ROOT / "models" / "ai_usage_classifier_metrics.json"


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


def evaluate_at_threshold(labels, probabilities, threshold: float) -> dict:
    """Score held-out data when a candidate counts as positive iff P(real AI usage) >= threshold.

    Confusion matrix layout is [[TN, FP], [FN, TP]] (rows actual 0/1, columns predicted 0/1).
    """
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    labels = np.asarray(labels)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def train_model(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH, metrics_path: Path | None = None) -> Pipeline:
    dataframe = pd.read_csv(data_path)
    if set(dataframe.columns) != {"text", "label"}:
        raise ValueError("Training data must contain exactly the columns: text,label")
    if dataframe["label"].nunique() != 2:
        raise ValueError("Training data must contain both labels 0 and 1")
    # Drop exact duplicate rows so identical snippets cannot land in both train and test.
    dataframe = dataframe.drop_duplicates().reset_index(drop=True)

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
    probabilities = pipeline.predict_proba(test_texts)[:, list(pipeline.classes_).index(1)]

    # Precision matters because false positives trigger unnecessary governance review;
    # recall matters because missed AI implementations can bypass that review.
    # 0.50 = every retained finding (high + low confidence); 0.75 = high confidence only.
    results = {
        "train_rows": int(len(train_texts)),
        "test_rows": int(len(test_texts)),
        "thresholds": [
            evaluate_at_threshold(test_labels, probabilities, REJECT_THRESHOLD),
            evaluate_at_threshold(test_labels, probabilities, HIGH_CONFIDENCE_THRESHOLD),
        ],
        "manual_verification_band": {
            "range": [REJECT_THRESHOLD, HIGH_CONFIDENCE_THRESHOLD],
            "count": int(((probabilities >= REJECT_THRESHOLD) & (probabilities < HIGH_CONFIDENCE_THRESHOLD)).sum()),
            "actual_positives": int(
                ((probabilities >= REJECT_THRESHOLD) & (probabilities < HIGH_CONFIDENCE_THRESHOLD) & (np.asarray(test_labels) == 1)).sum()
            ),
        },
    }

    print(f"Held-out evaluation ({results['test_rows']} test rows, {results['train_rows']} train rows)")
    for entry in results["thresholds"]:
        print(f"\n--- Threshold {entry['threshold']:.2f} (positive if P(real AI usage) >= threshold) ---")
        print(f"Accuracy:  {entry['accuracy']:.3f}")
        print(f"Precision: {entry['precision']:.3f}")
        print(f"Recall:    {entry['recall']:.3f}")
        print(f"F1 score:  {entry['f1']:.3f}")
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(np.array(entry["confusion_matrix"]))
    band = results["manual_verification_band"]
    print(f"\nManual-verification band [0.50, 0.75): {band['count']} held-out rows, {band['actual_positives']} truly positive")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved model to {model_path}")
    if metrics_path is not None:
        metrics_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved metrics to {metrics_path}")
    return pipeline


if __name__ == "__main__":
    train_model(metrics_path=METRICS_PATH)