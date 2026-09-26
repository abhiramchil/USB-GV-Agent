"""Inference wrapper for the local AI-usage text classifier."""

import argparse
from pathlib import Path
from typing import Any

import joblib


AI_USAGE_THRESHOLD = 0.75
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ai_usage_classifier.joblib"


class AIUsageClassifier:
    """Classify candidate snippets without sending them to an external LLM."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, threshold: float = AI_USAGE_THRESHOLD):
        if not 0.5 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.5 and 1.0")
        self.model_path = Path(model_path)
        self.threshold = threshold
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Classifier model not found at {self.model_path}. Run: python src/train_ai_classifier.py"
            )
        self.pipeline = joblib.load(self.model_path)

    def predict_proba(self, text: str) -> dict[str, float]:
        """Return probabilities for both classes from the saved pipeline."""
        probabilities = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        return {
            "not_ai_usage": float(probabilities[classes.index(0)]),
            "real_ai_usage": float(probabilities[classes.index(1)]),
        }

    def predict(self, text: str) -> dict[str, Any]:
        """Return a thresholded result, preserving uncertainty below the threshold."""
        probabilities = self.predict_proba(text)
        ai_probability = probabilities["real_ai_usage"]
        is_ai_usage = ai_probability >= self.threshold
        status = "REAL_AI_USAGE" if is_ai_usage else (
            "UNCERTAIN" if ai_probability >= 0.5 else "NOT_AI_USAGE"
        )
        return {
            "is_ai_usage": is_ai_usage,
            "confidence": ai_probability if is_ai_usage else probabilities["not_ai_usage"],
            "real_ai_probability": ai_probability,
            "threshold": self.threshold,
            "status": status,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify whether a snippet represents real AI usage.")
    parser.add_argument("text", help="Code or text snippet to classify")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to a saved classifier")
    parser.add_argument("--threshold", type=float, default=AI_USAGE_THRESHOLD)
    args = parser.parse_args()

    result = AIUsageClassifier(args.model, args.threshold).predict(args.text)
    print(f"AI usage: {result['is_ai_usage']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Status: {result['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())