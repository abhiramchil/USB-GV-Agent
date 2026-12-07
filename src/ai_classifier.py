"""Inference wrapper for the local AI-usage text classifier."""

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib


REJECT_THRESHOLD = 0.50  # below this probability a candidate is discarded
HIGH_CONFIDENCE_THRESHOLD = 0.75  # at or above this a finding is high confidence
AI_USAGE_THRESHOLD = HIGH_CONFIDENCE_THRESHOLD  # backwards-compatible alias
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ai_usage_classifier.joblib"

TIER_HIGH = "HIGH_CONFIDENCE"
TIER_LOW = "LOW_CONFIDENCE"
TIER_REJECTED = "REJECTED"


def confidence_tier(
    probability: float,
    reject_threshold: float = REJECT_THRESHOLD,
    high_threshold: float = HIGH_CONFIDENCE_THRESHOLD,
) -> str:
    """Map a real-AI-usage probability to a tier: <0.50 reject, 0.50-<0.75 low, >=0.75 high."""
    if probability >= high_threshold:
        return TIER_HIGH
    if probability >= reject_threshold:
        return TIER_LOW
    return TIER_REJECTED


class AIUsageClassifier:
    """Classify candidate snippets without sending them to an external LLM.

    The fitted TF-IDF vectorizer and Logistic Regression model are loaded once
    from the saved pipeline; nothing is refit at inference time.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        threshold: float = HIGH_CONFIDENCE_THRESHOLD,
        reject_threshold: float = REJECT_THRESHOLD,
    ):
        if not 0.0 < reject_threshold <= threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 < reject_threshold <= threshold <= 1")
        self.model_path = Path(model_path)
        self.threshold = threshold  # high-confidence threshold
        self.reject_threshold = reject_threshold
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
        """Return a tiered result.

        ``is_ai_usage`` means the candidate is retained (tier HIGH or LOW).
        ``confidence`` is always the probability of real AI usage, so a retained
        finding's score is directly comparable across tiers.
        """
        ai_probability = self.predict_proba(text)["real_ai_usage"]
        tier = confidence_tier(ai_probability, self.reject_threshold, self.threshold)
        status = {TIER_HIGH: "REAL_AI_USAGE", TIER_LOW: "UNCERTAIN", TIER_REJECTED: "NOT_AI_USAGE"}[tier]
        return {
            "is_ai_usage": tier != TIER_REJECTED,
            "confidence": ai_probability,
            "real_ai_probability": ai_probability,
            "confidence_tier": tier,
            "requires_manual_verification": tier == TIER_LOW,
            "threshold": self.threshold,
            "reject_threshold": self.reject_threshold,
            "status": status,
        }


@lru_cache(maxsize=4)
def get_classifier(model_path: str | Path = DEFAULT_MODEL_PATH) -> AIUsageClassifier:
    """Return a process-wide cached classifier so the model is deserialized once, not per scan."""
    return AIUsageClassifier(model_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify whether a snippet represents real AI usage.")
    parser.add_argument("text", help="Code or text snippet to classify")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to a saved classifier")
    parser.add_argument("--threshold", type=float, default=HIGH_CONFIDENCE_THRESHOLD, help="High-confidence threshold")
    parser.add_argument("--reject-threshold", type=float, default=REJECT_THRESHOLD)
    args = parser.parse_args()

    result = AIUsageClassifier(args.model, args.threshold, args.reject_threshold).predict(args.text)
    print(f"AI usage: {result['is_ai_usage']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Tier: {result['confidence_tier']}")
    print(f"Status: {result['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())