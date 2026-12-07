"""Tests for the three-tier confidence policy, threshold evaluation, and model reuse."""

import json
from pathlib import Path

import pytest

from ai_classifier import (
    HIGH_CONFIDENCE_THRESHOLD,
    REJECT_THRESHOLD,
    TIER_HIGH,
    TIER_LOW,
    TIER_REJECTED,
    AIUsageClassifier,
    confidence_tier,
    get_classifier,
)
from ai_detector import detect_ai_usage
from scanner import RepositoryFile
from train_ai_classifier import DATA_PATH, evaluate_at_threshold, train_model


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("models")
    model_path, metrics_path = directory / "model.joblib", directory / "metrics.json"
    train_model(DATA_PATH, model_path, metrics_path)
    return model_path, metrics_path


@pytest.mark.parametrize(
    "probability, tier",
    [
        (0.0, TIER_REJECTED),
        (0.4999, TIER_REJECTED),
        (0.50, TIER_LOW),  # lower bound inclusive
        (0.7499, TIER_LOW),
        (0.75, TIER_HIGH),  # upper bound inclusive
        (1.0, TIER_HIGH),
    ],
)
def test_tier_boundaries(probability: float, tier: str) -> None:
    assert confidence_tier(probability) == tier


def test_default_thresholds() -> None:
    assert (REJECT_THRESHOLD, HIGH_CONFIDENCE_THRESHOLD) == (0.50, 0.75)


def test_predict_is_consistent_with_probability(trained: tuple[Path, Path]) -> None:
    classifier = AIUsageClassifier(trained[0])
    for text in ["from openai import OpenAI", "# TODO: add AI later", "class UserModel: pass"]:
        result = classifier.predict(text)
        assert result["confidence"] == result["real_ai_probability"]
        assert result["confidence_tier"] == confidence_tier(result["confidence"])
        assert result["is_ai_usage"] == (result["confidence_tier"] != TIER_REJECTED)
        assert result["requires_manual_verification"] == (result["confidence_tier"] == TIER_LOW)


def test_invalid_thresholds_rejected(trained: tuple[Path, Path]) -> None:
    with pytest.raises(ValueError):
        AIUsageClassifier(trained[0], threshold=0.4, reject_threshold=0.5)


def test_evaluate_at_threshold_known_values() -> None:
    labels = [1, 1, 1, 0, 0, 0]
    probabilities = [0.9, 0.6, 0.3, 0.8, 0.4, 0.1]
    at_50 = evaluate_at_threshold(labels, probabilities, 0.50)
    assert at_50["confusion_matrix"] == [[2, 1], [1, 2]]  # TN=2 FP=1 FN=1 TP=2
    assert at_50["precision"] == pytest.approx(2 / 3)
    assert at_50["recall"] == pytest.approx(2 / 3)
    at_75 = evaluate_at_threshold(labels, probabilities, 0.75)
    assert at_75["confusion_matrix"] == [[2, 1], [2, 1]]
    assert at_75["accuracy"] == pytest.approx(0.5)


def test_training_writes_metrics_for_both_thresholds(trained: tuple[Path, Path]) -> None:
    metrics = json.loads(trained[1].read_text())
    assert [entry["threshold"] for entry in metrics["thresholds"]] == [0.50, 0.75]
    for entry in metrics["thresholds"]:
        assert {"accuracy", "precision", "recall", "f1", "confusion_matrix"} <= entry.keys()
    # Raising the threshold can only reduce recall.
    assert metrics["thresholds"][1]["recall"] <= metrics["thresholds"][0]["recall"]


def test_no_rows_duplicated_across_train_and_test() -> None:
    import pandas as pd

    frame = pd.read_csv(DATA_PATH).drop_duplicates()
    assert not frame["text"].duplicated().any()


def test_classifier_is_cached_and_not_refit(trained: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    get_classifier.cache_clear()
    first = get_classifier(trained[0])
    assert get_classifier(trained[0]) is first  # same object: loaded once

    def fail(*args, **kwargs):
        raise AssertionError("model must not be retrained during inference")

    monkeypatch.setattr(first.pipeline, "fit", fail)
    first.predict("from openai import OpenAI")
    detect_ai_usage([RepositoryFile("a.py", "from openai import OpenAI\n")], "repo", classifier=first)


def test_findings_carry_tier_score_and_json(trained: tuple[Path, Path]) -> None:
    classifier = AIUsageClassifier(trained[0])
    files = [RepositoryFile("app.py", "from openai import OpenAI\nclient.chat.completions.create(model='gpt-4o', messages=m)\nx = 1\n")]
    profile = detect_ai_usage(files, "repo", classifier=classifier)
    assert profile.findings, "expected at least one retained finding"
    payload = json.loads(json.dumps(profile.to_dict()))
    for finding in payload["findings"]:
        assert finding["confidence_tier"] in {TIER_HIGH, TIER_LOW}
        assert REJECT_THRESHOLD <= finding["classifier_confidence"] <= 1.0
        assert finding["requires_manual_verification"] == (finding["confidence_tier"] == TIER_LOW)
    assert payload["high_confidence_count"] + payload["manual_verification_count"] == len(payload["findings"])


def test_rejected_candidates_are_dropped() -> None:
    class AlwaysRejected:
        def predict(self, text: str) -> dict:
            return {
                "is_ai_usage": False, "confidence": 0.2, "real_ai_probability": 0.2,
                "confidence_tier": TIER_REJECTED, "requires_manual_verification": False, "status": "NOT_AI_USAGE",
            }

    profile = detect_ai_usage([RepositoryFile("a.py", "import openai\n")], "repo", classifier=AlwaysRejected())
    assert profile.findings == [] and profile.uses_ai is False
