from pathlib import Path

import pytest

from ai_classifier import AIUsageClassifier
from train_ai_classifier import DATA_PATH, train_model


@pytest.fixture(scope="module")
def classifier(tmp_path_factory: pytest.TempPathFactory) -> AIUsageClassifier:
    model_path = tmp_path_factory.mktemp("models") / "ai_usage_classifier.joblib"
    train_model(DATA_PATH, model_path)
    return AIUsageClassifier(model_path)


def test_real_openai_import_is_ai_usage(classifier: AIUsageClassifier) -> None:
    result = classifier.predict("from openai import OpenAI")
    assert result["is_ai_usage"] is True
    assert result["status"] in {"REAL_AI_USAGE", "UNCERTAIN"}  # retained at high or low confidence


def test_real_inference_is_ai_usage(classifier: AIUsageClassifier) -> None:
    result = classifier.predict("client.chat.completions.create(model='gpt-5', messages=messages)")
    assert result["is_ai_usage"] is True


def test_real_embedding_is_ai_usage(classifier: AIUsageClassifier) -> None:
    result = classifier.predict("model = SentenceTransformer('all-MiniLM-L6-v2'); model.encode(document)")
    assert result["is_ai_usage"] is True


@pytest.mark.parametrize(
    "text",
    [
        "pipeline('text-classification')",
        "bedrock_runtime.invoke_model(modelId='amazon.titan-text-express-v1', body=body)",
    ],
)
def test_real_model_framework_calls_are_ai_usage(classifier: AIUsageClassifier, text: str) -> None:
    result = classifier.predict(text)
    assert result["is_ai_usage"] is True


@pytest.mark.parametrize(
    "text",
    [
        "# AI implementation coming soon",
        "model = DatabaseModel()",
        "README: Our company uses artificial intelligence",
        "embedding_dimension = 384",
        "class UserModel: pass",
    ],
)
def test_non_implementation_examples_are_not_high_confidence(classifier: AIUsageClassifier, text: str) -> None:
    result = classifier.predict(text)
    assert result["confidence_tier"] != "HIGH_CONFIDENCE"
    assert result["status"] in {"NOT_AI_USAGE", "UNCERTAIN"}


def test_threshold_is_configurable(classifier: AIUsageClassifier) -> None:
    strict_classifier = AIUsageClassifier(classifier.model_path, threshold=0.99)
    result = strict_classifier.predict("from openai import OpenAI")
    assert result["threshold"] == 0.99
    assert result["confidence_tier"] != "HIGH_CONFIDENCE" or result["real_ai_probability"] >= 0.99
