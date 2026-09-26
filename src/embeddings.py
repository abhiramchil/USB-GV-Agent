"""OpenAI embedding generation for governance evidence."""

from typing import Any

from models import AIFinding
from runtime_config import RuntimeConfig


class EmbeddingError(RuntimeError):
    """Raised when the embedding dependency or API is unavailable."""


def finding_text(finding: AIFinding) -> str:
    return (
        f"Category: {finding.category}\n"
        f"Technology: {finding.detected_technology}\n"
        f"File: {finding.file_path}\n"
        f"Evidence: {finding.evidence}\n"
        f"Explanation: {finding.explanation}"
    )


def embed_findings(findings: list[AIFinding], config: RuntimeConfig) -> list[tuple[str, list[float]]]:
    """Create one embedding per finding using the configured OpenAI model."""
    if not config.openai_api_key:
        raise EmbeddingError("Configure an OpenAI API key before indexing findings.")
    try:
        from openai import OpenAI
    except ImportError as error:
        raise EmbeddingError("Install the OpenAI package before generating embeddings.") from error

    client = OpenAI(api_key=config.openai_api_key)
    texts = [finding_text(finding) for finding in findings]
    try:
        response: Any = client.embeddings.create(model=config.embedding_model, input=texts)
    except Exception as error:
        raise EmbeddingError(f"OpenAI embedding request failed: {error}") from error
    return [(text, item.embedding) for text, item in zip(texts, response.data)]