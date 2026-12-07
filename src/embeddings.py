"""Local Sentence Transformers embeddings for structured AI findings."""

from functools import lru_cache
import threading
from typing import Any

from models import AIFinding
from runtime_config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, RuntimeConfig

DEFAULT_BATCH_SIZE = 64
_encode_lock = threading.Lock()


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model is unavailable or misbehaves."""


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Load the Sentence Transformers model once per process and reuse it for every request."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise EmbeddingError("Install sentence-transformers before generating embeddings.") from error
    try:
        model = SentenceTransformer(model_name)
    except Exception as error:
        raise EmbeddingError(f"Could not load embedding model {model_name}: {error}") from error
    dimension_of = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    if dimension_of() != EMBEDDING_DIMENSIONS:
        raise EmbeddingError(f"{model_name} does not produce {EMBEDDING_DIMENSIONS}-dimensional embeddings.")
    return model


def finding_text(finding: AIFinding) -> str:
    """Render a finding as structured text: evidence plus the context a policy match needs."""
    location = f"{finding.file_path}:{finding.line_number}" if finding.line_number else finding.file_path
    lines = [
        f"Category: {finding.category}",
        f"Technology: {finding.detected_technology}",
        f"Location: {location}",
        f"Evidence: {finding.evidence}",
        f"Explanation: {finding.explanation}",
    ]
    if finding.confidence_tier:
        lines.append(f"Detection confidence: {finding.confidence_tier.replace('_', ' ').lower()}")
    if finding.requires_manual_verification:
        lines.append("Requires manual verification")
    return "\n".join(lines)


def embed_texts(texts: list[str], batch_size: int = DEFAULT_BATCH_SIZE) -> list[list[float]]:
    """Embed many texts in batches with the shared model. Vectors are L2-normalized (cosine-ready)."""
    if not texts:
        return []
    model = get_embedding_model()
    try:
        # SentenceTransformer.encode batches internally; the lock avoids concurrent encodes
        # from the threaded server oversubscribing CPU threads.
        with _encode_lock:
            vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    except Exception as error:
        raise EmbeddingError(f"Embedding generation failed: {error}") from error
    return [[float(value) for value in vector] for vector in vectors]


def embed_findings(
    findings: list[AIFinding], config: RuntimeConfig | None = None, batch_size: int = DEFAULT_BATCH_SIZE
) -> list[tuple[str, list[float]]]:
    """Return ``(finding_text, embedding)`` per finding, in order, using one batched model call set."""
    texts = [finding_text(finding) for finding in findings]
    return list(zip(texts, embed_texts(texts, batch_size)))
