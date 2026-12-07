"""Tests for local embeddings and pgvector storage (synthetic data only)."""

import json
import math
import uuid

import pytest

from embeddings import embed_findings, embed_texts, finding_text, get_embedding_model
from models import AIFinding, RepositoryAIProfile
from runtime_config import EMBEDDING_DIMENSIONS, RuntimeConfig, get_config
from vector_store import (
    VectorStoreError, ensure_schema, fetch_findings, index_profile, search_similar, vector_literal, _connect,
)


def make_finding(**overrides) -> AIFinding:
    values = dict(
        file_path="app/llm.py", line_number=3, category="MODEL_PROVIDER", detected_technology="OpenAI",
        evidence="from openai import OpenAI", explanation="Repository imports the OpenAI platform.",
        classifier_confidence=0.81, classifier_status="REAL_AI_USAGE", confidence_tier="HIGH_CONFIDENCE",
    )
    values.update(overrides)
    return AIFinding(**values)


def test_model_is_loaded_once_and_reused() -> None:
    assert get_embedding_model() is get_embedding_model()


def test_embeddings_are_384_dim_normalized_and_batched() -> None:
    texts = ["from openai import OpenAI", "pgvector similarity_search retriever", "class UserModel: pass"]
    vectors = embed_texts(texts, batch_size=2)  # forces more than one internal batch
    assert len(vectors) == 3 and all(len(v) == EMBEDDING_DIMENSIONS for v in vectors)
    assert all(math.isclose(sum(x * x for x in v), 1.0, abs_tol=1e-3) for v in vectors)
    single = embed_texts([texts[0]])[0]
    assert sum(a * b for a, b in zip(single, vectors[0])) > 0.999  # batching does not change the result
    assert embed_texts([]) == []


def test_semantically_related_findings_are_closer() -> None:
    a, b, c = embed_texts(["OpenAI chat completion call", "Anthropic Claude messages API call", "CSS flexbox layout margin"])
    cos = lambda x, y: sum(p * q for p, q in zip(x, y))
    assert cos(a, b) > cos(a, c)


def test_finding_text_contains_structured_context() -> None:
    text = finding_text(make_finding(confidence_tier="LOW_CONFIDENCE", requires_manual_verification=True))
    for expected in ["MODEL_PROVIDER", "OpenAI", "app/llm.py:3", "from openai import OpenAI", "low confidence", "manual verification"]:
        assert expected in text


def test_embed_findings_returns_text_and_vector_per_finding() -> None:
    findings = [make_finding(), make_finding(category="EMBEDDINGS", evidence="model.encode(docs)")]
    results = embed_findings(findings)
    assert [text for text, _ in results] == [finding_text(f) for f in findings]
    assert all(len(vector) == EMBEDDING_DIMENSIONS for _, vector in results)


def test_config_has_no_secret_in_repr() -> None:
    assert "secret-password" not in repr(RuntimeConfig(database_url="postgresql://u:secret-password@h/db"))


def test_frontend_has_no_openai_or_credential_inputs() -> None:
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "src" / "web" / "index.html").read_text().lower()
    assert "openai" not in html and 'type="password"' not in html and "/api/configure" not in html


def test_index_rejects_wrong_dimension() -> None:
    profile = RepositoryAIProfile(repository="r", findings=[make_finding()])
    with pytest.raises(VectorStoreError):
        index_profile(profile, [("t", [0.0] * 1536)], RuntimeConfig(database_url="unused"))


# ---- database integration (skipped when PostgreSQL is not reachable) ----

@pytest.fixture()
def db():
    config = get_config()
    table = f"test_findings_{uuid.uuid4().hex[:10]}"
    try:
        connection = _connect(config)
    except Exception:
        pytest.skip("PostgreSQL is not reachable")
    connection.autocommit = True
    yield config, table, connection
    connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.close()


def test_index_store_retrieve_and_search(db) -> None:
    config, table, _ = db
    findings = [
        make_finding(),
        make_finding(category="VECTOR_DATABASE", detected_technology="Vector database", evidence="pgvector store", line_number=9),
        make_finding(category="RAG", detected_technology="RAG", evidence="retriever.similarity_search(q)", line_number=12,
                     confidence_tier="LOW_CONFIDENCE", requires_manual_verification=True, classifier_confidence=0.6),
    ]
    profile = RepositoryAIProfile(repository="https://example.test/synthetic", uses_ai=True, findings=findings)
    embeddings = embed_findings(findings)
    assert index_profile(profile, embeddings, config, table) == 3

    stored = fetch_findings(config, profile.repository, table=table)
    assert [row["category"] for row in stored] == ["MODEL_PROVIDER", "VECTOR_DATABASE", "RAG"]
    assert all(row["embedding_dimensions"] == EMBEDDING_DIMENSIONS for row in stored)
    assert all(row["embedding_model"] == "all-MiniLM-L6-v2" for row in stored)
    assert stored[2]["metadata"]["requires_manual_verification"] is True
    assert stored[2]["metadata"]["confidence_tier"] == "LOW_CONFIDENCE"

    query = embed_texts(["retrieval augmented generation similarity search"])[0]
    top = search_similar(config, query, k=3, table=table)
    assert top[0]["category"] == "RAG" and top[0]["similarity"] >= top[-1]["similarity"]


def test_legacy_1536_table_is_migrated_without_data_loss(db) -> None:
    config, table, connection = db
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    connection.execute(
        f"""CREATE TABLE {table} (id BIGSERIAL PRIMARY KEY, repository TEXT NOT NULL, file_path TEXT NOT NULL,
        category TEXT NOT NULL, detected_technology TEXT NOT NULL, evidence TEXT NOT NULL, explanation TEXT NOT NULL,
        line_number INTEGER, metadata JSONB NOT NULL, embedding vector(1536) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"""
    )
    connection.execute(
        f"INSERT INTO {table} (repository, file_path, category, detected_technology, evidence, explanation, metadata, embedding) "
        f"VALUES ('legacy','a.py','X','Y','e','x','{{}}', %s::vector)",
        (vector_literal([0.5] * 1536),),
    )
    with connection.cursor() as cursor:
        actions = ensure_schema(cursor, table)
        assert actions and "legacy" in actions[0]
        assert ensure_schema(cursor, table) == []  # idempotent
        cursor.execute(f"SELECT vector_dims(embedding_legacy), embedding IS NULL FROM {table}")
        assert cursor.fetchone() == (1536, True)  # old vector preserved, new column empty
    profile = RepositoryAIProfile(repository="new", findings=[make_finding()])
    assert index_profile(profile, embed_findings(profile.findings), config, table) == 1
    assert len(fetch_findings(config, "new", table=table)) == 1
