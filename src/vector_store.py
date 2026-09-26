"""PostgreSQL/pgvector persistence for scanner evidence."""

import json
from typing import Any

from embeddings import EmbeddingError
from models import RepositoryAIProfile
from runtime_config import RuntimeConfig


class VectorStoreError(RuntimeError):
    """Raised when PostgreSQL/pgvector cannot be reached or configured."""


CREATE_TABLE_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS ai_governance_findings (
    id BIGSERIAL PRIMARY KEY,
    repository TEXT NOT NULL,
    file_path TEXT NOT NULL,
    category TEXT NOT NULL,
    detected_technology TEXT NOT NULL,
    evidence TEXT NOT NULL,
    explanation TEXT NOT NULL,
    line_number INTEGER,
    metadata JSONB NOT NULL,
    embedding vector(1536) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ai_governance_findings_embedding_idx
ON ai_governance_findings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


def index_profile(profile: RepositoryAIProfile, embeddings: list[tuple[str, list[float]]], config: RuntimeConfig) -> int:
    """Create the pgvector table and insert the profile's embedded findings."""
    if not config.database_url:
        raise VectorStoreError("Configure a PostgreSQL database URL before indexing findings.")
    if len(embeddings) != len(profile.findings):
        raise VectorStoreError("Embedding count does not match finding count.")
    try:
        import psycopg
    except ImportError as error:
        raise VectorStoreError("Install psycopg[binary] before connecting to PostgreSQL.") from error

    try:
        with psycopg.connect(config.database_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(CREATE_TABLE_SQL)
                for finding, (text, embedding) in zip(profile.findings, embeddings):
                    metadata = {
                        "repository": profile.repository,
                        "line_end": finding.line_end,
                        "finding_text": text,
                    }
                    cursor.execute(
                        """
                        INSERT INTO ai_governance_findings
                        (repository, file_path, category, detected_technology, evidence,
                         explanation, line_number, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                        """,
                        (
                            profile.repository,
                            finding.file_path,
                            finding.category,
                            finding.detected_technology,
                            finding.evidence,
                            finding.explanation,
                            finding.line_number,
                            json.dumps(metadata),
                            vector_literal(embedding),
                        ),
                    )
            connection.commit()
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError(f"PostgreSQL/pgvector indexing failed: {error}") from error
    return len(profile.findings)