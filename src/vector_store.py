"""PostgreSQL/pgvector persistence for scanner evidence (384-dim local embeddings)."""

from dataclasses import dataclass
import json
import re
from typing import Any
import uuid

from embeddings import EmbeddingError
from models import RepositoryAIProfile
from runtime_config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, RuntimeConfig

TABLE_NAME = "ai_governance_findings"


class VectorStoreError(RuntimeError):
    """Raised when PostgreSQL/pgvector cannot be reached or configured."""


def create_table_sql(table: str) -> str:
    # `table` is only ever a module constant or an identifier chosen by tests; it is validated below.
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table} (
    id BIGSERIAL PRIMARY KEY,
    repository TEXT NOT NULL,
    file_path TEXT NOT NULL,
    category TEXT NOT NULL,
    detected_technology TEXT NOT NULL,
    evidence TEXT NOT NULL,
    explanation TEXT NOT NULL,
    line_number INTEGER,
    metadata JSONB NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}),
    embedding_model TEXT,
    scan_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _check_table_name(table: str) -> str:
    if not table.replace("_", "").isalnum() or table[0].isdigit():
        raise VectorStoreError("Invalid table name.")
    return table


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(str(value) for value in values) + "]"


def ensure_schema(cursor: Any, table: str | None = None) -> list[str]:
    """Create or non-destructively upgrade the findings table to 384-dimension embeddings.

    * No table: create it.
    * Table already 384-dim: only add missing columns and the index.
    * Table with the old 1536-dim ``embedding`` column: the column is renamed to
      ``embedding_legacy`` (data and values preserved), and a new nullable 384-dim
      ``embedding`` column is added. Nothing is dropped except the obsolete ANN index
      on the old column, which is only a derived structure.

    Returns a list of human-readable actions taken.
    """
    table = _check_table_name(table or TABLE_NAME)
    actions: list[str] = []
    cursor.execute(create_table_sql(table))
    cursor.execute(
        """
        SELECT a.atttypmod FROM pg_attribute a
        WHERE a.attrelid = %s::regclass AND a.attname = 'embedding' AND NOT a.attisdropped
        """,
        (table,),
    )
    row = cursor.fetchone()
    dimensions = row[0] if row else None
    if dimensions is not None and dimensions != EMBEDDING_DIMENSIONS:
        cursor.execute(f"DROP INDEX IF EXISTS {table}_embedding_idx")
        cursor.execute(f"ALTER TABLE {table} RENAME COLUMN embedding TO embedding_legacy")
        cursor.execute(f"ALTER TABLE {table} ALTER COLUMN embedding_legacy DROP NOT NULL")
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN embedding vector({EMBEDDING_DIMENSIONS})")
        actions.append(f"preserved legacy {dimensions}-dim vectors in embedding_legacy; added {EMBEDDING_DIMENSIONS}-dim embedding")
    cursor.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS embedding_model TEXT")
    # scan_id ties each finding to the scan that produced it. Existing rows keep NULL and are never matched by a scan.
    cursor.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS scan_id TEXT")
    cursor.execute(f"CREATE INDEX IF NOT EXISTS {table}_scan_id_idx ON {table} (scan_id)")
    # HNSW needs no training data (unlike ivfflat), so it behaves well on small and empty tables.
    cursor.execute(f"CREATE INDEX IF NOT EXISTS {table}_embedding_idx ON {table} USING hnsw (embedding vector_cosine_ops)")
    return actions


def _connect(config: RuntimeConfig) -> Any:
    if not config.database_url:
        raise VectorStoreError("DATABASE_URL is not set. Add it to .env or the environment before indexing findings.")
    try:
        import psycopg
    except ImportError as error:
        raise VectorStoreError("Install psycopg[binary] before connecting to PostgreSQL.") from error
    return psycopg.connect(config.database_url, connect_timeout=10)


SCAN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def new_scan_id() -> str:
    """A random identifier that groups every finding written by one scan."""
    return uuid.uuid4().hex


def check_scan_id(scan_id: str) -> str:
    if not isinstance(scan_id, str) or not SCAN_ID_PATTERN.match(scan_id):
        raise ValueError("scan_id must be a 32-character lowercase hexadecimal string.")
    return scan_id


@dataclass(frozen=True)
class IndexResult:
    """What one indexing call wrote: the scan it belongs to and the database id of each finding, in order."""

    scan_id: str
    finding_ids: list[int]


def index_profile_with_ids(
    profile: RepositoryAIProfile,
    embeddings: list[tuple[str, list[float]]],
    config: RuntimeConfig,
    table: str | None = None,
    scan_id: str | None = None,
) -> IndexResult:
    """Ensure the schema, then insert the profile's embedded findings in one transaction.

    Every call gets a fresh ``scan_id`` (unless one is supplied), so findings from earlier scans of the
    same repository stay separate and later retrieval can be scoped to exactly this scan.
    """
    if len(embeddings) != len(profile.findings):
        raise VectorStoreError("Embedding count does not match finding count.")
    for _, vector in embeddings:
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise VectorStoreError(f"Expected {EMBEDDING_DIMENSIONS}-dimensional embeddings, got {len(vector)}.")
    table = _check_table_name(table or TABLE_NAME)
    scan_id = check_scan_id(scan_id) if scan_id else new_scan_id()

    rows = []
    for finding, (text, embedding) in zip(profile.findings, embeddings):
        metadata = {
            "repository": profile.repository,
            "scan_id": scan_id,
            "line_end": finding.line_end,
            "classifier_confidence": finding.classifier_confidence,
            "classifier_status": finding.classifier_status,
            "confidence_tier": finding.confidence_tier,
            "requires_manual_verification": finding.requires_manual_verification,
            "trigger_rule": finding.trigger_rule,
            "finding_text": text,
        }
        rows.append(
            (
                profile.repository, finding.file_path, finding.category, finding.detected_technology,
                finding.evidence, finding.explanation, finding.line_number, json.dumps(metadata),
                vector_literal(embedding), EMBEDDING_MODEL_NAME, scan_id,
            )
        )
    finding_ids: list[int] = []
    try:
        with _connect(config) as connection:  # commits on success, rolls back on error
            with connection.cursor() as cursor:
                ensure_schema(cursor, table)
                if rows:
                    cursor.executemany(
                        f"""
                        INSERT INTO {table}
                        (repository, file_path, category, detected_technology, evidence, explanation,
                         line_number, metadata, embedding, embedding_model, scan_id)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector, %s, %s)
                        RETURNING id
                        """,
                        rows,
                        returning=True,
                    )
                    while True:  # one result set (one id) per inserted row
                        row = cursor.fetchone()
                        if row is not None:
                            finding_ids.append(row[0])
                        if not cursor.nextset():
                            break
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError(f"PostgreSQL/pgvector indexing failed: {type(error).__name__}: {error}") from error
    if len(finding_ids) != len(rows):
        raise VectorStoreError("Indexing did not return an id for every finding.")
    return IndexResult(scan_id=scan_id, finding_ids=finding_ids)


def index_profile(
    profile: RepositoryAIProfile,
    embeddings: list[tuple[str, list[float]]],
    config: RuntimeConfig,
    table: str | None = None,
) -> int:
    """Index a profile and return how many findings were stored (kept for existing callers)."""
    return len(index_profile_with_ids(profile, embeddings, config, table).finding_ids)


def fetch_findings(config: RuntimeConfig, repository: str, limit: int = 100, table: str | None = None) -> list[dict[str, Any]]:
    """Return stored findings for a repository, including the stored embedding dimensionality."""
    table = _check_table_name(table or TABLE_NAME)
    try:
        with _connect(config) as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, file_path, line_number, category, detected_technology, evidence,
                       metadata, vector_dims(embedding), embedding_model
                FROM {table} WHERE repository = %s ORDER BY id LIMIT %s
                """,
                (repository, limit),
            )
            keys = ["id", "file_path", "line_number", "category", "detected_technology", "evidence",
                    "metadata", "embedding_dimensions", "embedding_model"]
            return [dict(zip(keys, row)) for row in cursor.fetchall()]
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError(f"PostgreSQL/pgvector query failed: {type(error).__name__}: {error}") from error


def search_similar(
    config: RuntimeConfig, query_embedding: list[float], k: int = 5, table: str | None = None
) -> list[dict[str, Any]]:
    """Top-k stored findings by cosine similarity to a query embedding (1 = identical direction)."""
    table = _check_table_name(table or TABLE_NAME)
    try:
        with _connect(config) as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, file_path, category, detected_technology, evidence,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM {table} WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector LIMIT %s
                """,
                (vector_literal(query_embedding), vector_literal(query_embedding), k),
            )
            keys = ["id", "file_path", "category", "detected_technology", "evidence", "similarity"]
            return [dict(zip(keys, row)) for row in cursor.fetchall()]
    except Exception as error:
        raise VectorStoreError(f"PostgreSQL/pgvector query failed: {type(error).__name__}: {error}") from error
