"""Standalone governance policy ingestion: validate, chunk, embed and store policies in pgvector.

This module is deliberately independent of repository scanning. Policies are
precomputed once into the ``governance_policies`` table and reused by every
later scan. It shares only the cached local embedding model, the database
configuration (``DATABASE_URL``), and small connection helpers.

Ingestion is idempotent:
  * unchanged chunks are neither re-embedded nor rewritten;
  * chunks whose stored fields changed but whose embedded text did not (for
    example a severity or version bump) are updated without re-embedding;
  * chunks whose embedded text changed are re-embedded and updated in place;
  * chunks that no longer exist (a policy got shorter) are deleted;
  * policies missing from the dataset are deleted only when ``--prune`` is given.

Usage:
    python src/policy_ingestion.py                      # ingest data/governance_policies.json
    python src/policy_ingestion.py --dry-run            # validate and chunk only; no database, no model
    python src/policy_ingestion.py --policies my.json --prune
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from embeddings import EmbeddingError, embed_texts
from runtime_config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, RuntimeConfig, get_config
from vector_store import VectorStoreError, _check_table_name, _connect, vector_literal

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = ROOT / "data" / "governance_policies.json"
POLICY_TABLE = "governance_policies"
# MiniLM truncates around 256 word pieces (~1,000 characters), so chunks stay below that.
DEFAULT_MAX_CHUNK_CHARS = 700
SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
POLICY_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(-[A-Z0-9]+)+$")
VERSION_PATTERN = re.compile(r"^\d+\.\d+(\.\d+)?$")


class PolicyValidationError(ValueError):
    """Raised with every validation problem found in a policy dataset."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Policy dataset is invalid:\n- " + "\n- ".join(errors))


@dataclass(frozen=True)
class Policy:
    policy_id: str
    title: str
    category: str
    version: str
    severity: str
    policy_text: str
    remediation: str


@dataclass(frozen=True)
class PolicyDataset:
    name: str
    version: str
    disclaimer: str
    policies: list[Policy]


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    chunk_index: int
    chunk_count: int
    chunk_id: str
    title: str
    category: str
    version: str
    severity: str
    text: str
    remediation: str
    metadata: dict[str, Any]
    embedding_input: str
    embedding_hash: str  # hash of what is embedded; unchanged means the stored vector is still valid
    content_hash: str  # hash of everything stored for the chunk; unchanged means nothing to write


@dataclass
class IngestionReport:
    policies: int = 0
    chunks: int = 0
    inserted: int = 0
    re_embedded: int = 0  # existing chunks whose embedded text changed
    metadata_updated: int = 0  # changed fields only; vector reused
    unchanged: int = 0
    deleted_chunks: int = 0
    pruned_policies: int = 0
    embedded_texts: int = 0
    embedding_seconds: float = 0.0
    details: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- loading and validation

def _require_text(value: Any, label: str, errors: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label} must be a non-empty string")
        return ""
    return value.strip()


def parse_policy_text(value: Any, label: str, errors: list[str]) -> str:
    """Accept policy text as one string or a list of paragraph/section strings joined by blank lines."""
    if isinstance(value, list):
        if not value or not all(isinstance(block, str) and block.strip() for block in value):
            errors.append(f"{label} must be a non-empty list of non-empty strings")
            return ""
        return "\n\n".join(block.strip() for block in value)
    return _require_text(value, label, errors)


def load_policies(path: Path = DEFAULT_POLICY_PATH) -> PolicyDataset:
    """Read and validate a policy dataset, collecting all errors before raising.

    The dataset and every policy must be explicitly marked ``"fictional": true`` so that a
    real or proprietary policy file cannot be ingested by accident.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PolicyValidationError([f"policy file not found: {path}"]) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise PolicyValidationError([f"policy file is not valid UTF-8 JSON: {error}"]) from None

    errors: list[str] = []
    if not isinstance(raw, dict):
        raise PolicyValidationError(["top level must be a JSON object"])
    if raw.get("fictional") is not True:
        errors.append('dataset must declare "fictional": true')
    disclaimer = _require_text(raw.get("disclaimer"), "dataset disclaimer", errors)
    if disclaimer and "fictional" not in disclaimer.lower():
        errors.append("dataset disclaimer must state that the policies are fictional")
    name = _require_text(raw.get("dataset_name"), "dataset_name", errors)
    dataset_version = _require_text(raw.get("dataset_version"), "dataset_version", errors)

    entries = raw.get("policies")
    if not isinstance(entries, list) or not entries:
        errors.append("policies must be a non-empty list")
        entries = []

    policies: list[Policy] = []
    seen: dict[str, int] = {}
    for position, entry in enumerate(entries, start=1):
        label = f"policy #{position}"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        policy_id = _require_text(entry.get("policy_id"), f"{label} policy_id", errors)
        if policy_id:
            label = f"policy {policy_id}"
            if not POLICY_ID_PATTERN.match(policy_id):
                errors.append(f"{label}: policy_id must look like DEMO-XXX-001")
            if policy_id in seen:
                errors.append(f"{label}: duplicate policy_id (also policy #{seen[policy_id]})")
            seen[policy_id] = position
        title = _require_text(entry.get("title"), f"{label} title", errors)
        category = _require_text(entry.get("category"), f"{label} category", errors)
        version = _require_text(entry.get("version"), f"{label} version", errors)
        if version and not VERSION_PATTERN.match(version):
            errors.append(f"{label}: version must look like 1.0 or 1.2.3")
        severity = _require_text(entry.get("severity"), f"{label} severity", errors).upper()
        if severity and severity not in SEVERITIES:
            errors.append(f"{label}: severity must be one of {', '.join(SEVERITIES)}")
        text = parse_policy_text(entry.get("policy_text"), f"{label} policy_text", errors)
        remediation = _require_text(entry.get("remediation"), f"{label} remediation", errors)
        if entry.get("fictional") is not True:
            errors.append(f'{label}: must declare "fictional": true')
        policies.append(Policy(policy_id, title, category, version, severity, text, remediation))

    if errors:
        raise PolicyValidationError(errors)
    return PolicyDataset(name, dataset_version, disclaimer, policies)


# --------------------------------------------------------------------------- chunking

def _split_oversized(block: str, max_chars: int) -> list[str]:
    """Split a section longer than max_chars into parts, keeping its list structure and heading.

    Lines (such as numbered clauses) are packed together with their line breaks preserved. A single
    line longer than the room available is split on sentence boundaries (joined with spaces), never
    mid-word. The heading stays with the first part, and every later part is prefixed with
    "<heading> (continued):" so it stays meaningful on its own. A part never consists of a heading
    alone, and parts stay within max_chars unless one unbreakable sentence is itself longer.
    """
    lines = [line.strip() for line in block.split("\n") if line.strip()]
    heading = lines[0] if lines and lines[0].endswith(":") else ""
    prefix = f"{heading[:-1]} (continued):" if heading else ""
    body = lines[1:] if heading else lines
    room = max_chars - len(prefix) - 1  # space left for body text on a continuation part

    # (text, separator placed before it): clauses start on a new line, sentences of one clause join with a space.
    units: list[tuple[str, str]] = []
    for line in body:
        sentences = re.split(r"(?<=[.!?])\s+", line) if len(line) > room else [line]
        units.extend((sentence, "\n" if position == 0 else " ") for position, sentence in enumerate(sentences))

    parts: list[str] = []
    current = heading  # the first part begins with the original heading, if any
    has_body = False
    for text, separator in units:
        candidate = f"{current}{separator if current else ''}{text}"
        if has_body and len(candidate) > max_chars:
            parts.append(current)
            current = f"{prefix}\n{text}" if prefix else text
        else:
            current = candidate if current else text
        has_body = True
    if current and has_body:
        parts.append(current)
    return parts or [block]


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]:
    """Pack whole sections (blank-line-separated blocks) into chunks of at most ``max_chars``.

    Sections such as "Requirements:" with numbered clauses stay together when they fit, so
    a clause is not separated from its heading. A single section larger than the limit is
    split between clauses (or sentences), repeating its heading on each continuation. A policy that fits in one chunk yields exactly one chunk.
    """
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]
    chunks: list[str] = []
    current = ""
    for block in blocks:
        for part in (_split_oversized(block, max_chars) if len(block) > max_chars else [block]):
            candidate = f"{current}\n\n{part}" if current else part
            if current and len(candidate) > max_chars:
                chunks.append(current)
                current = part
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _sections(text: str) -> list[str]:
    """Headings such as "Requirements:" that appear in a chunk, kept as source metadata."""
    headings = (m.group(1).removesuffix(" (continued)") for m in re.finditer(r"(?m)^([A-Z][A-Za-z /&()-]{2,50}):$", text))
    return list(dict.fromkeys(headings))  # de-duplicated, in order


def _source_name(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def build_chunks(
    dataset: PolicyDataset,
    source: Path = DEFAULT_POLICY_PATH,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    embedding_model: str = EMBEDDING_MODEL_NAME,
) -> list[PolicyChunk]:
    """Chunk every policy and compute stable identifiers and hashes. Pure function: no I/O, no model."""
    chunks: list[PolicyChunk] = []
    for policy in dataset.policies:
        pieces = chunk_text(policy.policy_text, max_chunk_chars)
        for index, piece in enumerate(pieces):
            # Embedded text carries policy identity so each chunk is meaningful on its own.
            embedding_input = f"Policy {policy.policy_id}: {policy.title}\nCategory: {policy.category}\n\n{piece}"
            metadata = {
                "source_file": _source_name(source),
                "dataset_name": dataset.name,
                "dataset_version": dataset.version,
                "fictional": True,
                "disclaimer": dataset.disclaimer,
                "sections": _sections(piece),
                "chunk_count": len(pieces),
                "max_chunk_chars": max_chunk_chars,
            }
            embedding_hash = _hash({"model": embedding_model, "input": embedding_input})
            row = {
                "policy_id": policy.policy_id, "chunk_index": index, "title": policy.title,
                "category": policy.category, "version": policy.version, "severity": policy.severity,
                "text": piece, "remediation": policy.remediation, "metadata": metadata,
                "embedding_hash": embedding_hash, "model": embedding_model,
            }
            chunks.append(
                PolicyChunk(
                    policy_id=policy.policy_id, chunk_index=index, chunk_count=len(pieces),
                    chunk_id=f"{policy.policy_id}#{index:02d}", title=policy.title, category=policy.category,
                    version=policy.version, severity=policy.severity, text=piece, remediation=policy.remediation,
                    metadata=metadata, embedding_input=embedding_input, embedding_hash=embedding_hash,
                    content_hash=_hash(row),
                )
            )
    return chunks


# --------------------------------------------------------------------------- database

def create_policy_table_sql(table: str) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table} (
    id BIGSERIAL PRIMARY KEY,
    policy_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL UNIQUE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    version TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    policy_text TEXT NOT NULL,
    remediation TEXT NOT NULL,
    metadata JSONB NOT NULL,
    embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL,
    embedding_model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (policy_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS {table}_policy_id_idx ON {table} (policy_id);
CREATE INDEX IF NOT EXISTS {table}_embedding_idx ON {table} USING hnsw (embedding vector_cosine_ops);
"""


def ensure_policy_schema(cursor: Any, table: str = POLICY_TABLE) -> None:
    """Create the policy table and indexes if absent. Never alters or drops existing objects."""
    cursor.execute(create_policy_table_sql(_check_table_name(table)))


def ingest_policies(
    config: RuntimeConfig,
    policy_path: Path = DEFAULT_POLICY_PATH,
    table: str = POLICY_TABLE,
    prune: bool = False,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> IngestionReport:
    """Ingest a policy dataset idempotently in a single transaction and return what changed."""
    table = _check_table_name(table)
    dataset = load_policies(policy_path)
    chunks = build_chunks(dataset, policy_path, max_chunk_chars)
    report = IngestionReport(policies=len(dataset.policies), chunks=len(chunks))

    try:
        with _connect(config) as connection:  # commits on success, rolls back on any error
            with connection.cursor() as cursor:
                # Serialize concurrent ingestion runs for this table for the duration of the transaction.
                cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (table,))
                ensure_policy_schema(cursor, table)
                cursor.execute(f"SELECT chunk_id, content_hash, metadata->>'embedding_hash' FROM {table}")
                existing = {row[0]: (row[1], row[2]) for row in cursor.fetchall()}

                to_embed: list[PolicyChunk] = []
                metadata_only: list[PolicyChunk] = []
                for chunk in chunks:
                    stored = existing.get(chunk.chunk_id)
                    if stored is None or stored[1] != chunk.embedding_hash:
                        to_embed.append(chunk)
                    elif stored[0] != chunk.content_hash:
                        metadata_only.append(chunk)
                    else:
                        report.unchanged += 1

                if to_embed:
                    started = time.perf_counter()
                    vectors = embed_texts([chunk.embedding_input for chunk in to_embed])
                    report.embedding_seconds = time.perf_counter() - started
                    report.embedded_texts = len(vectors)
                    if len(vectors) != len(to_embed) or any(len(v) != EMBEDDING_DIMENSIONS for v in vectors):
                        raise VectorStoreError(f"Embedding output is not {EMBEDDING_DIMENSIONS}-dimensional per chunk.")
                    for chunk, vector in zip(to_embed, vectors):
                        is_new = chunk.chunk_id not in existing
                        report.inserted += is_new
                        report.re_embedded += not is_new
                        report.details.append(f"{'insert' if is_new else 're-embed'} {chunk.chunk_id}")
                        cursor.execute(
                            f"""
                            INSERT INTO {table}
                            (policy_id, chunk_id, chunk_index, title, category, version, severity, policy_text,
                             remediation, metadata, embedding, embedding_model, content_hash)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector, %s, %s)
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                title = EXCLUDED.title, category = EXCLUDED.category, version = EXCLUDED.version,
                                severity = EXCLUDED.severity, policy_text = EXCLUDED.policy_text,
                                remediation = EXCLUDED.remediation, metadata = EXCLUDED.metadata,
                                embedding = EXCLUDED.embedding, embedding_model = EXCLUDED.embedding_model,
                                content_hash = EXCLUDED.content_hash, updated_at = NOW()
                            """,
                            _row(chunk, vector),
                        )

                for chunk in metadata_only:
                    report.metadata_updated += 1
                    report.details.append(f"update {chunk.chunk_id} (stored vector reused)")
                    cursor.execute(
                        f"""
                        UPDATE {table} SET title = %s, category = %s, version = %s, severity = %s,
                            policy_text = %s, remediation = %s, metadata = %s::jsonb, content_hash = %s,
                            updated_at = NOW()
                        WHERE chunk_id = %s
                        """,
                        (chunk.title, chunk.category, chunk.version, chunk.severity, chunk.text,
                         chunk.remediation, json.dumps(_stored_metadata(chunk)), chunk.content_hash, chunk.chunk_id),
                    )

                # Remove chunks that no longer exist, such as the tail of a policy that got shorter.
                current_ids = {chunk.chunk_id for chunk in chunks}
                dataset_policy_ids = {policy.policy_id for policy in dataset.policies}
                obsolete = [
                    chunk_id for chunk_id in existing
                    if chunk_id not in current_ids and chunk_id.rsplit("#", 1)[0] in dataset_policy_ids
                ]
                if obsolete:
                    cursor.execute(f"DELETE FROM {table} WHERE chunk_id = ANY(%s)", (obsolete,))
                    report.deleted_chunks += len(obsolete)
                    report.details.extend(f"delete obsolete {chunk_id}" for chunk_id in sorted(obsolete))

                if prune:
                    orphans = [
                        chunk_id for chunk_id in existing
                        if chunk_id.rsplit("#", 1)[0] not in dataset_policy_ids
                    ]
                    if orphans:
                        cursor.execute(f"DELETE FROM {table} WHERE chunk_id = ANY(%s)", (orphans,))
                        report.deleted_chunks += len(orphans)
                        report.pruned_policies = len({chunk_id.rsplit("#", 1)[0] for chunk_id in orphans})
                        report.details.extend(f"prune {chunk_id}" for chunk_id in sorted(orphans))
    except (VectorStoreError, EmbeddingError):
        raise
    except Exception as error:
        raise VectorStoreError(f"Policy ingestion failed: {type(error).__name__}: {error}") from error
    return report


def _stored_metadata(chunk: PolicyChunk) -> dict[str, Any]:
    # embedding_hash lives in metadata so a later run can tell whether the stored vector is still valid.
    return {**chunk.metadata, "embedding_hash": chunk.embedding_hash}


def _row(chunk: PolicyChunk, vector: list[float]) -> tuple[Any, ...]:
    return (
        chunk.policy_id, chunk.chunk_id, chunk.chunk_index, chunk.title, chunk.category, chunk.version,
        chunk.severity, chunk.text, chunk.remediation, json.dumps(_stored_metadata(chunk)),
        vector_literal(vector), EMBEDDING_MODEL_NAME, chunk.content_hash,
    )


# --------------------------------------------------------------------------- command line

def print_report(report: IngestionReport) -> None:
    print(f"Policies: {report.policies}  Chunks: {report.chunks}")
    print(
        f"Inserted: {report.inserted}  Re-embedded: {report.re_embedded}  "
        f"Metadata-only updates: {report.metadata_updated}  Unchanged: {report.unchanged}  "
        f"Deleted chunks: {report.deleted_chunks}"
    )
    print(f"Texts embedded: {report.embedded_texts} in {report.embedding_seconds:.2f}s")
    for line in report.details:
        print(f"  {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate, chunk, embed and store governance policies.")
    parser.add_argument("--policies", type=Path, default=DEFAULT_POLICY_PATH, help="Path to the policy JSON file")
    parser.add_argument("--max-chunk-chars", type=int, default=DEFAULT_MAX_CHUNK_CHARS)
    parser.add_argument("--prune", action="store_true", help="Also delete stored policies missing from the dataset")
    parser.add_argument("--dry-run", action="store_true", help="Validate and chunk only; touch neither the database nor the model")
    args = parser.parse_args(argv)

    try:
        dataset = load_policies(args.policies)
        chunks = build_chunks(dataset, args.policies, args.max_chunk_chars)
        if args.dry_run:
            print(f"Valid: {len(dataset.policies)} policies -> {len(chunks)} chunks ({dataset.name} v{dataset.version})")
            for chunk in chunks:
                print(f"  {chunk.chunk_id}  {chunk.severity:<8} {len(chunk.text):>4} chars  {chunk.title}")
            return 0
        config = get_config()
        if not config.database_url:
            print("Error: DATABASE_URL is not set. Add it to .env or the environment.", file=sys.stderr)
            return 2
        print_report(ingest_policies(config, args.policies, prune=args.prune, max_chunk_chars=args.max_chunk_chars))
    except PolicyValidationError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (VectorStoreError, EmbeddingError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
