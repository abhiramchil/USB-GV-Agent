"""Semantic retrieval of governance policy chunks for an indexed AI finding.

Given a finding that is already stored in PostgreSQL with its embedding, this module finds the most
relevant policy chunks in ``governance_policies`` using pgvector cosine distance (``<=>``) and converts
it to cosine similarity (``1 - distance``).

* Stored embeddings are reused. The finding's vector never leaves the database on the stored-finding
  path, and nothing is re-embedded at retrieval time.
* Retrieval is scoped to one scan: a finding is addressed by ``(finding_id, scan_id)`` and is invisible
  to any other scan, including earlier scans of the same repository.
* Results are diversified so several chunks of one policy do not crowd out other relevant policies.
* Similarity measures topical relevance only. It is NOT a compliance verdict or a violation probability.
  No similarity threshold is applied unless the caller asks for one (``min_similarity``).

Retrieval is independent of the scanner and of the LLM. Context assembly lives in ``context_augmentation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import vector_store
from policy_ingestion import POLICY_TABLE
from runtime_config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, RuntimeConfig
from vector_store import VectorStoreError, _check_table_name, _connect, check_scan_id, vector_literal

DEFAULT_TOP_K = 3
MAX_TOP_K = 20
MAX_CHUNKS_PER_POLICY_LIMIT = 10
DEFAULT_MAX_CHUNKS_PER_POLICY = 1  # one chunk per policy: top-K means K distinct policies
MIN_CANDIDATE_POOL = 50
MAX_CANDIDATE_POOL = 500

SCORE_SEMANTICS = (
    "similarity is the cosine similarity between the finding embedding and the policy chunk embedding. "
    "It indicates topical relevance for retrieval only. It is not a compliance verdict, a violation "
    "probability or a severity."
)


class RetrievalError(RuntimeError):
    """Base class for retrieval failures."""


class FindingNotFoundError(RetrievalError):
    """The finding does not exist in the requested scan (or the scan does not exist)."""


class InvalidRetrievalRequest(ValueError):
    """A retrieval parameter is out of range."""


class InvalidEmbeddingError(InvalidRetrievalRequest):
    """A supplied query embedding has the wrong shape."""


@dataclass(frozen=True)
class StoredFinding:
    """A finding as stored in PostgreSQL (the evidence and metadata, not the vector)."""

    finding_id: int
    scan_id: str | None
    repository: str
    file_path: str
    line_number: int | None
    category: str
    detected_technology: str
    evidence: str
    explanation: str
    metadata: dict[str, Any]
    embedding_model: str | None
    has_embedding: bool


@dataclass(frozen=True)
class PolicyMatch:
    rank: int
    policy_id: str
    chunk_id: str
    chunk_index: int
    title: str
    category: str
    version: str
    severity: str
    policy_text: str
    remediation: str
    metadata: dict[str, Any]
    similarity: float  # cosine similarity, 1 - cosine distance
    distance: float  # pgvector cosine distance (<=>)
    rank_in_policy: int  # 1 = the best-scoring chunk of this policy among the candidates

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RetrievalResult:
    finding_id: int | None
    scan_id: str | None
    k: int
    max_chunks_per_policy: int
    min_similarity: float | None
    embedding_model: str | None
    candidates_considered: int = 0
    matches: list[PolicyMatch] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)
    finding: StoredFinding | None = field(default=None, repr=False)

    def warn(self, code: str, message: str) -> None:
        self.warnings.append({"code": code, "message": message})

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "scan_id": self.scan_id,
            "k": self.k,
            "max_chunks_per_policy": self.max_chunks_per_policy,
            "min_similarity": self.min_similarity,
            "embedding_model": self.embedding_model,
            "similarity_metric": "cosine (1 - pgvector <=> distance)",
            "score_semantics": SCORE_SEMANTICS,
            "candidates_considered": self.candidates_considered,
            "matches": [match.to_dict() for match in self.matches],
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- validation and selection

def validate_request(k: int, max_chunks_per_policy: int, min_similarity: float | None) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_TOP_K:
        raise InvalidRetrievalRequest(f"k must be an integer from 1 to {MAX_TOP_K}.")
    if (
        isinstance(max_chunks_per_policy, bool)
        or not isinstance(max_chunks_per_policy, int)
        or not 1 <= max_chunks_per_policy <= MAX_CHUNKS_PER_POLICY_LIMIT
    ):
        raise InvalidRetrievalRequest(f"max_chunks_per_policy must be an integer from 1 to {MAX_CHUNKS_PER_POLICY_LIMIT}.")
    if min_similarity is not None and (
        isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)) or not -1.0 <= min_similarity <= 1.0
    ):
        raise InvalidRetrievalRequest("min_similarity must be a number from -1 to 1, or omitted.")


def select_diverse(candidates: list[PolicyMatch], k: int, max_chunks_per_policy: int) -> list[PolicyMatch]:
    """Greedy diversity: walk candidates best-first and keep at most ``max_chunks_per_policy`` per policy.

    Candidates must already be ordered by descending similarity. With the default of one chunk per
    policy, the result is the best chunk of each of the K most similar *policies*. Ranks are reassigned.
    """
    taken: dict[str, int] = {}
    selected: list[PolicyMatch] = []
    for candidate in candidates:
        if taken.get(candidate.policy_id, 0) >= max_chunks_per_policy:
            continue
        taken[candidate.policy_id] = taken.get(candidate.policy_id, 0) + 1
        selected.append(PolicyMatch(**{**candidate.__dict__, "rank": len(selected) + 1, "rank_in_policy": taken[candidate.policy_id]}))
        if len(selected) == k:
            break
    return selected


def _pool_size(k: int, max_chunks_per_policy: int) -> int:
    return min(MAX_CANDIDATE_POOL, max(MIN_CANDIDATE_POOL, k * max_chunks_per_policy * 10))


def _tables(findings_table: str | None, policy_table: str | None) -> tuple[str, str]:
    # Resolved at call time so tests can point at throwaway tables.
    return _check_table_name(findings_table or vector_store.TABLE_NAME), _check_table_name(policy_table or POLICY_TABLE)


# --------------------------------------------------------------------------- database access

def _table_exists(cursor: Any, table: str) -> bool:
    cursor.execute("SELECT to_regclass(%s) IS NOT NULL", (table,))
    return bool(cursor.fetchone()[0])


def _policy_models(cursor: Any, policy_table: str) -> dict[str, int] | None:
    """Embedding models present in the policy table with chunk counts, or None if the table is missing."""
    if not _table_exists(cursor, policy_table):
        return None
    cursor.execute(f"SELECT embedding_model, count(*) FROM {policy_table} GROUP BY 1")
    return {row[0]: row[1] for row in cursor.fetchall()}


def _load_finding(cursor: Any, finding_id: int, scan_id: str, findings_table: str) -> StoredFinding:
    cursor.execute(
        f"""
        SELECT id, scan_id, repository, file_path, line_number, category, detected_technology,
               evidence, explanation, metadata, embedding_model, embedding IS NOT NULL
        FROM {findings_table} WHERE id = %s AND scan_id = %s
        """,
        (finding_id, scan_id),
    )
    row = cursor.fetchone()
    if row is None:
        raise FindingNotFoundError(f"Finding {finding_id} was not found in scan {scan_id}.")
    return StoredFinding(*row[:10], embedding_model=row[10], has_embedding=bool(row[11]))


def _candidate_sql(policy_table: str, query_vector: str, extra_from: str, extra_where: str) -> str:
    return f"""
        SELECT p.policy_id, p.chunk_id, p.chunk_index, p.title, p.category, p.version, p.severity,
               p.policy_text, p.remediation, p.metadata,
               1 - (p.embedding <=> {query_vector}) AS similarity,
               p.embedding <=> {query_vector} AS distance
        FROM {policy_table} p {extra_from}
        WHERE {extra_where}
        ORDER BY p.embedding <=> {query_vector}, p.chunk_id
        LIMIT %(pool)s
    """


def _to_candidates(rows: list[tuple[Any, ...]], min_similarity: float | None) -> list[PolicyMatch]:
    candidates = []
    for row in rows:
        similarity = float(row[10])
        if min_similarity is not None and similarity < min_similarity:
            continue
        candidates.append(
            PolicyMatch(
                rank=0, policy_id=row[0], chunk_id=row[1], chunk_index=row[2], title=row[3], category=row[4],
                version=row[5], severity=row[6], policy_text=row[7], remediation=row[8], metadata=row[9],
                similarity=similarity, distance=float(row[11]), rank_in_policy=0,
            )
        )
    return candidates


def _finish(result: RetrievalResult, candidates: list[PolicyMatch], policies: int) -> RetrievalResult:
    result.candidates_considered = len(candidates)
    result.matches = select_diverse(candidates, result.k, result.max_chunks_per_policy)
    if len(result.matches) < result.k:
        result.warn(
            "FEWER_THAN_K",
            f"Returned {len(result.matches)} of {result.k} requested matches "
            f"({policies} policy chunks stored; diversity limit {result.max_chunks_per_policy} per policy"
            + (f"; similarity floor {result.min_similarity}" if result.min_similarity is not None else "")
            + ").",
        )
    return result


def _retrieve_stored(
    cursor: Any, finding: StoredFinding, k: int, max_chunks: int, min_similarity: float | None,
    findings_table: str, policy_table: str,
) -> RetrievalResult:
    result = RetrievalResult(
        finding_id=finding.finding_id, scan_id=finding.scan_id, k=k, max_chunks_per_policy=max_chunks,
        min_similarity=min_similarity, embedding_model=finding.embedding_model, finding=finding,
    )
    if not finding.has_embedding:
        result.warn("MISSING_EMBEDDING", "This finding has no stored embedding, so it cannot be matched. Re-index the scan.")
        return result
    if not finding.embedding_model:
        result.warn("UNKNOWN_EMBEDDING_MODEL", "The finding's embedding model is not recorded, so compatibility with the policy vectors cannot be verified.")
        return result

    models = _policy_models(cursor, policy_table)
    if not models or sum(models.values()) == 0:
        result.warn("NO_POLICIES", "No governance policies are stored. Run: python src/policy_ingestion.py")
        return result
    if finding.embedding_model not in models:
        result.warn(
            "INCOMPATIBLE_MODEL",
            f"The finding was embedded with {finding.embedding_model}, but stored policies use "
            f"{', '.join(sorted(models))}. Vectors from different models are not comparable, so nothing was retrieved. "
            "Re-ingest the policies or re-index the scan with the same model.",
        )
        return result

    # The finding's vector is read inside SQL and never sent to Python. The model equality in the
    # WHERE clause guarantees only compatible vectors are compared.
    sql = _candidate_sql(
        policy_table, "f.embedding", f"JOIN {findings_table} f ON f.id = %(fid)s AND f.scan_id = %(sid)s",
        "f.embedding IS NOT NULL AND p.embedding_model = f.embedding_model",
    )
    cursor.execute(sql, {"fid": finding.finding_id, "sid": finding.scan_id, "pool": _pool_size(k, max_chunks)})
    return _finish(result, _to_candidates(cursor.fetchall(), min_similarity), models[finding.embedding_model])


# --------------------------------------------------------------------------- public API

def retrieve_for_finding(
    config: RuntimeConfig,
    finding_id: int,
    scan_id: str,
    k: int = DEFAULT_TOP_K,
    max_chunks_per_policy: int = DEFAULT_MAX_CHUNKS_PER_POLICY,
    min_similarity: float | None = None,
    findings_table: str | None = None,
    policy_table: str | None = None,
) -> RetrievalResult:
    """Retrieve policy chunks for one stored finding, using its stored embedding.

    Raises FindingNotFoundError if the finding is not part of ``scan_id``. Missing embeddings, an empty
    policy table and incompatible embedding models do not raise: they return no matches plus a warning.
    """
    validate_request(k, max_chunks_per_policy, min_similarity)
    scan_id = check_scan_id(scan_id)
    findings_table, policy_table = _tables(findings_table, policy_table)
    try:
        with _connect(config) as connection, connection.cursor() as cursor:
            finding = _load_finding(cursor, finding_id, scan_id, findings_table)
            return _retrieve_stored(cursor, finding, k, max_chunks_per_policy, min_similarity, findings_table, policy_table)
    except (RetrievalError, VectorStoreError):
        raise
    except Exception as error:
        raise VectorStoreError(f"Policy retrieval failed: {type(error).__name__}: {error}") from error


def retrieve_for_scan(
    config: RuntimeConfig,
    scan_id: str,
    k: int = DEFAULT_TOP_K,
    max_chunks_per_policy: int = DEFAULT_MAX_CHUNKS_PER_POLICY,
    min_similarity: float | None = None,
    findings_table: str | None = None,
    policy_table: str | None = None,
) -> list[RetrievalResult]:
    """Retrieve policies for every finding of one scan, over a single connection, in finding-id order."""
    validate_request(k, max_chunks_per_policy, min_similarity)
    scan_id = check_scan_id(scan_id)
    findings_table, policy_table = _tables(findings_table, policy_table)
    try:
        with _connect(config) as connection, connection.cursor() as cursor:
            cursor.execute(f"SELECT id FROM {findings_table} WHERE scan_id = %s ORDER BY id", (scan_id,))
            finding_ids = [row[0] for row in cursor.fetchall()]
            if not finding_ids:
                raise FindingNotFoundError(f"No findings were found for scan {scan_id}.")
            results = []
            for finding_id in finding_ids:
                finding = _load_finding(cursor, finding_id, scan_id, findings_table)
                results.append(_retrieve_stored(cursor, finding, k, max_chunks_per_policy, min_similarity, findings_table, policy_table))
            return results
    except (RetrievalError, VectorStoreError):
        raise
    except Exception as error:
        raise VectorStoreError(f"Policy retrieval failed: {type(error).__name__}: {error}") from error


def retrieve_for_embedding(
    config: RuntimeConfig,
    embedding: list[float],
    k: int = DEFAULT_TOP_K,
    max_chunks_per_policy: int = DEFAULT_MAX_CHUNKS_PER_POLICY,
    min_similarity: float | None = None,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    policy_table: str | None = None,
) -> RetrievalResult:
    """Retrieve policy chunks for a caller-supplied query embedding (it must already be embedded with ``embedding_model``)."""
    validate_request(k, max_chunks_per_policy, min_similarity)
    if not isinstance(embedding, (list, tuple)) or len(embedding) != EMBEDDING_DIMENSIONS:
        size = len(embedding) if isinstance(embedding, (list, tuple)) else type(embedding).__name__
        raise InvalidEmbeddingError(f"Expected a {EMBEDDING_DIMENSIONS}-dimensional embedding, got {size}.")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and value == value for value in embedding):
        raise InvalidEmbeddingError("Embedding must contain only finite numbers.")
    _, policy_table = _tables(None, policy_table)
    result = RetrievalResult(
        finding_id=None, scan_id=None, k=k, max_chunks_per_policy=max_chunks_per_policy,
        min_similarity=min_similarity, embedding_model=embedding_model,
    )
    try:
        with _connect(config) as connection, connection.cursor() as cursor:
            models = _policy_models(cursor, policy_table)
            if not models or sum(models.values()) == 0:
                result.warn("NO_POLICIES", "No governance policies are stored. Run: python src/policy_ingestion.py")
                return result
            if embedding_model not in models:
                result.warn("INCOMPATIBLE_MODEL", f"Query model {embedding_model} does not match stored policy models {', '.join(sorted(models))}.")
                return result
            sql = _candidate_sql(policy_table, "%(q)s::vector", "", "p.embedding_model = %(model)s")
            cursor.execute(sql, {"q": vector_literal(list(embedding)), "model": embedding_model, "pool": _pool_size(k, max_chunks_per_policy)})
            return _finish(result, _to_candidates(cursor.fetchall(), min_similarity), models[embedding_model])
    except (RetrievalError, VectorStoreError):
        raise
    except Exception as error:
        raise VectorStoreError(f"Policy retrieval failed: {type(error).__name__}: {error}") from error
