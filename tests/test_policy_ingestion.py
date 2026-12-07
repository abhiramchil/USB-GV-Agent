"""Tests for governance policy ingestion (synthetic fictional policies only)."""

import copy
import json
import math
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

import policy_ingestion
from policy_ingestion import (
    DEFAULT_POLICY_PATH,
    PolicyValidationError,
    build_chunks,
    chunk_text,
    ingest_policies,
    load_policies,
    main,
)
from runtime_config import EMBEDDING_DIMENSIONS, get_config
from vector_store import _connect

REQUIRED_CATEGORIES = {
    "APPROVED_PROVIDERS", "CREDENTIALS", "PII", "MODEL_APPROVAL", "PROMPT_INJECTION", "AUDITABILITY",
    "VECTOR_DATABASE_SECURITY", "HUMAN_OVERSIGHT", "THIRD_PARTY_DEPENDENCIES", "AGENT_MCP_PERMISSIONS",
}


def sample_dataset() -> dict:
    """A small valid dataset: one multi-chunk policy and one single-chunk policy."""
    long_clause = " ".join(f"Clause {n} requires a documented control and an accountable owner." for n in range(1, 10))
    return {
        "dataset_name": "Test Policies", "dataset_version": "1.0", "fictional": True,
        "disclaimer": "FICTIONAL test policies, not real policies.",
        "policies": [
            {
                "policy_id": "TEST-AAA-001", "title": "Alpha Policy", "category": "ALPHA", "version": "1.0",
                "severity": "HIGH", "fictional": True, "remediation": "Fix alpha.",
                "policy_text": [
                    "Purpose:\nThis fictional policy protects alpha systems.",
                    f"Requirements:\n1. {long_clause}\n2. {long_clause}",
                    "Exceptions:\nNone without written approval.",
                ],
            },
            {
                "policy_id": "TEST-BBB-002", "title": "Beta Policy", "category": "BETA", "version": "2.1",
                "severity": "LOW", "fictional": True, "remediation": "Fix beta.",
                "policy_text": "A short fictional beta policy that fits in one chunk.",
            },
        ],
    }


def write_dataset(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------ the shipped dataset

def test_shipped_dataset_is_valid_complete_and_labeled_fictional() -> None:
    dataset = load_policies(DEFAULT_POLICY_PATH)
    assert len(dataset.policies) == 10
    assert {policy.category for policy in dataset.policies} == REQUIRED_CATEGORIES
    assert len({policy.policy_id for policy in dataset.policies}) == 10
    assert "NOT actual policies of U.S. Bank" in dataset.disclaimer
    for policy in dataset.policies:
        assert policy.title and policy.version and policy.remediation
        assert policy.severity in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert "fictional" in policy.policy_text.lower()  # each policy labels itself in its own text


def test_shipped_dataset_chunks_are_bounded_and_ids_stable() -> None:
    chunks = build_chunks(load_policies(DEFAULT_POLICY_PATH))
    assert len(chunks) > 10  # longer policies were split
    assert all(len(chunk.text) <= policy_ingestion.DEFAULT_MAX_CHUNK_CHARS for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert build_chunks(load_policies(DEFAULT_POLICY_PATH)) == chunks  # deterministic


# ------------------------------------------------------------------ validation

def test_validation_reports_all_problems_at_once(tmp_path: Path) -> None:
    data = sample_dataset()
    data["policies"][0]["severity"] = "SEVERE"
    data["policies"][0]["version"] = "one"
    data["policies"][1]["policy_id"] = "TEST-AAA-001"  # duplicate
    del data["policies"][1]["remediation"]
    data["policies"][1]["fictional"] = False
    with pytest.raises(PolicyValidationError) as info:
        load_policies(write_dataset(tmp_path / "p.json", data))
    text = "\n".join(info.value.errors)
    for expected in ["severity must be one of", "version must look like", "duplicate policy_id", "remediation", 'must declare "fictional"']:
        assert expected in text


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(fictional=False), 'dataset must declare "fictional"'),
    (lambda d: d.update(disclaimer="These are official policies."), "must state that the policies are fictional"),
    (lambda d: d.update(policies=[]), "non-empty list"),
    (lambda d: d["policies"][0].update(policy_text=[]), "policy_text"),
    (lambda d: d["policies"][0].update(policy_id="bad id"), "policy_id must look like"),
])
def test_validation_rejects_bad_datasets(tmp_path: Path, mutate, message: str) -> None:
    data = sample_dataset()
    mutate(data)
    with pytest.raises(PolicyValidationError, match=re.escape(message)):
        load_policies(write_dataset(tmp_path / "p.json", data))


def test_validation_rejects_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(PolicyValidationError, match="not found"):
        load_policies(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(PolicyValidationError, match="not valid"):
        load_policies(tmp_path / "bad.json")


# ------------------------------------------------------------------ chunking

def test_short_policy_is_one_chunk_and_sections_stay_together() -> None:
    assert chunk_text("Purpose:\nShort text.") == ["Purpose:\nShort text."]
    chunks = chunk_text("Purpose:\n" + "a. " * 90 + "\n\nRequirements:\n1. Do x.\n2. Do y.", max_chars=300)
    assert len(chunks) == 2 and chunks[0].startswith("Purpose:") and chunks[1] == "Requirements:\n1. Do x.\n2. Do y."


def test_oversized_section_splits_between_clauses_and_repeats_heading() -> None:
    clauses = "\n".join(f"{n}. Clause number {n} " + "word " * 20 for n in range(1, 9))
    chunks = chunk_text(f"Requirements:\n{clauses}", max_chars=300)
    assert len(chunks) > 1 and all(len(chunk) <= 300 for chunk in chunks)
    assert all(chunk.startswith("Requirements") for chunk in chunks)
    assert all("(continued)" in chunk for chunk in chunks[1:])
    # no clause is lost or cut
    assert [int(n) for n in re.findall(r"^(\d+)\. Clause", "\n".join(chunks), re.M)] == list(range(1, 9))


def test_heading_is_never_orphaned_and_parts_respect_the_limit() -> None:
    # Regression: a section just over the limit used to leave "Purpose:" alone and overshoot max_chars.
    chunks = chunk_text("Purpose:\n" + "a. " * 100 + "\n\nRequirements:\n1. Do x.\n2. Do y.", max_chars=300)
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all(len(chunk.strip().splitlines()) > 1 for chunk in chunks)  # no chunk is a bare heading
    assert chunks[0].startswith("Purpose:\na.") and all(c.startswith("Purpose") for c in chunks[:-1])
    assert chunks[-1].endswith("Requirements:\n1. Do x.\n2. Do y.")  # the short following section stays whole
    assert "\na.\na." not in "\n".join(chunks)  # sentences of one clause stay on one line


def test_single_long_line_splits_on_sentences_without_cutting_words() -> None:
    text = " ".join(f"Sentence number {n} stands alone." for n in range(30))
    chunks = chunk_text(text, max_chars=200)
    assert len(chunks) > 1
    assert all(chunk.rstrip().endswith(".") for chunk in chunks)
    assert " ".join(" ".join(chunks).split()) == text


def test_chunk_text_rejects_tiny_limits() -> None:
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=10)


def test_chunk_metadata_and_hashes(tmp_path: Path) -> None:
    path = write_dataset(tmp_path / "p.json", sample_dataset())
    base = {c.chunk_id: c for c in build_chunks(load_policies(path), path)}
    first = base["TEST-AAA-001#00"]
    assert first.metadata["fictional"] is True and first.metadata["dataset_version"] == "1.0"
    assert first.metadata["chunk_count"] == len([c for c in base if c.startswith("TEST-AAA-001")])
    assert "Policy TEST-AAA-001: Alpha Policy" in first.embedding_input

    changed = sample_dataset()
    changed["policies"][0]["severity"] = "CRITICAL"
    path2 = write_dataset(tmp_path / "p.json", changed)
    after = {c.chunk_id: c for c in build_chunks(load_policies(path2), path2)}
    assert after["TEST-AAA-001#00"].content_hash != first.content_hash  # stored field changed
    assert after["TEST-AAA-001#00"].embedding_hash == first.embedding_hash  # embedded text did not
    assert after["TEST-BBB-002#00"].content_hash == base["TEST-BBB-002#00"].content_hash  # other policy untouched


def test_ingestion_module_is_independent_of_repository_scanning() -> None:
    code = (
        "import sys, policy_ingestion; "
        "bad = {'ai_detector', 'scanner', 'service', 'repo_loader', 'server', 'ai_classifier'} & set(sys.modules); "
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent / "src", capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


# ------------------------------------------------------------------ command line

def test_cli_dry_run_validates_without_touching_database_or_model(capsys, monkeypatch) -> None:
    monkeypatch.setattr(policy_ingestion, "embed_texts", lambda *a, **k: pytest.fail("model must not be used"))
    monkeypatch.setattr(policy_ingestion, "_connect", lambda *a, **k: pytest.fail("database must not be used"))
    assert main(["--dry-run"]) == 0
    assert "Valid: 10 policies" in capsys.readouterr().out


def test_cli_returns_1_for_invalid_dataset(tmp_path: Path, capsys) -> None:
    data = sample_dataset()
    data["fictional"] = False
    assert main(["--policies", str(write_dataset(tmp_path / "p.json", data)), "--dry-run"]) == 1
    assert "fictional" in capsys.readouterr().err


# ------------------------------------------------------------------ database integration

@pytest.fixture()
def db(tmp_path: Path):
    config = get_config()
    table = f"test_policies_{uuid.uuid4().hex[:10]}"
    try:
        connection = _connect(config)
    except Exception:
        pytest.skip("PostgreSQL is not reachable")
    connection.autocommit = True
    path = tmp_path / "policies.json"
    yield config, table, connection, path
    connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.close()


class EmbedSpy:
    """Counts texts sent to the embedding model while still producing real embeddings."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.calls: list[int] = []
        real = policy_ingestion.embed_texts

        def spy(texts, *args, **kwargs):
            self.calls.append(len(texts))
            return real(texts, *args, **kwargs)

        monkeypatch.setattr(policy_ingestion, "embed_texts", spy)

    @property
    def texts(self) -> int:
        return sum(self.calls)


def rows(connection, table: str) -> dict[str, dict]:
    cursor = connection.execute(
        f"""SELECT chunk_id, policy_id, severity, policy_text, embedding::text, content_hash, created_at, updated_at,
                   vector_dims(embedding), vector_norm(embedding), embedding_model, metadata FROM {table}"""
    )
    keys = ["chunk_id", "policy_id", "severity", "text", "vector", "hash", "created", "updated", "dims", "norm", "model", "metadata"]
    return {row[0]: dict(zip(keys, row)) for row in cursor.fetchall()}


def test_first_ingestion_stores_text_metadata_and_384_dim_normalized_vectors(db, monkeypatch) -> None:
    config, table, connection, path = db
    write_dataset(path, sample_dataset())
    expected = build_chunks(load_policies(path), path)
    report = ingest_policies(config, path, table)
    assert report.inserted == len(expected) and report.chunks == len(expected) and report.policies == 2

    stored = rows(connection, table)
    assert set(stored) == {chunk.chunk_id for chunk in expected}
    for chunk in expected:
        row = stored[chunk.chunk_id]
        assert row["text"] == chunk.text and row["severity"] == chunk.severity and row["hash"] == chunk.content_hash
        assert row["dims"] == EMBEDDING_DIMENSIONS and math.isclose(row["norm"], 1.0, abs_tol=1e-3)
        assert row["model"] == "all-MiniLM-L6-v2"
        assert row["metadata"]["fictional"] is True and row["metadata"]["dataset_name"] == "Test Policies"
        assert row["metadata"]["embedding_hash"] == chunk.embedding_hash
        assert row["created"] is not None and row["updated"] is not None

    index = connection.execute("SELECT indexdef FROM pg_indexes WHERE tablename = %s AND indexname LIKE %s", (table, "%embedding_idx")).fetchone()[0]
    assert "hnsw" in index and "vector_cosine_ops" in index


def test_reingesting_unchanged_policies_does_not_embed_or_duplicate(db, monkeypatch) -> None:
    config, table, connection, path = db
    write_dataset(path, sample_dataset())
    ingest_policies(config, path, table)
    before = rows(connection, table)

    spy = EmbedSpy(monkeypatch)
    report = ingest_policies(config, path, table)
    after = rows(connection, table)
    assert spy.calls == [] and report.embedded_texts == 0
    assert report.unchanged == len(before) and report.inserted == report.re_embedded == report.metadata_updated == 0
    assert after == before  # identical rows, including timestamps (nothing was written)


def test_metadata_only_change_updates_row_but_reuses_vector(db, monkeypatch) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    write_dataset(path, data)
    ingest_policies(config, path, table)
    before = rows(connection, table)

    data["policies"][1]["severity"] = "CRITICAL"
    data["policies"][1]["version"] = "2.2"
    write_dataset(path, data)
    spy = EmbedSpy(monkeypatch)
    report = ingest_policies(config, path, table)
    after = rows(connection, table)

    assert spy.calls == [] and report.metadata_updated == 1 and report.unchanged == len(before) - 1
    row_before, row_after = before["TEST-BBB-002#00"], after["TEST-BBB-002#00"]
    assert row_after["severity"] == "CRITICAL"
    assert row_after["vector"] == row_before["vector"]  # vector reused, not recomputed
    assert row_after["created"] == row_before["created"] and row_after["updated"] > row_before["updated"]
    assert after["TEST-AAA-001#00"] == before["TEST-AAA-001#00"]  # untouched policy unchanged


def test_changed_text_is_re_embedded_in_place_without_duplicates(db, monkeypatch) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    write_dataset(path, data)
    ingest_policies(config, path, table)
    before = rows(connection, table)

    data["policies"][1]["policy_text"] = "A different fictional beta policy about entirely other controls."
    write_dataset(path, data)
    spy = EmbedSpy(monkeypatch)
    report = ingest_policies(config, path, table)
    after = rows(connection, table)

    assert spy.texts == 1 and report.re_embedded == 1 and report.inserted == 0
    assert after["TEST-BBB-002#00"]["text"].startswith("A different fictional")
    assert after["TEST-BBB-002#00"]["vector"] != before["TEST-BBB-002#00"]["vector"]
    assert len(after) == len(before)
    assert after["TEST-AAA-001#00"] == before["TEST-AAA-001#00"]


def test_shorter_policy_removes_obsolete_chunks(db) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    write_dataset(path, data)
    ingest_policies(config, path, table, max_chunk_chars=300)  # small limit forces several chunks
    alpha_chunks = [c for c in rows(connection, table) if c.startswith("TEST-AAA-001")]
    assert len(alpha_chunks) >= 3

    data["policies"][0]["policy_text"] = ["Purpose:\nThis fictional policy is now very short."]
    write_dataset(path, data)
    report = ingest_policies(config, path, table, max_chunk_chars=300)
    remaining = [c for c in rows(connection, table) if c.startswith("TEST-AAA-001")]
    assert remaining == ["TEST-AAA-001#00"]
    assert report.deleted_chunks == len(alpha_chunks) - 1


def test_prune_is_required_to_remove_policies_missing_from_dataset(db) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    write_dataset(path, data)
    ingest_policies(config, path, table)
    total = len(rows(connection, table))

    data["policies"] = data["policies"][:1]
    write_dataset(path, data)
    ingest_policies(config, path, table)
    assert len(rows(connection, table)) == total  # default is non-destructive

    report = ingest_policies(config, path, table, prune=True)
    assert report.pruned_policies == 1
    assert {row["policy_id"] for row in rows(connection, table).values()} == {"TEST-AAA-001"}


def test_failed_embedding_rolls_back_and_leaves_existing_rows_intact(db, monkeypatch) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    write_dataset(path, data)
    ingest_policies(config, path, table)
    before = rows(connection, table)

    data["policies"][1]["policy_text"] = "Changed text that needs a new embedding."
    data["policies"][0]["severity"] = "CRITICAL"  # would be a metadata update in the same run
    write_dataset(path, data)
    monkeypatch.setattr(policy_ingestion, "embed_texts", lambda *a, **k: (_ for _ in ()).throw(policy_ingestion.EmbeddingError("boom")))
    with pytest.raises(policy_ingestion.EmbeddingError):
        ingest_policies(config, path, table)
    assert rows(connection, table) == before


def test_database_rejects_invalid_severity(db) -> None:
    config, table, connection, path = db
    write_dataset(path, sample_dataset())
    ingest_policies(config, path, table)
    import psycopg
    with pytest.raises(psycopg.errors.CheckViolation):
        connection.execute(f"UPDATE {table} SET severity = 'SEVERE'")


def test_invalid_dataset_fails_before_any_database_work(db) -> None:
    config, table, connection, path = db
    data = sample_dataset()
    data["fictional"] = False
    write_dataset(path, data)
    with pytest.raises(PolicyValidationError):
        ingest_policies(config, path, table)
    assert connection.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None  # table never created
