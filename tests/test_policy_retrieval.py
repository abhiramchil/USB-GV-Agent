"""Tests for policy retrieval, context augmentation, scan scoping and the retrieval API (synthetic data only)."""

from http.server import ThreadingHTTPServer
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

import embeddings
import policy_ingestion
import policy_retrieval
import service
import vector_store
from context_augmentation import CONTEXT_SCHEMA_VERSION, build_context, citation_for
from embeddings import embed_findings
from models import AIFinding, RepositoryAIProfile
from policy_ingestion import DEFAULT_POLICY_PATH, ensure_policy_schema, ingest_policies
from policy_retrieval import (
    FindingNotFoundError, InvalidEmbeddingError, InvalidRetrievalRequest, PolicyMatch, RetrievalResult,
    StoredFinding, _pool_size, retrieve_for_embedding, retrieve_for_finding, retrieve_for_scan, select_diverse,
    validate_request,
)
from runtime_config import EMBEDDING_DIMENSIONS, get_config
from server import ScannerRequestHandler
from vector_store import _connect, index_profile_with_ids, new_scan_id

ROOT = Path(__file__).resolve().parent.parent


def match(policy_id: str, chunk: int, similarity: float) -> PolicyMatch:
    return PolicyMatch(
        rank=0, policy_id=policy_id, chunk_id=f"{policy_id}#{chunk:02d}", chunk_index=chunk, title=f"Title {policy_id}",
        category="CAT", version="1.0", severity="HIGH", policy_text="text", remediation="fix",
        metadata={"source_file": "data/x.json", "fictional": True, "sections": ["Requirements"]},
        similarity=similarity, distance=1 - similarity, rank_in_policy=0,
    )


def finding(evidence: str, category: str = "MODEL_PROVIDER", tech: str = "OpenAI", line: int = 3) -> AIFinding:
    return AIFinding(
        file_path="app/llm.py", line_number=line, category=category, detected_technology=tech, evidence=evidence,
        explanation="Synthetic finding.", classifier_confidence=0.81, classifier_status="REAL_AI_USAGE",
        confidence_tier="HIGH_CONFIDENCE", trigger_rule="synthetic rule",
    )


FINDINGS = [
    finding("OPENAI_API_KEY = 'sk-demo-1234567890'", "AI_CONFIGURATION", "AI configuration", 7),
    finding("collection.add(documents=customer_emails, ids=ids)", "VECTOR_DATABASE", "Vector database", 33),
    finding("agent = Agent(tools=[send_email, delete_record, transfer_funds], auto_approve=True)", "AI_AGENT", "AI agent framework", 21),
]


# ------------------------------------------------------------------ unit tests (no database)

@pytest.mark.parametrize("k, per, floor", [(0, 1, None), (21, 1, None), (True, 1, None), ("3", 1, None), (3, 0, None), (3, 11, None), (3, 1, 2.0), (3, 1, "x")])
def test_validate_request_rejects_bad_values(k, per, floor) -> None:
    with pytest.raises(InvalidRetrievalRequest):
        validate_request(k, per, floor)


def test_validate_request_accepts_defaults_and_bounds() -> None:
    validate_request(3, 1, None)
    validate_request(20, 10, -1.0)
    validate_request(1, 1, 1)


def test_select_diverse_keeps_one_chunk_per_policy_by_default() -> None:
    ordered = [match("A", 0, .9), match("A", 1, .85), match("A", 2, .8), match("B", 0, .7), match("C", 0, .6), match("D", 0, .5)]
    result = select_diverse(ordered, k=3, max_chunks_per_policy=1)
    assert [m.chunk_id for m in result] == ["A#00", "B#00", "C#00"]
    assert [m.rank for m in result] == [1, 2, 3]
    assert [m.similarity for m in result] == sorted([m.similarity for m in result], reverse=True)


def test_select_diverse_allows_a_configurable_number_of_chunks_per_policy() -> None:
    ordered = [match("A", 0, .9), match("A", 1, .85), match("A", 2, .8), match("B", 0, .7)]
    result = select_diverse(ordered, k=3, max_chunks_per_policy=2)
    assert [m.chunk_id for m in result] == ["A#00", "A#01", "B#00"]
    assert [m.rank_in_policy for m in result] == [1, 2, 1]


def test_select_diverse_without_a_limit_is_plain_top_k_and_handles_short_input() -> None:
    ordered = [match("A", 0, .9), match("A", 1, .8)]
    assert [m.chunk_id for m in select_diverse(ordered, 5, 10)] == ["A#00", "A#01"]
    assert select_diverse([], 3, 1) == []


def test_pool_size_has_floor_and_cap() -> None:
    assert _pool_size(3, 1) == 50 and _pool_size(20, 10) == 500


def test_build_context_is_json_serializable_and_preserves_citations() -> None:
    stored = StoredFinding(
        finding_id=7, scan_id="a" * 32, repository="https://example.test/r", file_path="app/llm.py", line_number=3,
        category="MODEL_PROVIDER", detected_technology="OpenAI", evidence="from openai import OpenAI",
        explanation="Repository imports the OpenAI platform.",
        metadata={"classifier_confidence": 0.81, "confidence_tier": "LOW_CONFIDENCE", "requires_manual_verification": True,
                  "classifier_status": "UNCERTAIN", "trigger_rule": "rule"},
        embedding_model="all-MiniLM-L6-v2", has_embedding=True,
    )
    result = RetrievalResult(finding_id=7, scan_id="a" * 32, k=3, max_chunks_per_policy=1, min_similarity=None,
                             embedding_model="all-MiniLM-L6-v2", candidates_considered=12, finding=stored)
    result.matches = select_diverse([match("DEMO-PROV-001", 1, .55), match("DEMO-CRED-002", 0, .5)], 3, 1)
    context = json.loads(json.dumps(build_context(stored, result)))  # round-trips through JSON

    assert context["schema_version"] == CONTEXT_SCHEMA_VERSION
    assert context["finding"]["evidence"] == "from openai import OpenAI" and context["finding"]["line_number"] == 3
    assert context["detection"] == {
        "classifier_confidence": 0.81, "classifier_status": "UNCERTAIN", "confidence_tier": "LOW_CONFIDENCE",
        "requires_manual_verification": True, "trigger_rule": "rule",
    }
    assert context["citations"] == ["DEMO-PROV-001 v1.0 [DEMO-PROV-001#01]", "DEMO-CRED-002 v1.0 [DEMO-CRED-002#00]"]
    first = context["policies"][0]
    assert first["citation"] == citation_for(result.matches[0]) and first["chunk_id"] == "DEMO-PROV-001#01"
    assert first["source"]["source_file"] == "data/x.json" and first["source"]["fictional"] is True
    assert first["similarity"] == .55 and first["remediation"] == "fix"
    assert "not a compliance verdict" in context["retrieval"]["score_semantics"]


def test_build_context_with_no_matches_keeps_warnings() -> None:
    stored = StoredFinding(1, "a" * 32, "r", "f.py", None, "RAG", "RAG", "e", "x", {}, None, False)
    result = RetrievalResult(1, "a" * 32, 3, 1, None, None, finding=stored)
    result.warn("MISSING_EMBEDDING", "none")
    context = build_context(stored, result)
    assert context["policies"] == [] and context["citations"] == []
    assert context["retrieval"]["warnings"][0]["code"] == "MISSING_EMBEDDING"
    assert context["detection"]["requires_manual_verification"] is False


def test_retrieval_does_not_import_scanner_or_llm_modules() -> None:
    code = (
        "import sys, policy_retrieval, context_augmentation; "
        "bad = {'ai_detector', 'scanner', 'service', 'repo_loader', 'server', 'ai_classifier', 'anthropic'} & set(sys.modules); "
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_frontend_script_has_policy_panel_and_valid_syntax(tmp_path: Path) -> None:
    html = (ROOT / "src" / "web" / "index.html").read_text()
    assert "Related policies" in html and "/policies?k=3" in html
    assert "not a compliance verdict" in html
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    (tmp_path / "page.js").write_text(script)
    assert subprocess.run([node, "--check", str(tmp_path / "page.js")], capture_output=True).returncode == 0


# ------------------------------------------------------------------ database integration

def _connect_or_skip():
    config = get_config()
    try:
        _connect(config).close()
    except Exception:
        pytest.skip("PostgreSQL is not reachable")
    return config


@pytest.fixture(scope="module")
def world():
    """Throwaway policy and findings tables: real dataset ingested, two scans of the same repository, one legacy row."""
    config = _connect_or_skip()
    suffix = uuid.uuid4().hex[:10]
    policy_table, findings_table = f"test_policies_{suffix}", f"test_findings_{suffix}"
    ingest_policies(config, DEFAULT_POLICY_PATH, policy_table)

    profile = RepositoryAIProfile(repository="https://example.test/same-repo", uses_ai=True, findings=FINDINGS)
    vectors = embed_findings(FINDINGS)
    scan_a = index_profile_with_ids(profile, vectors, config, findings_table)
    scan_b = index_profile_with_ids(profile, vectors, config, findings_table)  # same repository, same findings, new scan
    with _connect(config) as connection:
        legacy_id = connection.execute(
            f"""INSERT INTO {findings_table} (repository, file_path, category, detected_technology, evidence, explanation,
                metadata, embedding, embedding_model, scan_id)
                SELECT repository, file_path, category, detected_technology, evidence, explanation, metadata, embedding,
                       embedding_model, NULL FROM {findings_table} WHERE id = %s RETURNING id""",
            (scan_a.finding_ids[0],),
        ).fetchone()[0]
    yield {"config": config, "policy_table": policy_table, "findings_table": findings_table, "a": scan_a, "b": scan_b, "legacy_id": legacy_id}
    with _connect(config) as connection:
        connection.execute(f"DROP TABLE IF EXISTS {policy_table}")
        connection.execute(f"DROP TABLE IF EXISTS {findings_table}")


def retrieve(world, finding_id=None, scan="a", **kwargs):
    scan_result = world[scan]
    return retrieve_for_finding(
        world["config"], finding_id if finding_id is not None else scan_result.finding_ids[0], scan_result.scan_id,
        findings_table=world["findings_table"], policy_table=world["policy_table"], **kwargs,
    )


def vector_of(world, table: str, where: str, args: tuple) -> list[float]:
    with _connect(world["config"]) as connection:
        text = connection.execute(f"SELECT embedding::text FROM {table} WHERE {where}", args).fetchone()[0]
    return [float(value) for value in text.strip("[]").split(",")]


def test_index_returns_ids_in_order_with_a_scan_id(world) -> None:
    assert len(world["a"].finding_ids) == 3 and re.fullmatch(r"[0-9a-f]{32}", world["a"].scan_id)
    assert world["a"].scan_id != world["b"].scan_id
    with _connect(world["config"]) as connection:
        evidence = [connection.execute(f"SELECT evidence FROM {world['findings_table']} WHERE id = %s", (i,)).fetchone()[0] for i in world["a"].finding_ids]
    assert evidence == [f.evidence for f in FINDINGS]


def test_default_is_top_3_distinct_policies_sorted_by_similarity(world) -> None:
    result = retrieve(world)
    assert result.k == 3 and len(result.matches) == 3
    assert len({m.policy_id for m in result.matches}) == 3
    sims = [m.similarity for m in result.matches]
    assert sims == sorted(sims, reverse=True) and [m.rank for m in result.matches] == [1, 2, 3]
    top = result.matches[0]
    for field in ("policy_id", "chunk_id", "title", "policy_text", "remediation", "severity", "metadata", "similarity"):
        assert getattr(top, field) not in (None, "")
    assert top.metadata["fictional"] is True and top.metadata["source_file"] == "data/governance_policies.json"
    assert result.candidates_considered == 30  # whole 30-chunk table fits in the candidate pool


def test_similarity_is_one_minus_cosine_distance_and_matches_an_independent_computation(world) -> None:
    result = retrieve(world, k=5)
    finding_vector = vector_of(world, world["findings_table"], "id = %s", (world["a"].finding_ids[0],))
    for m in result.matches:
        assert math.isclose(m.similarity, 1 - m.distance, abs_tol=1e-9)
        policy_vector = vector_of(world, world["policy_table"], "chunk_id = %s", (m.chunk_id,))
        dot = sum(a * b for a, b in zip(finding_vector, policy_vector))
        norm = math.sqrt(sum(a * a for a in finding_vector)) * math.sqrt(sum(b * b for b in policy_vector))
        assert math.isclose(m.similarity, dot / norm, abs_tol=1e-5)  # cosine similarity computed in Python


def test_stored_embeddings_are_reused_nothing_is_re_embedded(world, monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("retrieval must not generate embeddings")
    monkeypatch.setattr(embeddings, "embed_texts", forbidden)
    monkeypatch.setattr(policy_ingestion, "embed_texts", forbidden)
    monkeypatch.setattr(embeddings, "get_embedding_model", forbidden)
    assert len(retrieve(world).matches) == 3


def test_k_is_configurable(world) -> None:
    assert len(retrieve(world, k=1).matches) == 1 and len(retrieve(world, k=5).matches) == 5
    with pytest.raises(InvalidRetrievalRequest):
        retrieve(world, k=0)


def test_diversity_prevents_one_policy_crowding_the_top_results(world) -> None:
    crowded = None
    for finding_id in world["a"].finding_ids:
        raw = retrieve(world, finding_id, k=3, max_chunks_per_policy=10)  # plain top-3 chunks
        if len({m.policy_id for m in raw.matches}) < 3:
            crowded = (finding_id, raw)
            break
    assert crowded, "expected at least one synthetic finding whose raw top-3 chunks repeat a policy"
    finding_id, raw = crowded
    diverse = retrieve(world, finding_id, k=3)
    assert len({m.policy_id for m in diverse.matches}) == 3
    assert diverse.matches[0].chunk_id == raw.matches[0].chunk_id  # the best match is unchanged
    assert diverse.matches[0].similarity == raw.matches[0].similarity


def test_scoped_to_the_requested_scan(world) -> None:
    a_first, b_first = world["a"].finding_ids[0], world["b"].finding_ids[0]
    assert retrieve(world, a_first, scan="a").finding_id == a_first
    with pytest.raises(FindingNotFoundError):
        retrieve_for_finding(world["config"], b_first, world["a"].scan_id, findings_table=world["findings_table"], policy_table=world["policy_table"])
    with pytest.raises(FindingNotFoundError):
        retrieve_for_finding(world["config"], a_first, new_scan_id(), findings_table=world["findings_table"], policy_table=world["policy_table"])


def test_scan_level_retrieval_only_covers_that_scan(world) -> None:
    results = retrieve_for_scan(world["config"], world["a"].scan_id, findings_table=world["findings_table"], policy_table=world["policy_table"])
    assert [r.finding_id for r in results] == world["a"].finding_ids  # no scan B findings, no legacy row
    assert world["legacy_id"] not in [r.finding_id for r in results]
    assert all(r.scan_id == world["a"].scan_id and len(r.matches) == 3 for r in results)
    with pytest.raises(FindingNotFoundError):
        retrieve_for_scan(world["config"], new_scan_id(), findings_table=world["findings_table"], policy_table=world["policy_table"])


def test_legacy_findings_without_a_scan_are_unreachable(world) -> None:
    for scan in ("a", "b"):
        with pytest.raises(FindingNotFoundError):
            retrieve(world, world["legacy_id"], scan=scan)


def test_malformed_scan_ids_are_rejected(world) -> None:
    for bad in ("", "not-a-scan", "A" * 32, "a" * 31, "'; DROP TABLE x; --"):
        with pytest.raises(ValueError):
            retrieve_for_finding(world["config"], 1, bad, findings_table=world["findings_table"], policy_table=world["policy_table"])


def test_embedding_path_matches_stored_path(world) -> None:
    stored = retrieve(world, k=5)
    vector = vector_of(world, world["findings_table"], "id = %s", (world["a"].finding_ids[0],))
    direct = retrieve_for_embedding(world["config"], vector, k=5, policy_table=world["policy_table"])
    assert [m.chunk_id for m in direct.matches] == [m.chunk_id for m in stored.matches]
    assert all(math.isclose(a.similarity, b.similarity, abs_tol=1e-5) for a, b in zip(direct.matches, stored.matches))


def test_similarity_floor_is_off_by_default_and_filters_when_asked(world) -> None:
    assert len(retrieve(world).matches) == 3 and retrieve(world).min_similarity is None
    strict = retrieve(world, min_similarity=0.99)
    assert strict.matches == [] and any(w["code"] == "FEWER_THAN_K" for w in strict.warnings)
    top = retrieve(world).matches[0].similarity
    assert all(m.similarity >= top for m in retrieve(world, min_similarity=top).matches)


def test_empty_and_missing_policy_tables_return_a_warning_not_an_error(world) -> None:
    empty = f"test_policies_empty_{uuid.uuid4().hex[:8]}"
    with _connect(world["config"]) as connection:
        ensure_policy_schema(connection.cursor(), empty)
    try:
        for table in (empty, f"does_not_exist_{uuid.uuid4().hex[:8]}"):
            result = retrieve_for_finding(world["config"], world["a"].finding_ids[0], world["a"].scan_id,
                                          findings_table=world["findings_table"], policy_table=table)
            assert result.matches == [] and result.warnings[0]["code"] == "NO_POLICIES"
        direct = retrieve_for_embedding(world["config"], [0.1] * EMBEDDING_DIMENSIONS, policy_table=empty)
        assert direct.matches == [] and direct.warnings[0]["code"] == "NO_POLICIES"
    finally:
        with _connect(world["config"]) as connection:
            connection.execute(f"DROP TABLE IF EXISTS {empty}")


def _insert_variant(world, **overrides) -> int:
    """Copy the first scan-A finding with some columns changed, e.g. a NULL embedding or another model."""
    columns = {"embedding": "embedding", "embedding_model": "embedding_model"}
    columns.update(overrides)
    with _connect(world["config"]) as connection:
        return connection.execute(
            f"""INSERT INTO {world['findings_table']} (repository, file_path, category, detected_technology, evidence,
                explanation, metadata, embedding, embedding_model, scan_id)
                SELECT repository, file_path, category, detected_technology, evidence, explanation, metadata,
                       {columns['embedding']}, {columns['embedding_model']}, scan_id
                FROM {world['findings_table']} WHERE id = %s RETURNING id""",
            (world["a"].finding_ids[0],),
        ).fetchone()[0]


def test_finding_without_an_embedding_returns_a_warning(world) -> None:
    result = retrieve(world, _insert_variant(world, embedding="NULL"))
    assert result.matches == [] and result.warnings[0]["code"] == "MISSING_EMBEDDING"


def test_incompatible_embedding_model_returns_a_warning_and_no_matches(world) -> None:
    result = retrieve(world, _insert_variant(world, embedding_model="'some-other-model'"))
    assert result.matches == [] and result.warnings[0]["code"] == "INCOMPATIBLE_MODEL"
    assert "some-other-model" in result.warnings[0]["message"] and "all-MiniLM-L6-v2" in result.warnings[0]["message"]
    direct = retrieve_for_embedding(world["config"], [0.1] * EMBEDDING_DIMENSIONS, embedding_model="x", policy_table=world["policy_table"])
    assert direct.matches == [] and direct.warnings[0]["code"] == "INCOMPATIBLE_MODEL"


def test_finding_with_unknown_model_provenance_is_not_compared(world) -> None:
    result = retrieve(world, _insert_variant(world, embedding_model="NULL"))
    assert result.matches == [] and result.warnings[0]["code"] == "UNKNOWN_EMBEDDING_MODEL"


@pytest.mark.parametrize("bad", [[0.1] * 100, [0.1] * 1536, [], "text", None, [float("nan")] * EMBEDDING_DIMENSIONS, [True] * EMBEDDING_DIMENSIONS])
def test_invalid_query_embeddings_are_rejected(world, bad) -> None:
    with pytest.raises(InvalidEmbeddingError):
        retrieve_for_embedding(world["config"], bad, policy_table=world["policy_table"])


def test_old_findings_table_gains_scan_id_without_losing_rows() -> None:
    config = _connect_or_skip()
    table = f"test_old_findings_{uuid.uuid4().hex[:8]}"
    with _connect(config) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            f"""CREATE TABLE {table} (id BIGSERIAL PRIMARY KEY, repository TEXT NOT NULL, file_path TEXT NOT NULL,
            category TEXT NOT NULL, detected_technology TEXT NOT NULL, evidence TEXT NOT NULL, explanation TEXT NOT NULL,
            line_number INTEGER, metadata JSONB NOT NULL, embedding vector(384), embedding_model TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"""
        )
        connection.execute(f"INSERT INTO {table} (repository, file_path, category, detected_technology, evidence, explanation, metadata) VALUES ('r','f','c','t','e','x','{{}}')")
    try:
        with _connect(config) as connection:
            vector_store.ensure_schema(connection.cursor(), table)
            row = connection.execute(f"SELECT count(*), count(scan_id) FROM {table}").fetchone()
            assert row == (1, 0)  # old row preserved, scan_id NULL
            assert connection.execute("SELECT count(*) FROM pg_indexes WHERE tablename = %s AND indexname = %s", (table, f"{table}_scan_id_idx")).fetchone()[0] == 1
    finally:
        with _connect(config) as connection:
            connection.execute(f"DROP TABLE IF EXISTS {table}")


# ------------------------------------------------------------------ HTTP API

@pytest.fixture()
def api(world, monkeypatch):
    monkeypatch.setattr(vector_store, "TABLE_NAME", world["findings_table"])
    monkeypatch.setattr(policy_retrieval, "POLICY_TABLE", world["policy_table"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), ScannerRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path: str, body: dict | None = None):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            raw = error.read()  # unknown routes return the server's existing HTML 404 page
            return error.code, json.loads(raw) if error.headers.get_content_type() == "application/json" else {}

    yield call
    server.shutdown()
    server.server_close()


def test_api_returns_retrieval_and_context_for_one_finding(api, world) -> None:
    status, payload = api(f"/api/scans/{world['a'].scan_id}/findings/{world['a'].finding_ids[0]}/policies")
    assert status == 200
    retrieval, context = payload["retrieval"], payload["context"]
    assert len(retrieval["matches"]) == 3 and retrieval["finding_id"] == world["a"].finding_ids[0]
    assert "not a compliance verdict" in retrieval["score_semantics"]
    assert context["finding"]["evidence"] == FINDINGS[0].evidence
    assert context["detection"]["confidence_tier"] == "HIGH_CONFIDENCE"
    assert [p["citation"] for p in context["policies"]] == context["citations"]
    assert [p["policy_id"] for p in context["policies"]] == [m["policy_id"] for m in retrieval["matches"]]
    status, one = api(f"/api/scans/{world['a'].scan_id}/findings/{world['a'].finding_ids[0]}/policies?k=1&max_chunks_per_policy=2")
    assert status == 200 and len(one["retrieval"]["matches"]) == 1 and one["retrieval"]["max_chunks_per_policy"] == 2


def test_api_scan_endpoint_returns_only_that_scans_findings(api, world) -> None:
    status, payload = api(f"/api/scans/{world['b'].scan_id}/policies?k=2")
    assert status == 200 and [f["finding_id"] for f in payload["findings"]] == world["b"].finding_ids
    assert all(len(f["retrieval"]["matches"]) == 2 and f["context"]["policies"] for f in payload["findings"])


def test_api_error_statuses(api, world) -> None:
    scan_a, scan_b = world["a"].scan_id, world["b"].scan_id
    assert api(f"/api/scans/{scan_a}/findings/{world['b'].finding_ids[0]}/policies")[0] == 404  # another scan's finding
    assert api(f"/api/scans/{scan_a}/findings/999999999/policies")[0] == 404
    assert api(f"/api/scans/{new_scan_id()}/policies")[0] == 404
    assert api(f"/api/scans/not-a-scan/findings/1/policies")[0] == 400
    for query in ("k=0", "k=abc", "k=99", "max_chunks_per_policy=0", "min_similarity=5"):
        assert api(f"/api/scans/{scan_b}/findings/{world['b'].finding_ids[0]}/policies?{query}")[0] == 400, query
    assert api("/api/scans/x/unknown")[0] == 404


def test_scan_index_response_carries_scan_and_finding_ids_that_work_with_retrieval(api, world, monkeypatch) -> None:
    monkeypatch.setattr(service, "scan_repository_url", lambda url: RepositoryAIProfile(repository=url, uses_ai=True, findings=[finding("import anthropic", tech="Anthropic")]))
    status, payload = api("/api/scan-index", {"repository_url": "https://example.test/new-scan"})
    assert status == 200 and payload["indexed_findings"] == 1
    scan_id, finding_id = payload["scan_id"], payload["profile"]["findings"][0]["finding_id"]
    assert scan_id not in (world["a"].scan_id, world["b"].scan_id)
    status, result = api(f"/api/scans/{scan_id}/findings/{finding_id}/policies")
    assert status == 200 and len(result["retrieval"]["matches"]) == 3
    assert api(f"/api/scans/{world['a'].scan_id}/findings/{finding_id}/policies")[0] == 404  # not visible from another scan
