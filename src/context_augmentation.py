"""Assemble a structured, JSON-serializable context payload for a future LLM assessment.

The payload combines the finding's original evidence, its detection metadata, and the retrieved policy
text. Every policy entry keeps a stable citation (``DEMO-CRED-002#01``) and its source identifiers so a
later assessment can cite exactly which policy chunk it relied on.

This module performs no model call and makes no compliance judgement. Similarity scores are carried
through as retrieval relevance only.
"""

from __future__ import annotations

from typing import Any

from policy_retrieval import SCORE_SEMANTICS, PolicyMatch, RetrievalResult, StoredFinding

CONTEXT_SCHEMA_VERSION = "1.0"


def citation_for(match: PolicyMatch) -> str:
    """A compact, stable citation string, for example ``DEMO-CRED-002 v1.2 [DEMO-CRED-002#01]``."""
    return f"{match.policy_id} v{match.version} [{match.chunk_id}]"


def _policy_entry(match: PolicyMatch) -> dict[str, Any]:
    metadata = match.metadata or {}
    return {
        "rank": match.rank,
        "citation": citation_for(match),
        "policy_id": match.policy_id,
        "chunk_id": match.chunk_id,
        "chunk_index": match.chunk_index,
        "title": match.title,
        "category": match.category,
        "version": match.version,
        "severity": match.severity,
        "similarity": match.similarity,
        "text": match.policy_text,
        "remediation": match.remediation,
        "source": {
            "source_file": metadata.get("source_file"),
            "dataset_name": metadata.get("dataset_name"),
            "dataset_version": metadata.get("dataset_version"),
            "sections": metadata.get("sections", []),
            "fictional": metadata.get("fictional"),
            "disclaimer": metadata.get("disclaimer"),
        },
    }


def build_context(finding: StoredFinding, result: RetrievalResult) -> dict[str, Any]:
    """Return the augmented context for one finding. All values are JSON-serializable."""
    stored = finding.metadata or {}
    return {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "finding": {
            "finding_id": finding.finding_id,
            "scan_id": finding.scan_id,
            "repository": finding.repository,
            "file_path": finding.file_path,
            "line_number": finding.line_number,
            "category": finding.category,
            "detected_technology": finding.detected_technology,
            "evidence": finding.evidence,
            "explanation": finding.explanation,
        },
        "detection": {
            "classifier_confidence": stored.get("classifier_confidence"),
            "classifier_status": stored.get("classifier_status"),
            "confidence_tier": stored.get("confidence_tier"),
            "requires_manual_verification": bool(stored.get("requires_manual_verification", False)),
            "trigger_rule": stored.get("trigger_rule"),
        },
        "retrieval": {
            "method": "pgvector cosine similarity over stored embeddings",
            "embedding_model": result.embedding_model,
            "k": result.k,
            "max_chunks_per_policy": result.max_chunks_per_policy,
            "min_similarity": result.min_similarity,
            "candidates_considered": result.candidates_considered,
            "score_semantics": SCORE_SEMANTICS,
            "warnings": list(result.warnings),
        },
        "policies": [_policy_entry(match) for match in result.matches],
        "citations": [citation_for(match) for match in result.matches],
    }
