"""Evaluate policy retrieval quality on synthetic findings with manually defined expected policies.

The evaluation uses the real pipeline end to end: each synthetic finding is embedded with the local model,
stored in a throwaway findings table (dropped afterwards), and retrieved with ``retrieve_for_finding``
using its *stored* embedding against the real ``governance_policies`` table.

Metrics are computed over distinct policies in the top-K:
  Hit@K        share of findings with at least one expected policy in the top K
  Recall@K     mean over findings of |expected found in top K| / |expected|
  Precision@K  mean share of the K returned policies that are expected
  MRR          mean reciprocal rank of the first expected policy (ranking depth 10)

Usage:
    python src/evaluate_retrieval.py            # prints a report and writes data/retrieval_evaluation_results.json
"""

from __future__ import annotations

import argparse
from math import comb
import json
from pathlib import Path
import statistics
import sys
import uuid

from embeddings import embed_findings
from models import AIFinding, RepositoryAIProfile
from policy_retrieval import MAX_CHUNKS_PER_POLICY_LIMIT, RetrievalResult, retrieve_for_finding
from runtime_config import get_config
from vector_store import _connect, index_profile_with_ids

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "data" / "retrieval_eval.json"
RESULTS_PATH = ROOT / "data" / "retrieval_evaluation_results.json"
THRESHOLDS = [None, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
RANKING_DEPTH = 10


def load_eval(path: Path = EVAL_PATH) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["findings"]
    seen = set()
    for item in items:
        if item["id"] in seen or not item["expected_policy_ids"]:
            raise ValueError(f"Invalid evaluation item {item['id']}")
        seen.add(item["id"])
    return items


def to_finding(item: dict) -> AIFinding:
    return AIFinding(
        file_path=item["file_path"], line_number=item["line_number"], category=item["category"],
        detected_technology=item["detected_technology"], evidence=item["evidence"], explanation=item["explanation"],
        classifier_confidence=0.90, classifier_status="REAL_AI_USAGE", confidence_tier="HIGH_CONFIDENCE",
    )


def policy_ids(result: RetrievalResult, limit: int | None = None) -> list[str]:
    """Distinct policy IDs in rank order."""
    ordered: list[str] = []
    for match in result.matches:
        if match.policy_id not in ordered:
            ordered.append(match.policy_id)
    return ordered[:limit]


def score_item(expected: list[str], retrieved: list[str], k: int) -> dict:
    top = retrieved[:k]
    found = [policy for policy in expected if policy in top]
    first_rank = next((index for index, policy in enumerate(retrieved, 1) if policy in expected), None)
    return {
        "hit": bool(found),
        "hit_at_1": bool(retrieved[:1]) and retrieved[0] in expected,
        "recall": len(found) / len(expected),
        "precision": len([p for p in top if p in expected]) / k,
        "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
        "first_expected_rank": first_rank,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def chance_baseline(items: list[dict], policies: int, k: int) -> dict:
    """Expected Hit@K and Recall@K if K distinct policies were picked uniformly at random.

    Hit probability for e expected policies among n is 1 - C(n-e, k) / C(n, k); expected recall is k / n.
    """
    hit = mean([1 - comb(policies - len(i["expected_policy_ids"]), k) / comb(policies, k) for i in items])
    return {"hit_at_k": hit, "recall_at_k": k / policies}


def aggregate(scores: list[dict]) -> dict:
    return {
        "hit_at_1": mean([float(s["hit_at_1"]) for s in scores]),
        "hit_at_k": mean([float(s["hit"]) for s in scores]),
        "recall_at_k": mean([s["recall"] for s in scores]),
        "precision_at_k": mean([s["precision"] for s in scores]),
        "mrr": mean([s["reciprocal_rank"] for s in scores]),
    }


def run(k: int = 3) -> dict:
    items = load_eval()
    config = get_config()
    findings = [to_finding(item) for item in items]
    embeddings = embed_findings(findings)
    table = f"eval_findings_{uuid.uuid4().hex[:10]}"
    profile = RepositoryAIProfile(repository="https://example.test/synthetic-evaluation", uses_ai=True, findings=findings)
    indexed = index_profile_with_ids(profile, embeddings, config, table)
    try:
        def retrieve(finding_id: int, **kwargs) -> RetrievalResult:
            return retrieve_for_finding(config, finding_id, indexed.scan_id, findings_table=table, **kwargs)

        per_item = []
        diverse_scores, raw_scores, deep_scores = [], [], []
        relevant_sims, irrelevant_sims = [], []
        crowded = 0
        for item, finding_id in zip(items, indexed.finding_ids):
            expected = item["expected_policy_ids"]
            diverse = retrieve(finding_id, k=k)  # default: one chunk per policy
            raw = retrieve(finding_id, k=k, max_chunks_per_policy=MAX_CHUNKS_PER_POLICY_LIMIT)  # no diversity
            deep = retrieve(finding_id, k=RANKING_DEPTH)
            diverse_ids, raw_ids, deep_ids = policy_ids(diverse), policy_ids(raw), policy_ids(deep)
            crowded += len(raw_ids) < len(raw.matches)  # raw top-k chunks repeated a policy
            d_score, r_score, deep_score = score_item(expected, diverse_ids, k), score_item(expected, raw_ids, k), score_item(expected, deep_ids, k)
            diverse_scores.append(d_score)
            raw_scores.append(r_score)
            deep_scores.append(deep_score)
            for match in diverse.matches:
                (relevant_sims if match.policy_id in expected else irrelevant_sims).append(match.similarity)
            per_item.append({
                "id": item["id"], "category": item["category"], "evidence": item["evidence"], "expected": expected,
                "retrieved": [{"policy_id": m.policy_id, "chunk_id": m.chunk_id, "similarity": round(m.similarity, 4)} for m in diverse.matches],
                "first_expected_rank_within_10": deep_score["first_expected_rank"],
                "hit_at_k": d_score["hit"], "recall_at_k": d_score["recall"],
            })

        by_category: dict[str, list[dict]] = {}
        for item, score in zip(items, diverse_scores):
            by_category.setdefault(item["category"], []).append(score)

        sweep = []
        for threshold in THRESHOLDS:
            scores, returned, empty = [], [], 0
            for item, finding_id in zip(items, indexed.finding_ids):
                result = retrieve(finding_id, k=k, min_similarity=threshold)
                retrieved = policy_ids(result)
                returned.append(len(retrieved))
                empty += not retrieved
                # Precision over what was actually returned (not divided by K), so a floor can be judged on noise removed.
                s = score_item(item["expected_policy_ids"], retrieved, k)
                s["precision"] = (len([p for p in retrieved if p in item["expected_policy_ids"]]) / len(retrieved)) if retrieved else 0.0
                scores.append(s)
            sweep.append({"min_similarity": threshold, **aggregate(scores), "mean_returned": mean(returned), "findings_with_no_match": empty})

        def stats(values: list[float]) -> dict:
            return {"n": len(values), "mean": mean(values), "median": statistics.median(values), "min": min(values), "max": max(values)} if values else {"n": 0}

        failures = [row for row in per_item if not row["hit_at_k"]]
        # How often each policy is returned vs how often it is actually expected: exposes "hub" policies.
        returned_counts: dict[str, int] = {}
        expected_counts: dict[str, int] = {}
        for row in per_item:
            for match in row["retrieved"]:
                returned_counts[match["policy_id"]] = returned_counts.get(match["policy_id"], 0) + 1
            for policy in row["expected"]:
                expected_counts[policy] = expected_counts.get(policy, 0) + 1
        frequency = {
            policy: {"returned_in_top_k": returned_counts.get(policy, 0), "expected": expected_counts.get(policy, 0)}
            for policy in sorted(set(returned_counts) | set(expected_counts))
        }
        return {
            "k": k, "findings": len(items), "policies_in_table": 10, "embedding_model": "all-MiniLM-L6-v2",
            "retrieval": "diverse (1 chunk per policy)", "chance_baseline": chance_baseline(items, 10, k), "metrics_diverse": aggregate(diverse_scores),
            "metrics_no_diversity_top_k_chunks": aggregate(raw_scores), "findings_where_raw_topk_repeated_a_policy": crowded,
            "metrics_ranking_depth_10": {"hit_at_10": mean([float(s["hit"]) for s in deep_scores]), "recall_at_10": mean([s["recall"] for s in deep_scores]), "mrr": mean([s["reciprocal_rank"] for s in deep_scores])},
            "by_category": {category: aggregate(scores) | {"n": len(scores)} for category, scores in sorted(by_category.items())},
            "similarity_of_returned_policies": {"expected": stats(relevant_sims), "not_expected": stats(irrelevant_sims)},
            "policy_frequency": frequency, "threshold_sweep": sweep, "failures": failures, "per_finding": per_item,
        }
    finally:
        with _connect(config) as connection:
            connection.execute(f"DROP TABLE IF EXISTS {table}")


def print_report(report: dict) -> None:
    k = report["k"]
    m, raw, deep = report["metrics_diverse"], report["metrics_no_diversity_top_k_chunks"], report["metrics_ranking_depth_10"]
    print(f"Retrieval evaluation: {report['findings']} synthetic findings, {report['policies_in_table']} policies, k={k}, model {report['embedding_model']}")
    print()
    print(f"Diverse retrieval (1 chunk per policy):  Hit@1 {m['hit_at_1']:.3f}  Hit@{k} {m['hit_at_k']:.3f}  Recall@{k} {m['recall_at_k']:.3f}  Precision@{k} {m['precision_at_k']:.3f}  MRR {m['mrr']:.3f}")
    print(f"No diversity (top {k} chunks):           Hit@{k} {raw['hit_at_k']:.3f}  Recall@{k} {raw['recall_at_k']:.3f}  (raw top-{k} repeated a policy for {report['findings_where_raw_topk_repeated_a_policy']} findings)")
    print(f"Ranking depth 10:                        Hit@10 {deep['hit_at_10']:.3f}  Recall@10 {deep['recall_at_10']:.3f}  MRR {deep['mrr']:.3f}")
    chance = report["chance_baseline"]
    print(f"Random-chance baseline (pick {k} of 10 policies):  Hit@{k} {chance['hit_at_k']:.3f}  Recall@{k} {chance['recall_at_k']:.3f}")
    print("\nBy finding category (diverse):")
    for category, row in report["by_category"].items():
        print(f"  {category:<18} n={row['n']:<2} Hit@{k} {row['hit_at_k']:.2f}  Recall@{k} {row['recall_at_k']:.2f}")
    sims = report["similarity_of_returned_policies"]
    print(f"\nSimilarity of returned policies: expected mean {sims['expected']['mean']:.3f} (min {sims['expected']['min']:.3f}, max {sims['expected']['max']:.3f}); "
          f"not expected mean {sims['not_expected']['mean']:.3f} (min {sims['not_expected']['min']:.3f}, max {sims['not_expected']['max']:.3f})")
    print("\nHow often each policy is returned in the top 3 vs how often it is expected:")
    for policy, row in report["policy_frequency"].items():
        print(f"  {policy:<15} returned {row['returned_in_top_k']:>2}  expected {row['expected']:>2}")
    print("\nEffect of a similarity floor (min_similarity), diverse top-3:")
    print("  floor   Hit@3  Recall@3  Precision(returned)  mean returned  findings with no match")
    for row in report["threshold_sweep"]:
        floor = "none" if row["min_similarity"] is None else f"{row['min_similarity']:.2f}"
        print(f"  {floor:<6}  {row['hit_at_k']:.3f}  {row['recall_at_k']:.3f}     {row['precision_at_k']:.3f}                {row['mean_returned']:.2f}           {row['findings_with_no_match']}")
    print(f"\nFindings with no expected policy in the top {k}: {len(report['failures'])}")
    for row in report["failures"]:
        got = ", ".join(f"{r['policy_id']} {r['similarity']:.3f}" for r in row["retrieved"])
        rank = row["first_expected_rank_within_10"]
        print(f"  {row['id']} [{row['category']}] {row['evidence'][:78]}\n      expected {row['expected']}  first expected at rank {rank if rank else '>10'}\n      retrieved {got}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate policy retrieval on synthetic findings.")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args = parser.parse_args(argv)
    report = run(args.k)
    print_report(report)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
