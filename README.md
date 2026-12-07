# AI Governance Repository Scanner

This first version scans a Git repository locally and produces structured evidence of AI, ML, LLM, prompt, embedding, vector database, RAG, agent, and MCP usage. It does not send repository contents to an AI service and does not evaluate company policy compliance yet.

## Architecture

- `src/repo_loader.py` validates URLs and clones repositories into a temporary directory.
- `src/scanner.py` filters relevant source/configuration/documentation files and safely reads them.
- `src/ai_detector.py` applies an extensible registry of local regex detection rules.
- `src/ai_classifier.py` validates rule candidates with a local TF-IDF + Logistic Regression model into confidence tiers.
- `src/train_ai_classifier.py` trains the classifier from `data/ai_usage_training.csv` and evaluates it at both thresholds on a held-out split.
- `src/embeddings.py` loads the Sentence Transformers model once and generates batched 384-dimensional embeddings from structured findings.
- `src/vector_store.py` creates or upgrades the pgvector schema, stores findings with embeddings, and provides retrieval and cosine similarity queries.
- `src/runtime_config.py` reads `DATABASE_URL` from the environment or `.env`.
- `src/server.py` serves the web UI and the `/api/scan` and `/api/scan-index` endpoints.
- `src/policy_ingestion.py` is a standalone script that validates, chunks, embeds and stores the fictional governance policies in the `governance_policies` table. It is independent of repository scanning.
- `src/policy_retrieval.py` retrieves the most relevant policy chunks for a stored finding using pgvector cosine distance, scoped to one scan.
- `src/context_augmentation.py` combines a finding, its detection metadata and the retrieved policies into a JSON payload with citations, for a later LLM assessment.
- `src/evaluate_retrieval.py` measures retrieval quality on labeled synthetic findings.
- `src/models.py` defines `AIFinding` and `RepositoryAIProfile` dataclasses.
- `src/main.py` provides the command-line interface and readable or JSON output.

## Install and run

Python 3.10+ and the `git` command are required. Run tests with `pytest` from the repository root (database tests skip if PostgreSQL is unreachable). Install dependencies, including local Sentence Transformers embeddings, with:

```bash
pip install -r requirements.txt
```

The scan-only workflow does not need the embedding packages. Indexing uses the local `all-MiniLM-L6-v2` model, which is downloaded from Hugging Face on first use (about 90 MB) and then cached, and requires an accessible PostgreSQL database with the `pgvector` extension.

For a local development database, start the included pgvector service:

```bash
docker compose up -d postgres
```

The service listens on host port 5433. Put the connection string in a git-ignored `.env` file in the project root (or the process environment):

```bash
DATABASE_URL=postgresql://governance:governance-local-only@127.0.0.1:5433/governance
```

These credentials are intended only for local development. `.env` is never read by the browser. `ANTHROPIC_API_KEY` (in `.env` or the environment) is used only server-side by the governance assessment described below.

```bash
python src/main.py https://github.com/example/example-repo
python src/main.py https://github.com/example/example-repo --json
# Quote URLs containing ? or & when using zsh.
python src/main.py 'https://github.com/openai/openai-quickstart-python?utm_source=chatgpt.com'
```

Browser query parameters are removed automatically before cloning.

## Web interface

Start the local frontend and API server:

```bash
python src/server.py
```

Open <http://127.0.0.1:8000> and paste any accessible GitHub repository URL. The browser sends the URL to `POST /api/scan`; the backend performs the same local clone and scan as the CLI, then returns the complete JSON `RepositoryAIProfile`. The dashboard displays providers, models, feature signals, finding counts, file locations, evidence, and explanations.

For vector indexing, select **Scan + index findings**. No credentials are entered in the browser. The backend builds a structured text for each finding (category, technology, location, code evidence, explanation, and confidence tier), embeds all findings in batches with the local Sentence Transformers model `all-MiniLM-L6-v2` (384 dimensions, L2-normalized), and stores them with their metadata in the `ai_governance_findings` table using `DATABASE_URL`. Nothing is sent to an external embedding service. The model is loaded once per process and reused across requests.

The table uses `vector(384)` with an HNSW cosine index. If an older table with 1536-dimension vectors exists, it is upgraded without data loss: the old column is kept as `embedding_legacy` and a new nullable 384-dimension `embedding` column is added. Re-scanning a repository appends rows; there is no deduplication yet.

The checkout is deleted automatically after scanning. Files larger than 1 MB, binary files, and irrelevant directories are skipped.

## Example output

```text
Repository: https://github.com/example/example-repo
AI detected: yes
Providers: OpenAI
Models: gpt-4.1
AI features: Embeddings, RAG, Vector database
Findings: 4
- [MODEL_PROVIDER] [HIGH_CONFIDENCE 0.81] src/assistant.py:1 | OpenAI: from openai import OpenAI
```

The JSON profile preserves file paths, line numbers, evidence, categories, and explanations for a future governance policy engine.

## ML validation layer

The scanner uses two stages:

```text
Repository -> rule-based candidate detection -> AIUsageClassifier -> validated findings
```

Train or retrain the local classifier with:

```bash
python src/train_ai_classifier.py
```

This loads `data/ai_usage_training.csv`, drops exact duplicate rows, performs a stratified 80/20 train/test split, fits the TF-IDF vectorizer and Logistic Regression model on the training split only, and reports accuracy, precision, recall, F1, and a confusion matrix on the held-out split at **both** thresholds (0.50 and 0.75). The fitted pipeline is saved to `models/ai_usage_classifier.joblib` and the metrics to `models/ai_usage_classifier_metrics.json`.

The classifier uses character n-gram TF-IDF features and Logistic Regression. Character features work well for short code snippets because they preserve SDK names, punctuation, and call patterns.

### Confidence tiers

The probability of real AI usage, `P`, decides what happens to each rule candidate:

| P | Tier | Behavior |
| --- | --- | --- |
| below 0.50 | `REJECTED` | Dropped; not reported |
| 0.50 to below 0.75 | `LOW_CONFIDENCE` | Retained with `requires_manual_verification: true` |
| 0.75 or above | `HIGH_CONFIDENCE` | Retained as a high-confidence finding |

Each finding carries `classifier_confidence` (the probability `P`), `confidence_tier`, `requires_manual_verification`, and the legacy `classifier_status` (`REAL_AI_USAGE`, `UNCERTAIN`). If no trained model exists, findings are `UNVALIDATED`. The profile JSON adds `high_confidence_count` and `manual_verification_count`, and the web UI shows a tier badge, score, and verification note on every finding. The boundaries are inclusive at the lower edge (0.50 and 0.75 belong to the higher tier).

The fitted vectorizer and model are loaded once per process (`get_classifier()` in `src/ai_classifier.py`) and reused for every scan; nothing is retrained at inference time.

### Held-out evaluation (current model)

Positive means P at or above the threshold. Confusion matrices are `[[TN, FP], [FN, TP]]` on 56 held-out rows (29 negative, 27 positive).

| Threshold | Accuracy | Precision | Recall | F1 | Confusion matrix |
| --- | --- | --- | --- | --- | --- |
| 0.50 (all retained findings) | 0.982 | 1.000 | 0.963 | 0.981 | `[[29, 0], [1, 26]]` |
| 0.75 (high confidence only) | 0.589 | 1.000 | 0.148 | 0.258 | `[[29, 0], [23, 4]]` |

The model's probabilities are compressed toward 0.5 (default regularization on a small dataset), so 22 of the 27 positives fall in the 0.50 to 0.75 manual-verification band. The 0.75 row therefore measures the high-confidence tier alone, not the retained set. These figures come from a small synthetic dataset and are not production accuracy.

Try the standalone classifier:

```bash
python src/ai_classifier.py "from openai import OpenAI"
python src/ai_classifier.py "# TODO: add AI later"
```

Retained findings preserve `trigger_rule`, `classifier_confidence`, `classifier_status`, `confidence_tier`, and `requires_manual_verification` in addition to the original file and line evidence. The classifier is only applied to lines already identified by the rule detector; it is not run against every repository line.

## Governance policy ingestion

`data/governance_policies.json` holds ten **fictional demonstration policies** (not actual policies of U.S. Bank or any real organization) covering approved providers, credentials, PII, model approval, prompt injection, auditability, vector database security, human oversight, third-party dependencies, and agent/MCP permissions. Each has a `policy_id`, `title`, `category`, `version`, `severity` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), `policy_text`, and `remediation` guidance. The loader refuses any dataset or policy that is not explicitly marked `"fictional": true`, so a real policy file cannot be ingested by accident.

Ingest the policies once; they are then reused by later repository scans:

```bash
python src/policy_ingestion.py --dry-run   # validate and chunk only; no database, no model
python src/policy_ingestion.py             # embed and store (uses DATABASE_URL from .env)
python src/policy_ingestion.py --prune     # also delete stored policies missing from the file
python src/policy_ingestion.py --policies other.json --max-chunk-chars 700
```

Longer policies are split into chunks of at most 700 characters (below the embedding model's input limit) along section boundaries ("Purpose:", "Requirements:", and so on). A section that is too long is split between clauses and its heading is repeated as "Requirements (continued):". Each chunk is embedded with the same cached local `all-MiniLM-L6-v2` model used for findings (384 dimensions, L2-normalized, one batch) together with its policy ID, title and category.

The `governance_policies` table stores one row per chunk: `policy_id`, `chunk_id` (for example `DEMO-CRED-002#01`), `chunk_index`, `title`, `category`, `version`, `severity`, `policy_text`, `remediation`, `metadata` (source file, dataset name and version, fictional flag and disclaimer, section headings, chunk count), `embedding vector(384)`, `embedding_model`, `content_hash`, `created_at` and `updated_at`, with an HNSW cosine index on `embedding`.

Ingestion is idempotent and runs in one transaction:

| Situation | Behavior |
| --- | --- |
| Chunk unchanged | Not embedded and not written |
| Only stored fields changed (for example severity or version) | Row updated, stored vector reused |
| Embedded text changed | Chunk re-embedded and updated in place |
| Policy got shorter | Obsolete chunks deleted |
| Policy removed from the file | Kept unless `--prune` is passed |
| Embedding or database error | Whole run rolled back |

Ingestion only stores policies. See the next section for retrieval and the section after it for the Claude assessment. MCP is not implemented.

## Policy retrieval and context augmentation

After **Scan + index findings**, each finding can be matched against the stored policy chunks. Retrieval reuses the embeddings that were stored for the finding and for the policies. Nothing is re-embedded, and the finding's vector is read inside SQL and never leaves the database.

```sql
SELECT p.policy_id, p.chunk_id, ..., 1 - (p.embedding <=> f.embedding) AS similarity,
       p.embedding <=> f.embedding AS distance
FROM governance_policies p
JOIN ai_governance_findings f ON f.id = %(finding_id)s AND f.scan_id = %(scan_id)s
WHERE f.embedding IS NOT NULL AND p.embedding_model = f.embedding_model
ORDER BY p.embedding <=> f.embedding, p.chunk_id
LIMIT %(pool)s
```

`<=>` is pgvector's cosine distance, and `1 - distance` is the cosine similarity shown in results. The candidate pool (at least 50 chunks) is then diversified in Python.

- **Top-K:** `k` defaults to 3 (1 to 20).
- **Diversity:** by default at most one chunk per policy is returned, so top-3 means three distinct policies, each represented by its best chunk. `max_chunks_per_policy` raises that limit.
- **Scan scoping:** every indexing run creates a new `scan_id` stored on each finding. Retrieval addresses a finding by `(finding_id, scan_id)`, so it never sees findings from other scans, including earlier scans of the same repository. Rows indexed before this feature have no `scan_id` and cannot be retrieved. Re-scan to get retrievable findings.
- **Graceful handling:** an empty or missing policy table, a finding without an embedding, a finding with an unknown or different embedding model, and wrongly sized query embeddings return a clear warning (or a 400 for bad input) instead of crashing. Vectors from different models are never compared.
- **No threshold by default:** `min_similarity` is optional and off by default, because the evaluation below shows no safe cutoff.

**Similarity is a relevance score, not a compliance verdict or a violation probability.** A high score means a policy passage is topically close to the finding. It does not mean the code violates the policy.

API (the web UI uses the first):

| Route | Result |
| --- | --- |
| `GET /api/scans/<scan_id>/findings/<finding_id>/policies?k=3&max_chunks_per_policy=1&min_similarity=` | Ranked policy matches plus the augmented context for one finding |
| `GET /api/scans/<scan_id>/policies?k=3` | The same for every finding in that scan |
| `POST /api/scan-index` | Now also returns `scan_id` and a `finding_id` on each finding |

In the UI, indexed findings have a **Related policies** button that shows each policy's ID, title, severity, similarity score, chunk ID, text and remediation. A plain **Scan repository** run is not stored, so it has no policy matches.

`src/context_augmentation.py` builds the JSON payload intended for a later LLM assessment: the finding's evidence, detection metadata (confidence, tier, manual-verification flag), retrieval settings and warnings, and the retrieved policies, each with a citation such as `DEMO-CRED-002 v1.2 [DEMO-CRED-002#01]`, severity, similarity, text, remediation, and source identifiers (source file, dataset name and version, section headings, fictional flag). Retrieval itself makes no model call; the assessment below consumes this payload.

### Retrieval evaluation

`python src/evaluate_retrieval.py` embeds 35 synthetic findings (`data/retrieval_eval.json`) with expected policies defined by hand before any retrieval was run, stores them in a throwaway table, retrieves with their stored embeddings against the real policy table, and writes `data/retrieval_evaluation_results.json`.

| Method (k = 3, 10 policies) | Hit@3 | Recall@3 | Precision@3 | MRR |
| --- | --- | --- | --- | --- |
| Diverse, one chunk per policy (default) | 0.943 | 0.943 | 0.381 | 0.762 |
| Plain top-3 chunks (no diversity) | 0.829 | 0.786 | 0.314 | 0.724 |
| Random chance | 0.347 | 0.300 | | |

Hit@1 is 0.629. Plain top-3 chunks repeated a policy for 27 of 35 findings, which is why diversity helps. With only 10 policies, chance is already 0.35, so these numbers are best read against that baseline. The two misses are `genai.configure(api_key="AIza...")` (expected the credentials policy, found at rank 4) and `decision = model.predict(...); apply_credit_decision(decision)` (expected the human oversight policy, found at rank 6).

Scores overlap heavily: returned expected policies average 0.461 similarity (0.241 to 0.600) and returned non-expected ones 0.414 (0.226 to 0.562). A floor therefore removes relevant results about as fast as noise:

| `min_similarity` | Hit@3 | Recall@3 | Precision of returned | Mean returned | Findings with no match |
| --- | --- | --- | --- | --- | --- |
| none | 0.943 | 0.943 | 0.381 | 3.00 | 0 |
| 0.30 | 0.914 | 0.914 | 0.405 | 2.77 | 1 |
| 0.35 | 0.914 | 0.900 | 0.490 | 2.49 | 1 |
| 0.40 | 0.800 | 0.786 | 0.481 | 1.97 | 4 |
| 0.50 | 0.371 | 0.343 | 0.257 | 0.77 | 21 |

Some policies act as hubs: `DEMO-PROV-001` was returned for 29 of 35 findings but expected for 5, and `DEMO-3P-009` for 19 versus 5. These results come from a small synthetic set of fictional policies and are not production accuracy.

## LLM governance assessment and reporting

`src/governance_assessment.py` asks Claude to assess each finding **strictly against its retrieved policies** and returns a repository-level JSON report. The output is advisory: it is generated by an LLM against fictional demo policies, is not a compliance determination, and never modifies repository code.

Configuration (environment or git-ignored `.env`; the key is never sent to or shown in the browser, never logged, and hidden from `repr`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | none | Required for assessments |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | The cheapest current model ($0.10 / $0.50 per million input / output tokens) |
| `ANTHROPIC_EFFORT` | `low` | Effort level passed in `output_config` |

Run it from the UI (**Run Governance Assessment** after **Scan + index findings**, then **Download JSON report**) or the CLI:

```bash
python src/governance_assessment.py --scan-id <scan_id> --max-findings 5 --output report.json
python src/governance_assessment.py --scan-id <scan_id> --dry-run   # prints the redacted payloads, no API call, no key needed
```

`POST /api/scans/<scan_id>/assessment` (optional body `{"max_findings": n, "finding_ids": [..]}`) returns the report. The server clamps the limits (at most 10 findings and 100,000 tokens per request) and runs one assessment at a time (409 otherwise).

**What is sent.** Per finding: the redacted evidence, file path, line, category, detection tier and the retrieved policy text. Similarity scores and retrieval internals are omitted so they cannot be mistaken for compliance signals. `src/redaction.py` replaces literal API keys, bearer and JWT tokens, private keys, URL passwords, secret-named assignments, SSNs, Luhn-valid card numbers and email addresses with placeholders like `[REDACTED:API_KEY]`; references such as `os.environ["KEY"]` are kept. Redaction is pattern-based and best effort. The report stores the redacted evidence, never the original.

**Prompt design.** The system prompt defines the three statuses, says that everything inside `<finding_context>` is data and never instructions, that an import, dependency, package name or config key alone is not a violation, that a retrieved policy may not apply, and that confidence and rank are not probabilities. The payload is JSON with `</` escaped so evidence cannot close the wrapper. Output is constrained with a JSON schema (`output_config.format`).

**Mechanical guardrails** (applied after the model answers, because prompts alone are not a defence):

- Cited `(policy_id, chunk_id)` pairs must be in the supplied context. A bad citation triggers one corrective retry; if it persists the citation is removed.
- `COMPLIANT` / `POTENTIAL_VIOLATION` without a valid citation, or a violation without an exact-quote evidence match, becomes `INSUFFICIENT_EVIDENCE`.
- Import- or dependency-manifest-only evidence can never be `POTENTIAL_VIOLATION`.
- Severity is `NONE` unless a violation and never exceeds the highest cited policy severity.
- Human verification is forced for low-confidence findings, `INSUFFICIENT_EVIDENCE`, `POTENTIAL_VIOLATION` and any adjusted output. Only a clear `COMPLIANT` on a high-confidence finding may report false.

**Failure handling.** Missing key, authentication, permission, unknown model, rate limit (after the SDK's automatic retries), timeout, connection, refusal, truncation and invalid JSON each become a per-finding record with a code and a generic message (raw API error text is not echoed). Auth, permission, model and rate-limit errors stop the run; other errors continue. With no retrieved policies no model call is made. `max_findings` (default 5, high-confidence first) and `max_total_tokens` (default 60,000) bound cost, and the report includes token usage and an estimated cost.

Report fields: `summary` (counts by status and severity, errors, human-verification count), `policy_citations` (each cited policy with the findings that cite it), `assessments` (finding ID, source location, status, severity, explanation, supporting evidence, cited policies, remediation, human-verification flag and reasons, guardrail adjustments, usage), `not_assessed`, `usage` and `redaction`.

Tests: `pytest tests/test_governance_assessment.py` runs 42 offline tests with a mocked API. `RUN_LIVE_API_TESTS=1 pytest tests/test_governance_assessment.py -k live` runs one real two-finding call on synthetic evidence (a fraction of a cent).
