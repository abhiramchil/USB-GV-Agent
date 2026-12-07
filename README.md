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

These credentials are intended only for local development. `.env` is never read by the browser, and `ANTHROPIC_API_KEY` (reserved for a later phase) is not used yet.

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

This phase only stores policies. Matching findings to policies, retrieval-augmented generation, Claude assessments and MCP are not implemented.
