# Implementation Notes

## What was built

The project is a local AI Governance Repository Scanner. It accepts a public or otherwise accessible Git repository URL, clones the repository into a temporary directory, scans relevant source and configuration files, and creates a structured `RepositoryAIProfile` containing AI-related evidence.

The scanner looks for providers and technologies such as OpenAI, Anthropic, Gemini, Hugging Face, LangChain, vector databases, embeddings, RAG, AI agents, MCP, model names, prompts, and inference calls. Each match becomes an `AIFinding` containing the file path, line number, category, detected technology, source evidence, and a short explanation.

The current result should be understood as an evidence profile, not a final statement that the repository definitely runs an AI model. A detected keyword or import can be unused, part of documentation, an example, a dependency that is never imported, or a false positive.

## Architecture and technologies

- `src/repo_loader.py` validates repository URLs, removes browser tracking parameters from HTTP(S) URLs, clones with the system Git executable, and cleans up temporary directories.
- `src/scanner.py` discovers supported source, configuration, and documentation files while skipping generated, vendor, binary, unreadable, and oversized files.
- `src/ai_detector.py` applies an extensible registry of regular-expression rules and preserves line-level evidence.
- `src/models.py` defines the `AIFinding` and `RepositoryAIProfile` dataclasses used as the structured contract for later governance analysis.
- `src/service.py` centralizes the clone, scan, and detection workflow so the CLI and web API behave consistently.
- `src/main.py` provides the command-line interface with readable and JSON output.
- `src/server.py` provides a local Python HTTP server with `GET /api/health`, `POST /api/scan`, and `POST /api/scan-index` endpoints.
- `src/web/index.html` provides the browser interface for entering any accessible GitHub repository URL and reviewing the scan results.
- `src/runtime_config.py` reads `DATABASE_URL` from the environment or `.env`; no credentials are accepted from the browser.
- `src/policy_ingestion.py` validates the fictional policy dataset in `data/governance_policies.json`, chunks it by section, embeds the chunks with the shared local model, and idempotently stores them in `governance_policies` (384-dimension vectors, HNSW cosine index). It does not import any scanner module.
- `src/policy_retrieval.py` and `src/context_augmentation.py` retrieve top-K policy chunks for a stored finding (pgvector cosine distance, diversified, scoped by `scan_id`) and package finding evidence, detection metadata and cited policy text as JSON for a later LLM step. `src/evaluate_retrieval.py` measures retrieval quality. Findings are now stored with a `scan_id`, and `POST /api/scan-index` returns it.
- `src/embeddings.py` converts structured findings into 384-dimensional local Sentence Transformers (`all-MiniLM-L6-v2`) embeddings, in batches, with the model cached per process.
- `src/vector_store.py` creates the pgvector table and persists finding metadata plus vectors.
- `src/ai_classifier.py` loads the local joblib classifier and assigns confidence tiers (reject below 0.50, low confidence 0.50 to below 0.75, high confidence 0.75+) and caches the loaded model per process.
- `src/train_ai_classifier.py` trains the pandas/scikit-learn TF-IDF + Logistic Regression pipeline and evaluates it at the 0.50 and 0.75 thresholds, writing `models/ai_usage_classifier_metrics.json`.
- `data/ai_usage_training.csv` contains 286 balanced positive and negative snippets.
- `models/ai_usage_classifier.joblib` stores the trained pipeline used by detector validation.
- `docker-compose.yml` provides an optional local PostgreSQL 16 + pgvector development service.

The implementation uses Python 3.10+ standard-library modules including `argparse`, `dataclasses`, `http.server`, `json`, `pathlib`, `re`, `subprocess`, and `tempfile`. Optional dependencies in `requirements.txt` provide the OpenAI client and `psycopg` PostgreSQL driver. The scanner remains local; only structured finding text is sent to OpenAI when the user explicitly chooses indexing. Policy evaluation and the LLM governance agent remain deferred.

## Implementation process

1. Defined dataclasses for findings and repository profiles so scanner output can later feed a governance engine.
2. Separated repository loading, file scanning, AI detection, and application serving into focused modules.
3. Added explicit file and directory filters to keep scans focused on relevant source, configuration, and documentation content.
4. Added categorized detection rules for providers, models, prompts, embeddings, vector databases, RAG, agents, MCP, data flows, and AI configuration.
5. Added a shared service layer so the CLI and browser frontend use the exact same scanning behavior for any repository URL.
6. Added readable CLI output, JSON output, API error responses, frontend loading/error states, and detailed evidence rendering.
7. Added an explicit embedding/indexing boundary: findings are converted to embeddings and inserted into PostgreSQL/pgvector, without implementing policy evaluation yet.
8. Originally added a UI configuration flow for an OpenAI key and PostgreSQL URL. Phase 2 replaced it: configuration comes from `DATABASE_URL` in the environment or `.env`, and the UI has no credential inputs.
9. Validated local fixture scans, ignored-directory behavior, URL normalization, invalid URL handling, frontend delivery, API health checks, configuration validation, and a real scan of the OpenAI quickstart repository. Docker was not installed in the development environment, so the Compose database was not started there.
10. Added and trained a local ML validation layer. Rule matches are now candidates; only candidates reaching the configured confidence threshold become validated findings, with classifier confidence and trigger-rule metadata preserved.

## Running the scanner

Command line:

```bash
python src/main.py 'https://github.com/openai/openai-quickstart-python?utm_source=chatgpt.com'
python src/main.py 'https://github.com/openai/openai-quickstart-python' --json
```

Web interface:

```bash
python src/server.py
```

Then open `http://127.0.0.1:8000` and submit an accessible GitHub repository URL. URLs containing `?` or `&` should be quoted when entered in a zsh terminal.

To use indexing, install `requirements.txt`, start the included database with `docker compose up -d postgres` (host port 5433), put `DATABASE_URL=postgresql://governance:governance-local-only@127.0.0.1:5433/governance` in a git-ignored `.env`, and use **Scan + index findings**. The local `all-MiniLM-L6-v2` model downloads on first use. The schema uses 384-dimensional vectors and upgrades an older 1536-dimension table without deleting data.

The indexing flow is:

```text
Repository URL
	-> local Git clone and AI evidence scan
	-> structured finding text
	-> local Sentence Transformers embeddings (all-MiniLM-L6-v2, 384-dim, batched)
	-> PostgreSQL + pgvector
	-> policy retrieval (pgvector cosine) + context augmentation
	-> optional Claude governance assessment (redacted evidence, citation-validated)
	-> repository-level JSON governance report
```

Policies are ingested separately, ahead of any scan, with `python src/policy_ingestion.py` (see the README). Retrieved policies are relevance matches only (see the README). Scanning and indexing never call an LLM.

**Phase 5 (LLM governance assessment).** `src/governance_assessment.py` sends each finding's redacted evidence and retrieved policies to Claude (default `claude-haiku-5-5`, structured JSON output) and returns an advisory assessment with status `COMPLIANT` / `POTENTIAL_VIOLATION` / `INSUFFICIENT_EVIDENCE`, severity, citations, remediation text and a human-verification flag. It is a separate, opt-in step (the `Run Governance Assessment` button, `POST /api/scans/<id>/assessment`, or the CLI). Key decisions: similarity and classifier confidence are not sent as compliance signals; code-level guardrails (citation validation, exact-quote evidence, import-only cannot be a violation, severity ceiling, forced human verification for low confidence) back up the prompt; failures become per-finding records; a token budget and findings cap bound cost; the server clamps request limits and allows one run at a time. It never edits repository code, uses only fictional demo policies, and MCP is still not implemented. See the README for details.

The ML layer can be retrained with `python src/train_ai_classifier.py`. After deduplicating the training data, the held-out split gives 0.982 accuracy, 1.000 precision, 0.963 recall, and 0.981 F1 at the 0.50 threshold, and 0.589 accuracy, 1.000 precision, 0.148 recall, and 0.258 F1 at the 0.75 high-confidence threshold (most true positives score in the 0.50 to 0.75 manual-verification band). These metrics describe the included training examples and should not be treated as production accuracy without a larger labeled repository corpus.

## Next Steps

The main limitation is detection confidence. The current rule-based scanner can correctly report the number of matching providers, models, and evidence points it found, but those counts do not prove that an AI model actually exists or is used at runtime. One or two evidence points may be misleading because they can come from dead code, tests, comments, examples, documentation, unused dependencies, configuration templates, or generic terms that match a rule accidentally.

The next version should separate **evidence detection** from **AI usage confirmation**. Useful improvements include:

- Evidence weighting across findings (per-finding confidence scores and tiers are implemented; probability calibration is not).
- Inspect imports, call sites, dependency manifests, environment variables, and data flow together to determine whether a detected provider or model is actually reachable.
- Distinguish production code from tests, examples, comments, documentation, and generated files.
- Add repository-level correlation so multiple weak signals can support a conclusion while isolated weak signals remain warnings.
- Build a labeled set of repositories and false-positive examples to measure precision and recall.
- Evaluate a lightweight ML or local model-based classifier after collecting that labeled data. ML should supplement the deterministic evidence rather than replace the file and line evidence.
- Add an optional execution-aware or static analysis phase to verify whether model clients are instantiated and invoked.
- Preserve uncertainty in the output with statuses such as `CONFIRMED`, `LIKELY`, `POSSIBLE`, and `NOT_CONFIRMED`.
- Add tests for false positives, inactive configurations, documentation-only mentions, and repositories that contain AI dependencies without actual model usage.

These improvements should happen before policy evaluation so downstream governance decisions are based on calibrated evidence and explicit uncertainty rather than raw keyword counts.