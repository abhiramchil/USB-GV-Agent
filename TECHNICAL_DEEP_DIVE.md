# AI Governance Repository Scanner · Technical Deep Dive

> Updated after Phase 1 (confidence tiers) and Phase 2 (local embeddings, 384-dimension pgvector). Sections 6 and 7 and the decision policy were rewritten. Line anchors in sections that were not rewritten, and anchors into files that changed (`ai_classifier.py`, `ai_detector.py`, `models.py`, `server.py`, `index.html`), may be off by a few lines.

## 1. Scope and repository map

This personal reconstruction implements the evidence-discovery stage of an AI governance workflow. It acquires a Git checkout, finds candidate lines with regexes, assigns each a confidence tier with a local classifier (rejected below 0.50, low confidence from 0.50 to below 0.75, high confidence at 0.75 and above), and returns a structured profile. The optional write path embeds finding text locally with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions) and stores the vectors in PostgreSQL/pgvector. No finding text is sent to an external service. The current profile describes evidence in supported files at scan time. A positive result does not establish production execution or compliance, and an empty profile does not establish absence of AI. The reconstruction is the subject of this review. The repository establishes no claims about the internship system's internals. [Service](src/service.py#L14-L29) · [Detector](src/ai_detector.py#L53-L109) · [Implementation notes](IMPLEMENTATION_NOTES.md#L75-L95)

| Path | Responsibility |
|---|---|
| [`src/main.py:11–46`](src/main.py#L11-L46) | Repository CLI, URL and `--json` parsing, terminal or JSON formatting, status code. |
| [`src/server.py:18–123`](src/server.py#L18-L123) | Loopback threaded HTTP listener, static page, JSON API, request validation and error mapping. |
| [`src/web/index.html:1–296`](src/web/index.html#L1-L296) | Single responsive HTML/CSS/JavaScript dashboard, scan forms, evidence rendering with confidence tier badges. The credential panel was removed. |
| [`src/service.py:14–29`](src/service.py#L14-L29) | Shared clone/scan/detect orchestration and optional embed/persist orchestration. |
| [`src/repo_loader.py:12–56`](src/repo_loader.py#L12-L56) | URL normalization, coarse validation, shallow Git clone, temporary checkout lifecycle. |
| [`src/scanner.py:8–63`](src/scanner.py#L8-L63) | Discovery and allowlists, size and decoding guard, immutable `RepositoryFile(path, content)`. |
| [`src/ai_detector.py:12–109`](src/ai_detector.py#L12-L109) | Rule registry, candidate selection, classifier gate, evidence and repository aggregation. |
| [`src/models.py:7–40`](src/models.py#L7-L40) | Finding and profile dataclasses and JSON-ready serialization. |
| [`src/ai_classifier.py:10–69`](src/ai_classifier.py#L10-L69) | Joblib artifact loading, class probability mapping, threshold policy, snippet CLI. |
| [`src/train_ai_classifier.py:14–72`](src/train_ai_classifier.py#L14-L72) | CSV ingestion, train/holdout split, TF-IDF and logistic regression, metric reporting, artifact writing. |
| [`src/runtime_config.py:7–32`](src/runtime_config.py#L7-L32) | Environment/`.env` configuration (`DATABASE_URL`) and embedding constants; secrets are excluded from `repr`. |
| [`src/embeddings.py:9–38`](src/embeddings.py#L9-L38) | Finding-to-text conversion, cached local Sentence Transformers model, batched normalized encoding. |
| [`src/vector_store.py:11–84`](src/vector_store.py#L11-L84) | 384-dim pgvector schema with non-destructive migration, HNSW index, parameterized bulk inserts, retrieval and similarity search, error translation. |
| [`src/policy_ingestion.py`](src/policy_ingestion.py) | Standalone fictional-policy validation, section-aware chunking, content/embedding hashing, idempotent upsert into `governance_policies`, CLI. |
| [`data/governance_policies.json`](data/governance_policies.json) | Ten fictional demonstration policies (not real U.S. Bank policies) with IDs, categories, versions, severities, text and remediation. |
| [`tests/test_ai_classifier.py:1–64`](tests/test_ai_classifier.py#L1-L64) | Classifier behavior tests (module-scoped retraining fixture). Also `tests/test_policy_ingestion.py` (validation, chunking, idempotency, rollback against throwaway tables), `tests/test_confidence_tiers.py` (tiers, metrics, caching, JSON) and `tests/test_embeddings.py` (local embeddings, pgvector storage, retrieval, migration). |
| [`data/ai_usage_training.csv:1–287`](data/ai_usage_training.csv#L1-L287) | Manually authored labeled development corpus. |
| `models/ai_usage_classifier.joblib` | Serialized fitted vectorizer and classifier. The runtime loads it with [`AIUsageClassifier.__init__`](src/ai_classifier.py#L17-L26). |
| [`requirements.txt:1–5`](requirements.txt#L1-L5) | Lower bounds for psycopg binary extras, pandas, scikit-learn, joblib, sentence-transformers, python-dotenv and pytest. The `openai` dependency was removed. No lockfile. |
| [`docker-compose.yml:1–15`](docker-compose.yml#L1-L15) | Optional PostgreSQL 16 + pgvector development container and named data volume. |
| [`README.md:1–95`](README.md#L1-L95) | Usage, local database setup, sample output, classifier overview. |
| [`IMPLEMENTATION_NOTES.md:1–95`](IMPLEMENTATION_NOTES.md#L1-L95) | Scope, implementation narrative, previous validation and roadmap. |
| [`PROJECT_DESCRIPTION_FOR_PDF.md:1–1189`](PROJECT_DESCRIPTION_FOR_PDF.md#L1-L1189) | Extended architecture and ML narrative, operational guide, limitations and future stages. |
| [`AI_Governance_Repository_Scanner_Summary.pdf`](AI_Governance_Repository_Scanner_Summary.pdf) | Four-page summary covering scope (p. 1), scanner (p. 2), classifier (p. 3), indexing and roadmap (p. 4). |

Local environment artifacts include `.venv/`, `.pytest_cache/`, `__pycache__/` (including tracked bytecode), and Git metadata. The workspace's `.gitignore` is now a file that ignores `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/` and `.DS_Store`, though bytecode already committed stays tracked. No tracked sample-repository fixture is present. Treat source, dataset and observed behavior as authoritative where the docs simplify them. For example, [README lines 3, 17–23 and 52](README.md#L15-L23) describe local analysis and optional dependencies. Scan-only needs joblib even without a model because it imports the classifier, plus a compatible scikit-learn installation to use the artifact. Indexing explicitly sends evidence text to OpenAI. The scanner uses UTF-8 decoding as its content check, so valid UTF-8 binary-like content can pass.

## 2. End-to-end execution and contracts

1. **CLI or browser input.** `main.build_parser()` takes positional `repository_url` and optional `--json`. `main.main()` calls `service.scan_repository_url(url)`, catches `RepositoryError` and prints `Error: …` with exit 1. Success prints profile details or pretty JSON and exits 0. Other exception classes can escape as tracebacks. In the browser, `submitScan(event, shouldIndex=false)` trims the URL and POSTs `{"repository_url": "..."}` to the corresponding same-origin route. [CLI](src/main.py#L11-L46) · [Browser submission](src/web/index.html#L263-L293)
2. **Clone and materialize.** `scan_repository_url()` enters `clone_repository(url)`. The context manager normalizes and validates the clone argument, creates a disposable checkout, and yields a `Path`. `scan_repository(Path(checkout_path))` yields supported readable files. The service eagerly collects them before calling the detector. Zero readable in-scope files raises `RepositoryError`; a readable empty file counts as a file and can produce an empty profile. [Service](src/service.py#L14-L20) · [Clone](src/repo_loader.py#L16-L56) · [Scanner](src/scanner.py#L39-L63)
3. **Find candidates and classify.** `detect_ai_usage(files, repository, classifier=None)` accepts an injected classifier or loads the bundled one once per invocation if its path exists. It splits each file into lines with `splitlines()`, numbers from 1, and tests rules in registry order. Each rule short-circuits after its first matching pattern. It scores `line.strip()[:500]` with the local model for every matched rule. With a model loaded, both uncertain and negative candidates disappear from the report. Without an artifact, each rule match becomes an `UNVALIDATED` finding with null confidence. With a broken artifact, loading raises, so that fallback applies only to absence. [Detector](src/ai_detector.py#L53-L94) · [Classifier](src/ai_classifier.py#L17-L51)
4. **Build and return the profile.** Each surviving rule/line creates one finding. `uses_ai = bool(findings)`. Provider technology labels, named model matches, and feature technology labels are distinct sorted lists. Only the surviving `Named model` rule populates models. It extracts all matching strings from the full line, preserving case. Configuration findings contribute to `uses_ai` but enter none of the three lists. Findings retain discovery/line/registry order without a stable global file sort. The checkout is cleaned on context exit before the profile is returned to the caller. The profile uses the original service argument, including any query or fragment removed for cloning. [Detector](src/ai_detector.py#L78-L109) · [Service](src/service.py#L14-L20) · [Clone](src/repo_loader.py#L37-L56)
5. **Serialize or index.** `RepositoryAIProfile.to_dict()` calls `asdict()` and then rebuilds the findings list through `AIFinding.to_dict()`, duplicating recursive conversion work. The index route calls `scan_and_index_repository()`, which repeats the scan from scratch, reads configuration (`DATABASE_URL` from the environment or `.env`) after scanning, calls `embed_findings(profile.findings, config)` (local batched embedding), then `index_profile(profile, embeddings, config)`. It returns `(profile, indexed_count)` only after indexing completes. [Models](src/models.py#L7-L40) · [Service](src/service.py#L23-L29) · [HTTP response](src/server.py#L49-L69)

Profile fields are `repository: str`, `uses_ai: bool`, `providers/models/ai_features: list[str]`, and `findings: list[object]`. Each finding has string fields `file_path`, `category`, `detected_technology`, `evidence`, `explanation`, plus nullable `line_number`, `line_end`, `trigger_rule`, `classifier_confidence`, and `classifier_status`. The scanner supplies the starting line, leaves `line_end` null, and sets `trigger_rule` to the explanation rather than a stable rule ID or matched pattern. [Finding schema](src/models.py#L7-L23) · [Profile schema](src/models.py#L26-L40) · [Finding construction](src/ai_detector.py#L82-L94)

## 3. Acquisition, filtering, rules and complexity

**URL semantics.** `normalize_repository_url()` strips outer whitespace. For lowercase HTTP(S) prefixes it uses `urlsplit()` / `urlunsplit()` to remove the entire query and fragment, preserving authority and path. Consequently it strips meaningful query parameters too. `validate_repository_url()` checks nonblank input, then accepts an `https://`, `http://`, `ssh://`, or `git://` prefix or a match against `^[\w.-]+@[\w.-]+:.+`. It checks neither host presence nor GitHub identity, reachability, or repository path structure. A browser tree/blob URL keeps its extra path segments. Direct filesystem and `file://` arguments fail validation. The subprocess uses an argument list without shell interpolation and inherits environment and Git configuration. The subprocess call captures all output, has no explicit timeout, and maps OS startup errors and nonzero Git exits to `RepositoryError`. Git chooses the default checkout using the remote HEAD. There is no branch/tag/commit input, history scan, explicit submodule recursion, partial-clone filter, or recorded checkout SHA. [Loader](src/repo_loader.py#L16-L56)

**File semantics.** `Path.rglob("*")` enumerates the tree. `find_relevant_files()` rejects non-files and paths containing `.git`, `node_modules`, `.venv`, `venv`, `__pycache__`, `dist`, or `build` as exact components of the full path. Filtering happens after traversal yields each path, so generated directories can still cost traversal time. The suffix allowlist is `.py .js .ts .java .go .json .yaml .yml .toml .md` (case-insensitive), and the exact-name allowlist is `.env.example`, `requirements.txt`, `package.json`, `Dockerfile`. `read_text_file()` skips sizes strictly greater than 1,000,000 bytes and suppresses OS/decode failures. It follows regular-file symlinks through `is_file()`, `stat()`, and `read_text()`. There is no canonical path containment, NUL sniff, or completeness report. Paths use checkout-relative POSIX separators. Typical gaps include notebooks, Rust, JSX/TSX, lockfiles outside the suffix list, alternative Dockerfile names and ordinary text files. [Scanner](src/scanner.py#L8-L63)

The registry contains 20 rules and 46 precompiled, case-insensitive regexes. This table describes the signals by rule family. [Rule compiler](src/ai_detector.py#L12-L26)

| Rules | Signals and boundaries |
|---|---|
| [Providers · lines 30–39](src/ai_detector.py#L30-L39) | OpenAI word/API hostname; Azure OpenAI text, path or identifier; Anthropic/Claude; Google generative AI/Gemini; Hugging Face/Transformers; LangChain; LlamaIndex with optional underscore/hyphen; Bedrock/boto3; Ollama/local port 11434; torch/TensorFlow/Keras. These labels include frameworks and orchestration libraries. |
| [Model usage · lines 40–41](src/ai_detector.py#L40-L41) | Singular/plural completion, optional `chat.`, generic callable names `generate/invoke/predict/infer/pipeline`, and literal `model=` assignments with known family prefixes. A second rule recognizes GPT, Claude, Gemini, Llama and Mistral name patterns and extracts matching tokens. |
| [Prompts and embeddings · lines 42–43](src/ai_detector.py#L42-L43) | System/user prompt, `prompt_template`, standalone prompt(s); standalone embedding(s), `embed_document(s)(`, and `text-embedding-…`. |
| [Vector database and RAG · lines 44–45](src/ai_detector.py#L44-L45) | Named vector stores or generic vector database/store/db words; RAG, retrieval-augmented variants, retriever and `similarity_search`. |
| [Agents and MCP · lines 46–47](src/ai_detector.py#L46-L47) | AutoGen, CrewAI, LangGraph, Semantic Kernel, smolagents, AI/LLM agent text or `agent_executor`; MCP acronym, full protocol name and server/client forms. |
| [Data flow and configuration · lines 48–49](src/ai_detector.py#L48-L49) | Chunk/chunking/chunker, document loader, unstructured, ingest/ingestion, retrieval/context pipeline or window; prefixed configuration identifiers and temperature, max_tokens, top_p. |

**Analysis implications.** A single line can match multiple rules, including both model-use rules. Each rule scores the same evidence independently and produces its own finding. Word boundaries interact with underscores and camelCase. Bare imports, markdown, comments, and generic call names can look like implementations. Multiline or aliased calls, dynamically loaded model names, custom or renamed SDKs, and matches beyond the first 500 trimmed characters can be missed or misclassified. A line's classification score decides all its rule findings without validating the category. A standalone SentenceTransformer line that scored 0.786 locally yielded zero findings because no rule nominated it. [Rules and gate](src/ai_detector.py#L29-L100) · [Training example](data/ai_usage_training.csv#L249-L253)

**Cost model.** Let `E` be filesystem entries visited, `D` maximum components inspected per path, `B` decoded characters retained, `L` lines, `R=20` rules, `P=46` regex patterns, `C` matched rule/line pairs, `F` emitted findings, and `T` distinct aggregate labels. Discovery is roughly `O(E·D + B)` with filesystem metadata and I/O costs. Clone disk/network/time is additional and depends on snapshot and Git transfer, independent of the text filter. Regex work is the sum of search costs over attempted pattern/line pairs, at most `P·L` searches before the named-model extraction passes. A linear-search approximation gives `O(P·(B+L))` for ordinary inputs. Python's backtracking regex engine and unanchored repetitions make this an approximation, not a worst-case guarantee. Inference adds `C` sparse transforms and predictions on up to 500 characters each, plus model deserialization once per scan. Aggregation adds expected hash/set work and up to `O(T log T)` sorting. Memory includes all file text, line splitting for the current file, classifier and vocabulary, findings, aggregate labels and copies during JSON serialization. Indexing adds all request texts, response vectors and transient string representations, with about `F × 384` vector components (float lists in Python, so each value is a boxed float) at the default size. The embedding model itself adds a fixed footprint of roughly 90 MB of weights plus the torch runtime. Encoding is CPU-bound, about 960 short findings per second in the measured run. Parallel requests multiply these costs. [Scanner](src/scanner.py#L39-L63) · [Service](src/service.py#L14-L29) · [Detector](src/ai_detector.py#L64-L109) · [Vector conversion](src/vector_store.py#L35-L36)

## 4. Training, serialization and inference

- **Corpus.** The CSV has 286 data rows, 143 label-1 and 143 label-0, no missing fields, 276 distinct snippets, and no exact-text label conflicts. Positive examples include SDK imports plus Python/JavaScript model calls, Transformers, embeddings, RAG, vector search, agent frameworks, and MCP. Negative examples include planned features, documentation, business models, acronym collisions, generic data pipelines and UI prompts. Some values contain literal backslash-plus-`n` sequences, not actual line breaks after CSV parsing. Positive labels include imports alone, so the label represents implementation-like signals across a broad definition. [Corpus header and first positives](data/ai_usage_training.csv#L1-L51) · [Negatives](data/ai_usage_training.csv#L52-L145) · [Later examples](data/ai_usage_training.csv#L186-L287) · [Dataset provenance](PROJECT_DESCRIPTION_FOR_PDF.md#L341-L398)
- **CSV and split.** `train_model()` uses pandas `read_csv`, checks the set of column names equals `{text,label}`, and checks that two distinct non-null label values exist. It does not enforce membership of `{0,1}`, null-free rows, or deduplication. It stratifies on labels, with `test_size=.2` and `random_state=42`. The observed split is 228 training rows (114/114), 58 holdout rows (29/29). There is no project/group split, cross-validation, or threshold validation set. [Training](src/train_ai_classifier.py#L35-L52)
- **Feature transform.** `build_classifier_pipeline()` constructs `TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True)`. Character windows stay within whitespace-delimited word boundaries with edge padding, and retain punctuation inside tokens. Observed defaults include lowercasing, no accent stripping, no custom preprocessor, `min_df=1`, `max_df=1.0`, unlimited vocabulary, float64, IDF with smoothing and L2 row normalization. In effect observed features use `(1 + ln(tf)) × (ln((1+n)/(1+df)) + 1)` before row normalization. It learns vocabulary and IDF on training rows only and ignores unseen features at inference. The artifact vocabulary has 9,307 entries. The training function passes full CSV text. The scan path trims and truncates candidate lines first. [Pipeline](src/train_ai_classifier.py#L19-L32) · [Fit](src/train_ai_classifier.py#L43-L52) · [Runtime evidence](src/ai_detector.py#L72-L81)
- **Estimator.** Code explicitly sets `max_iter=1000` and `random_state=42`. The bundled scikit-learn 1.6.1 estimator has `solver="lbfgs"`, `penalty="l2"`, `C=1.0`, `tol=1e-4`, `fit_intercept=True`, `class_weight=None`, `dual=False`, `warm_start=False`, `n_jobs=None` and converged in seven iterations (observed `n_iter_`). The sparse feature vector feeds a linear logit and positive-class probability. The configured seed fixes the split; it is not a general reproducibility guarantee across solvers or package versions. The project leaves other hyperparameters to installed defaults. [Estimator construction](src/train_ai_classifier.py#L27-L31) · [Dependency ranges](requirements.txt#L1-L5)
- **Artifact.** After evaluation, `joblib.dump(pipeline, model_path)` writes the pipeline fitted on the training subset. There is no refit on all rows, evaluation metadata sidecar, compatibility manifest, artifact signature, or atomic replacement. `AIUsageClassifier` loads it from the project-relative default path unless overridden in the snippet CLI. Only trusted joblib artifacts should reach this loader. The bundled artifact reported a scikit-learn version warning when loaded under 1.9.1 and loaded without that warning under 1.6.1. [Serialization](src/train_ai_classifier.py#L54-L68) · [Loading and CLI](src/ai_classifier.py#L10-L26) · [CLI options](src/ai_classifier.py#L54-L65)
- **Decision policy (updated).** `predict_proba([text])[0]` is mapped by `pipeline.classes_` to labels 0 and 1, giving `p = P(real AI usage)`. `confidence_tier(p)` returns `REJECTED` below 0.50, `LOW_CONFIDENCE` from 0.50 to below 0.75 and `HIGH_CONFIDENCE` at 0.75 and above, with inclusive lower bounds. `predict()` now reports `confidence = p` for every case (previously it flipped to `1 - p` for negatives), `is_ai_usage` means retained (low or high tier), and `requires_manual_verification` marks the low tier. The legacy `status` values map `REAL_AI_USAGE`, `UNCERTAIN` and `NOT_AI_USAGE`. The constructor takes `threshold` (high) and `reject_threshold`. `get_classifier()` caches the loaded pipeline per process, so the TF-IDF vectorizer and model are deserialized once and never refit at inference. Training now deduplicates exact rows and reports metrics at both 0.50 and 0.75, and writes them to `models/ai_usage_classifier_metrics.json`. No calibration runs, so the thresholds apply to uncalibrated probabilities, and most true positives land in the manual-verification band. [Classifier](src/ai_classifier.py#L12-L90) · [Training](src/train_ai_classifier.py)

## 5. Verified evaluations and what they measure

Observed on the current workspace with local data only. Confusion matrices use rows actual class 0/1, columns predicted class 0/1, ordered `[[TN, FP], [FN, TP]]`. A fresh fit in the project environment (Python 3.13.5, pandas 3.0.6, scikit-learn 1.9.1) and evaluation of the checked-in artifact gave the same matrices on the reproduced split. Scores did not match bit-for-bit. For `.50`, the result is from `pipeline.predict`, which is the script's default class decision. For higher cutoffs, scores were compared with the threshold and uncertain samples counted as negative, matching their exclusion from the report. [Metric calculation](src/train_ai_classifier.py#L43-L63) · [Decision gate](src/ai_classifier.py#L37-L51)

| Holdout decision | Matrix | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Default estimator prediction | `[[28, 1], [1, 28]]` | .966 | .966 | .966 | .966 |
| Classifier alone at .75 | `[[29, 0], [22, 7]]` | .621 | 1.000 | .241 | .389 |
| Classifier alone at .99 | `[[29, 0], [29, 0]]` | .500 | .000 | .000 | .000 |
| Rule gate and bundled classifier at .75, treating each snippet as a line | `[[29, 0], [24, 5]]` | .586 | 1.000 | .172 | .294 |
| Deduplicated CSV, fresh split, default prediction | `[[29, 0], [1, 26]]` | .982 | 1.000 | .963 | .981 |
| Deduplicated CSV, fresh split, .75 | `[[29, 0], [23, 4]]` | .589 | 1.000 | .148 | .258 |

Since Phase 1 the trainer prints and stores the last two rows' style of evaluation natively at both 0.50 and 0.75 (`models/ai_usage_classifier_metrics.json`). Precision at .99 is reported as zero by convention because there are no positive predictions. At .50 the false positive is “AI will transform banking” and the false negative is the `AgentExecutor` assignment. The rule gate alone nominated 17 of 29 positives and 12 of 29 negatives on the holdout. The gated row measures acceptance on labeled snippets only. It omits repository sampling, file filtering, match multiplicity, and ground truth for actual usage. The approximately .97 figures in existing documentation correspond to the default decision, while the shipping scanner applies .75 after regex nomination. [False negative](data/ai_usage_training.csv#L37) · [False positive](data/ai_usage_training.csv#L53) · [Documented metrics](PROJECT_DESCRIPTION_FOR_PDF.md#L1039-L1059) · [Rule gate](src/ai_detector.py#L72-L81)

**Leakage and evaluation limits.** Vocabulary and IDF are fitted only on the training partition, so the observed leakage is at the example level. Ten excess exact duplicate rows occur across five positive texts, including seven copies of the same text-classification call. Three distinct raw texts overlap both partitions, affecting four holdout rows. Near-duplicates share SDK names, punctuation and templates, and similar authoring patterns can cross both partitions. The deduplicated experiment recomputes the split, so its metrics cannot isolate the effect of leakage or be compared as paired results. A single balanced synthetic holdout does not represent real candidate prevalence, languages, repository diversity, policy outcomes, or production reachability. Seven accepted positive cases and zero observed false positives provide limited evidence about population precision. Evaluate rule recall, candidate filter precision/recall and repository-level coverage separately on labeled repositories, with duplicate/family/project grouping, temporal or provider holdouts, and a separate threshold-selection set. Report per-category errors, calibration and uncertainty. [CSV repeated pipeline rows](data/ai_usage_training.csv#L146-L175) · [Repeated embedding templates](data/ai_usage_training.csv#L249-L276) · [Split methodology](src/train_ai_classifier.py#L35-L63)

## 6. Embedding generation

Embeddings are generated locally with Sentence Transformers `all-MiniLM-L6-v2`, which outputs 384-dimensional vectors. No finding text leaves the process, and no API key is involved. [Embeddings module](src/embeddings.py)

`get_embedding_model()` is wrapped in `lru_cache`, so the model loads once per process (about 21 s on first use in the measured run, including download) and every later request reuses it. It checks that the model really outputs 384 dimensions. `embed_texts()` encodes a list in batches (`batch_size=64`), passes `normalize_embeddings=True` so vectors are unit length and cosine-ready, and serializes `encode` behind a lock so the threaded server does not oversubscribe CPU threads. An empty input returns immediately without loading the model. [Model cache](src/embeddings.py#L18-L33) · [Batch encode](src/embeddings.py#L52-L65)

`finding_text(finding)` builds the structured text that gets embedded. It does not include the repository URL. Confidence lines appear only when set. [Input construction](src/embeddings.py#L35-L49)

```text
Category: {category}
Technology: {detected_technology}
Location: {file_path}:{line_number}
Evidence: {evidence}
Explanation: {explanation}
Detection confidence: {high confidence | low confidence}
Requires manual verification          (low-confidence findings only)
```

`embed_findings(findings)` returns ordered `(text, vector)` pairs from one batched call set, so findings and vectors cannot be reordered relative to each other. Load or encode failures raise `EmbeddingError`, which the server maps to HTTP 422. Measured on this machine (CPU), 200 synthetic findings embedded in 0.21 s in batches (about 960 per second), versus an estimated 0.93 s one at a time, roughly 4.5 times slower. Operational consequences: the first request in a fresh process pays the model load, the torch dependency is large, and `all-MiniLM-L6-v2` truncates long inputs at its sequence limit (about 256 word pieces), which is ample for single-line evidence. [Orchestration](src/service.py#L23-L29)


## 7. PostgreSQL and pgvector

`ensure_schema()` runs inside the same transaction as the inserts. It creates the extension and table if absent, inspects the existing `embedding` column's dimension through `pg_attribute.atttypmod`, and upgrades non-destructively. It requires permission to create the extension and schema objects. Names resolve through the connection's database and search path. [Schema](src/vector_store.py#L17-L81)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS ai_governance_findings (
    id BIGSERIAL PRIMARY KEY,
    repository TEXT NOT NULL,
    file_path TEXT NOT NULL,
    category TEXT NOT NULL,
    detected_technology TEXT NOT NULL,
    evidence TEXT NOT NULL,
    explanation TEXT NOT NULL,
    line_number INTEGER,
    metadata JSONB NOT NULL,
    embedding vector(384),
    embedding_model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ai_governance_findings_embedding_idx
ON ai_governance_findings USING hnsw (embedding vector_cosine_ops);
```

**Migration from 1536 to 384.** If a table exists whose `embedding` column is not 384-dimensional, the code does not drop or truncate anything. It drops only the obsolete ANN index on the old column (a derived structure), renames the column to `embedding_legacy` and relaxes its `NOT NULL`, then adds a new nullable `embedding vector(384)` column. Legacy vectors and all other columns are preserved, and old rows simply have a null 384-dimension embedding until re-indexed. The step is idempotent. `embedding_model` is added with `ADD COLUMN IF NOT EXISTS`. The live database had no table when Phase 2 started, so the migration is exercised by an integration test on a legacy-shaped throwaway table. [Migration](src/vector_store.py#L48-L81)

Each row is inserted with parameterized SQL via `executemany`. The metadata JSON now contains `repository`, `line_end`, `classifier_confidence`, `confidence_tier`, `requires_manual_verification` and `finding_text`. The vector is a bracketed string from `vector_literal()` cast to `vector`, and `embedding_model` records `all-MiniLM-L6-v2`. There are still no scan ID, SHA or rule ID columns. [Row mapping](src/vector_store.py#L94-L143)

```sql
INSERT INTO ai_governance_findings
(repository, file_path, category, detected_technology, evidence, explanation,
 line_number, metadata, embedding, embedding_model)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector, %s)
```

**Connection and transaction.** `index_profile()` validates the embedding/finding count and each vector's dimension before touching the database, then opens one connection (10 s connect timeout) and uses the connection context manager, which commits on success and rolls back on error. DDL and inserts share that transaction. There is no pool, statement timeout, retry or migration job. Failures become `VectorStoreError`. Retrying after a committed write appends duplicates, and concurrent scans may append equivalent rows. [Writes and errors](src/vector_store.py#L94-L143)

**Retrieval.** `fetch_findings()` returns stored rows by repository including `vector_dims(embedding)`. `search_similar()` orders by `embedding <=> query` (cosine distance, so similarity is `1 - distance`) over rows with a non-null embedding. These are verification and groundwork helpers, not a policy retriever, and no probe or `ef_search` setting is tuned. HNSW is used because, unlike IVFFlat, it needs no training data and is sensible on small or empty tables. Embeddings are L2-normalized at generation time. The Compose service uses `pgvector/pgvector:pg16`, database/user `governance`, host port `127.0.0.1:5433:5432` and volume `governance-postgres-data`. There is no retention or deletion workflow. [Retrieval](src/vector_store.py#L146-L190) · [Compose configuration](docker-compose.yml)

## 7a. Governance policy ingestion (Phase 3)

Policy ingestion is a separate, precomputed step that shares only the cached embedding model, `DATABASE_URL` and small connection helpers with the scanner. A test asserts that importing `policy_ingestion` loads none of the scanner modules (`scanner`, `ai_detector`, `service`, `repo_loader`, `server`, `ai_classifier`). [Module](src/policy_ingestion.py) · [Dataset](data/governance_policies.json)

**Dataset and validation.** Ten fictional policies (provider approval, credentials, PII, model approval, prompt injection, audit logging, vector database security, human oversight, third-party dependencies, agent and MCP permissions). The dataset and every policy must declare `"fictional": true`, and the disclaimer must say so, which prevents accidentally ingesting a real policy file. `load_policies()` collects all validation errors (ID format, duplicates, severity enum, version format, empty fields, missing remediation) and reports them together. `policy_text` may be a string or a list of section strings.

**Chunking.** `chunk_text()` packs whole sections (blank-line-separated blocks such as "Requirements:") into chunks of at most 700 characters, which stays under the embedding model's input limit. An oversized section is split between clauses, or between sentences for a single long line, never mid-word. Its heading stays on the first part and is repeated as "Heading (continued):" on later parts, and a part is never a bare heading. The shipped dataset produces 30 chunks of 135 to 700 characters. An early version of the splitter orphaned headings and overshot the limit when a section was only slightly too long. A test written for this phase caught it, and it was fixed with a regression test.

**Embedded text and hashes.** Each chunk is embedded as `Policy {id}: {title}`, `Category: {category}`, then the chunk text. Severity, version and remediation are not embedded because they do not describe what the policy is about. Two SHA-256 hashes are computed. `embedding_hash` covers the model name and embedded text and lives in `metadata`. `content_hash` covers every stored field and has its own column.

**Table `governance_policies`.**

```sql
CREATE TABLE IF NOT EXISTS governance_policies (
    id BIGSERIAL PRIMARY KEY,
    policy_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL UNIQUE,           -- e.g. DEMO-CRED-002#01
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    title TEXT NOT NULL, category TEXT NOT NULL, version TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    policy_text TEXT NOT NULL, remediation TEXT NOT NULL,
    metadata JSONB NOT NULL,
    embedding vector(384) NOT NULL,
    embedding_model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (policy_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS governance_policies_policy_id_idx ON governance_policies (policy_id);
CREATE INDEX IF NOT EXISTS governance_policies_embedding_idx ON governance_policies USING hnsw (embedding vector_cosine_ops);
```

Remediation is duplicated on each chunk of a policy so any retrieved chunk carries its guidance. The table is separate from `ai_governance_findings`, and the DDL only creates, never alters or drops.

**Idempotent ingestion.** `ingest_policies()` runs in one transaction behind `pg_advisory_xact_lock`, so concurrent runs serialize. It reads each stored chunk's `content_hash` and `embedding_hash`, then classifies every chunk. New chunks and chunks whose embedded text changed are embedded in a single batch and upserted with `ON CONFLICT (chunk_id) DO UPDATE`, which preserves `created_at`. Chunks whose stored fields changed but whose embedded text did not are updated and keep their stored vector. Unchanged chunks are not touched at all. Chunks of a dataset policy that no longer exist are deleted. Policies absent from the dataset are deleted only with `--prune`. An embedding or database failure rolls the whole run back.

**Verification against the real database (PostgreSQL 16.16, pgvector 0.8.7, port 5433).**

| Run | Result |
|---|---|
| First ingestion | 10 policies, 30 chunks inserted, all 30 embedded in one batch |
| Same dataset again | 0 embedded, 30 unchanged, no new rows, no timestamp changes |
| Severity bump (1 policy) | 3 metadata-only updates, 0 embeddings, vectors reused |
| Edited requirement text | 2 chunks re-embedded (the edit shifted a clause across a chunk boundary) |
| Policy shortened | 1 obsolete chunk deleted |
| Policy removed from file | kept without `--prune`; 3 chunks deleted with `--prune` |
| Original dataset restored | table returned to 30 chunks, then 30 unchanged on the next run |

Stored rows were compared with the dataset for all 30 chunks (text, remediation, severity, version, category, title, content hash and fictional flag). All vectors are 384-dimensional with norm 1.0000, the model is `all-MiniLM-L6-v2`, and the HNSW index uses `vector_cosine_ops`. The change scenarios above were run on the real table with a temporary edited copy of the dataset, then restored. The same scenarios are automated against throwaway tables in `tests/test_policy_ingestion.py`.

**Limitations.** Chunks are section-based on a small curated dataset. Real policy documents (PDFs, tables, long cross-referenced text) would need richer parsing. There is no policy retrieval, finding-to-policy matching or citation yet. Policy deletions require `--prune` and there is no history of previous policy versions. Schema bootstrap runs on every ingestion and there is no migration tool.

## 8. Frontend, backend, concurrency and security

`run_server()` binds to `127.0.0.1:8000` by default, runs `ThreadingHTTPServer.serve_forever()`, and closes the listener in `finally`. The one-file page uses responsive CSS, native forms and `fetch`. Repository data, errors and findings are assigned with `textContent`, so repository text is displayed as text rather than inserted as markup. The dashboard shows provider and finding counts, a model count, providers and feature chips, and findings with category, technology, line, evidence and explanation. It does not render model names or classifier/trigger metadata. Buttons are disabled per page while a scan is pending and restored in `finally`. No server-side queue, cancellation, progress stream or cross-tab limits exist. [Server lifecycle](src/server.py#L111-L123) · [Page and controls](src/web/index.html#L88-L155) · [Rendering and fetch](src/web/index.html#L167-L294)

| Route | Request and response |
|---|---|
| [`GET /`](src/server.py#L21-L38) | Reads the HTML file on each request. 200 with HTML or 500 HTML on read failure. |
| [`GET /api/health`](src/server.py#L21-L27) | 200 `{"status":"ok"}`. Liveness for this route only. |
| [`POST /api/scan`](src/server.py#L40-L69) | JSON object with string `repository_url`. 200 with profile. Missing URL becomes an empty string and fails repository validation. |
| [`POST /api/scan-index`](src/server.py#L40-L69) | Same URL input. 200 with `{"profile": {...}, "indexed_findings": n}` after the write. |
| [Body and errors](src/server.py#L59-L108) | Declared body length over 10,000 bytes rejected, payload must parse as a JSON object. Scan handlers use 400 for value errors, 422 for domain errors, 500 for other handled failures. The former configuration route is gone. Unknown GET/POST paths use HTML 404, and path comparisons are literal. JSON responses include `Access-Control-Allow-Origin: *`. There is no custom OPTIONS handler or media-type check. |

**Credential and concurrency model.** The browser no longer collects any credentials: the former Indexing connection panel and `POST /api/configure` route were removed, and the page has no password inputs. `DATABASE_URL` is loaded from the process environment or `.env` (environment wins), read on each call, and held in a frozen dataclass whose `repr` omits it. `ANTHROPIC_API_KEY` is present in `.env` but nothing reads it yet. Database exceptions are surfaced as `VectorStoreError` with the exception type and message; a driver message could in principle include connection details, so treat error output as sensitive. The embedding model is loaded once per process, and a lock serializes `encode` calls from the threaded server. Rows written to the database persist across restarts. [Config](src/runtime_config.py#L19-L30) · [Model cache](src/embeddings.py#L18-L33) · [Errors](src/server.py)

**Security review from source and benign local checks.**

- The loopback bind reduces exposure. Shared deployment would need authenticated users, scoped configuration and access control, TLS, explicit origin policy and bounded jobs. Wildcard CORS alone does not guarantee arbitrary JSON requests from browsers because preflight can apply. The handlers also accept JSON independent of media type, so browser reachability should be tested with origin and local-network protections rather than assumed. A negative declared content length reaches `read()` without a lower-bound check, and the handler has no application read deadline. [Server](src/server.py#L71-L112)
- The Git target is an egress boundary; the database destination is now fixed by `DATABASE_URL` in the server's environment rather than chosen by the caller. The URL check allows arbitrary supported hosts including loopback and uses the machine's Git credentials/configuration. A target policy should account for DNS, redirects and Git transport/config overrides if untrusted callers are allowed. Error output and the original supplied URL can contain private information. [Clone and validation](src/repo_loader.py#L16-L52) · [URL retention](src/service.py#L14-L20) · [DB connection](src/vector_store.py#L84-L91)
- The local fixture demonstrated a checkout symlink causing analysis of a benign file outside the checkout. If the target is readable and in scope, its text can reach findings and the local database index. Enforce a no-symlink or containment policy, and control checkout environment, Git helpers, resource usage and credential exposure. The code performs a normal Git checkout and reads text. It has no sandbox boundary for subprocesses or worker isolation of its own. [Scanner](src/scanner.py#L39-L63) · [Clone](src/repo_loader.py#L37-L56) · [Embedding payload](src/embeddings.py#L35-L49)
- Evidence can contain credentials or proprietary content even after truncation. Embedding is now local, so evidence is no longer sent to a third party, but the database still stores it in plaintext columns and JSON. Production handling needs a defined data boundary, sensitive-text filtering, access controls and retention. The API uses parameterized SQL for finding values and the page uses text nodes, both of which reduce injection risk in those paths. Table names are validated as identifiers because DDL cannot be parameterized. [Evidence capture](src/ai_detector.py#L78-L94) · [Embedding fields](src/embeddings.py#L35-L49) · [SQL parameters](src/vector_store.py#L94-L143) · [Rendering](src/web/index.html)

## 9. Trade-offs and improvement paths

The following trade-offs are engineering interpretations of the current implementation. They do not establish historical design intent.

| Choice | Benefit and cost | Reasonable improvement or alternative |
|---|---|---|
| [System Git plus temporary shallow checkout](src/repo_loader.py#L36-L56) | Reuses Git transport and credentials, keeps cleanup simple, downloads a working tree every scan and lacks immutable provenance. | Record SHA and checkout scope, add deadlines/disk limits, restrict egress, and consider bare/tree-based or partial clone analysis when fidelity and Git support permit. |
| [Suffix allowlist and whole-file reads](src/scanner.py#L8-L63) | Easy local discovery and traceable lines. Traversal still visits excluded trees and service memory grows with all readable input. | Prune directories before descent, prevent root escape, stream files, and report skip reasons and coverage. |
| [Regex nomination and single-line ML](src/ai_detector.py#L29-L100) | Cheap explainable nomination and local filtering. Candidate recall and evidence truncation bound the downstream model. | Cache one score per line, preserve raw rule evidence, correlate dependencies and call sites, and add AST-backed adapters for prioritized languages with regex fallback. |
| [Character TF-IDF and logistic regression](src/train_ai_classifier.py#L19-L63) | Small CPU-friendly model, sparse features and inspectable coefficients. Formatting and duplicated templates can dominate, and probabilities need calibration. | Use grouped evaluation and context windows, compare token/AST features and a rule-only baseline, calibrate on held-out candidates and benchmark a local encoder before adopting it. |
| [Joblib artifact](src/ai_classifier.py#L17-L26) | Operationally simple for scikit-learn. Trusted deserialization and version compatibility become release constraints. | Pin runtime packages, publish provenance and hashes, validate the artifact on startup, load once per worker and version upgrades explicitly. |
| [Local Sentence Transformers embeddings](src/embeddings.py#L18-L70) | `all-MiniLM-L6-v2` (384 dimensions) runs on the local CPU, so finding text never leaves the machine and there is no per-call cost or API key. Costs: a torch dependency stack, ~20 s first load (cached for the process afterward), model download on first use, and a general-purpose English model that is not tuned for code. | Pin and vendor the model, add a code-aware encoder comparison, and benchmark batch size and device. Store `embedding_model` provenance (done) so vectors from different models are never mixed. |
| [PostgreSQL plus pgvector](src/vector_store.py#L17-L190) | Metadata and vectors share SQL transactions, with HNSW (no training step, fine for empty/small tables) and bulk `executemany` inserts in one transaction. Schema bootstrap still runs on every index call. | Use a migration tool, pooling and idempotency keys. Benchmark exact cosine versus HNSW parameters as data grows. Consider a separate vector service only if workload or ownership justifies it. |
| [Threaded standard library server and vanilla frontend](src/server.py#L111-L123) · [Page](src/web/index.html#L157-L294) | Simple to launch locally, with little framework overhead. Long clones and remote calls hold request threads and large results expand the DOM. | Use a typed API framework if deployment needs it, workers with bounded concurrency and job state, and paginated evidence. Preserve the shared service layer for CLI parity. |
| [Environment-based settings](src/runtime_config.py#L19-L30) | `DATABASE_URL` is read from the environment or `.env`, never from the browser, and is excluded from `repr`. Single-database, single-operator model. | Use deploy-time secrets for one operator, or authenticated per-tenant references with request-scoped configuration. |

## 10. Failures, gaps and test coverage

| Finding | Evidence and consequence | Priority test or control |
|---|---|---|
| Candidate blind spots and classification drift | A labeled positive can score above .75 but never hit a regex. Repeated per-rule inference also inflates cost. Findings from a missing model have a different meaning while `uses_ai` has the same type. [Detector](src/ai_detector.py#L64-L109) | Golden repository fixtures with alternate SDK calls, per-rule coverage, uncertainty, artifact absence/corruption and score computed once per line. |
| Incomplete/brittle scan scope | Ignored directory traversal, follows regular-file symlinks, silently skips failures, and scans Markdown and tests under the same policy as production. [Scanner](src/scanner.py#L8-L63) | Boundaries at 1,000,000 bytes, decoding and NULs, checkout containment, skip diagnostics, multi-dot filenames and fixture-based recall. |
| Clone and request resource exhaustion | Clone can block, request threads have no per-scan deadline, file list and findings are unbounded as a whole. Git stderr and JSON are buffered. [Clone](src/repo_loader.py#L42-L56) · [Service](src/service.py#L14-L20) · [HTTP](src/server.py#L89-L112) | Test timeout and cleanup on Git failure, slow bodies, concurrent large requests, request cancellation and scan budgets. |
| Weak input/API semantics | Hostless prefixes pass validation, some URL errors map to different layers, and the Index-button click bypasses the form's normal URL validation. The earlier configuration endpoint and its green-alert styling no longer exist. [Loader](src/repo_loader.py#L16-L33) · [HTTP](src/server.py) · [Browser](src/web/index.html) | API contract tests for malformed/oversized/missing JSON, unsupported targets and status codes, browser tests for errors and render safety. |
| Non-atomic or non-idempotent indexing | Count and dimension checks run before any database work and inserts share one transaction, but re-indexing a repository appends duplicate rows and there is no scan ID, SHA or uniqueness key. A no-findings scan skips the insert but still opens a connection and ensures the schema. [Embedding](src/embeddings.py#L52-L65) · [Storage](src/vector_store.py#L94-L143) | Add idempotency keys or replace-by-scan semantics, and test retries and concurrent scans against real pgvector. |
| Missing provenance and stable identity | Query/fragment variants of the same clone target can be stored separately. Findings lack SHA, run ID, model/rule version and idempotency key. [Service](src/service.py#L14-L29) · [Detector](src/ai_detector.py#L82-L109) · [Schema](src/vector_store.py#L15-L31) | Verify normalized repository identity, immutable source refs, uniqueness policy and repeat-scan behavior. |
| Weak reproducibility and test independence | Runtime dependency bounds are lower bounds only, so model and library versions can drift (`sentence-transformers` pulls a large torch stack and downloads the model from Hugging Face on first use). Classifier tests use examples that overlap or resemble training examples. [Requirements](requirements.txt) · [Tests](tests/) | Pin versions, cache or vendor the embedding model for offline use, add a repository/project-held-out benchmark. |

The test suite trains once per module into a pytest temporary directory, then checks classifier behavior, the three confidence tiers and their inclusive boundaries, metric correctness on known values at both thresholds, model caching with no refitting at inference, local embedding shape/normalization/batching, finding-text structure, pgvector storage and retrieval, and the non-destructive 1536-to-384 migration. The database tests skip automatically if PostgreSQL is unreachable. Still uncovered: clone/URL/cleanup, CLI, server/JSON routes, concurrency and browser behavior. [Classifier tests](tests/test_ai_classifier.py) · [Tier tests](tests/test_confidence_tiers.py) · [Embedding and database tests](tests/test_embeddings.py)

### Verification log

| Check | Result and boundary |
|---|---|
| Existing tests | Originally 11 classifier tests. After Phase 1 and 2: **63 passed** via `pytest` (`pytest.ini` sets `pythonpath = src`) in the project virtualenv with scikit-learn 1.9.1, including live database integration tests. |
| Classifier and data | Fit in memory and scored both the fresh pipeline and bundled artifact. See the confusion matrices above. Also ran deduplication and candidate-gate diagnostics locally. |
| Git acquisition and CLI | Created a temporary synthetic Git repo. A process-local Git URL rewrite mapped a fixture HTTPS URL to a local file transport. Real Git reported a shallow checkout and the clone was removed. The CLI JSON matched the direct service profile. The profile kept the original tracking query and fragment. |
| Scanner filters | Fixture skipped ignored directories, invalid UTF-8, an oversized file and an unsupported suffix. It admitted a valid UTF-8 NUL-containing file and followed a regular-file symlink pointing to a benign external fixture file. Both were local. |
| URL boundary | Local function checks rejected direct `file://` input and accepted hostless `https://` and an HTTP loopback URL at validation. Clone reachability was outside those checks. |
| Indexing (Phase 2) | Real run: `POST /api/scan-index` on `openai/openai-quickstart-python` indexed 31 findings into `ai_governance_findings`; all rows have `vector(384)` embeddings and model `all-MiniLM-L6-v2`; `fetch_findings` returned them with tier metadata; a cosine similarity query for "OpenAI chat completion API call" ranked OpenAI client lines first. Integration tests index synthetic findings into throwaway tables and exercise the 1536-to-384 migration on a legacy-shaped table. |
| Live checks | PostgreSQL 16.16 with pgvector 0.8.7 reachable on port 5433 via `DATABASE_URL` from `.env`. The real server returned 404 for the removed `/api/configure` route. Server logs contained no key or connection string. Earlier (pre-Phase 2) reviews of this document had no live database; that limitation no longer applies. [Previous validation notes](IMPLEMENTATION_NOTES.md#L32-L43) |

## 11. Implemented scope

| Status | Capabilities |
|---|---|
| **Implemented and locally exercised** | Real shallow Git clone and cleanup, file discovery and evidence scan, rule and classifier execution, CLI/JSON output, retraining and model serialization via test fixture. A prior run exercised the live scan API with a public GitHub repository. [Core service](src/service.py#L14-L20) · [Tests](tests/test_ai_classifier.py#L9-L64) · [Previous documented checks](IMPLEMENTATION_NOTES.md#L32-L43) |
| **Implemented and verified against real services (Phase 3)** | Fictional policy ingestion into `governance_policies`: validation, section-aware chunking, 384-dimension embeddings, HNSW index, idempotent updates and obsolete-chunk removal, verified on the real database. [Ingestion](src/policy_ingestion.py) · [Tests](tests/test_policy_ingestion.py) |
| **Implemented and verified against real services** | Local Sentence Transformers embeddings (`all-MiniLM-L6-v2`, 384 dimensions), batched generation, and the PostgreSQL/pgvector write path including idempotent, non-destructive schema upgrade, HNSW cosine index, retrieval and similarity search. Verified by integration tests and a live scan-index of a public repository against the local pgvector container on port 5433. [Embedding](src/embeddings.py#L18-L70) · [Storage](src/vector_store.py#L48-L190) · [Tests](tests/test_embeddings.py) |
| **Partial** | AI usage identification is heuristic evidence discovery over supported files. The vector capability covers finding ingestion, an index and a basic similarity query, but no policy corpus. Security and operations are oriented to a local single process. [Rules](src/ai_detector.py#L29-L109) · [Storage](src/vector_store.py) · [Local server](src/server.py#L111-L123) |
| **Absent** | Matching of findings to policies (policy retrieval for a finding), citations, policy compliance decisions and remediation, an LLM governance agent (an Anthropic key is now configured but unused), MCP, runtime reachability verification, user auth and tenant isolation, scan history/resume, idempotent re-indexing and production scheduling. The roadmap describes these as future stages. [Policy scope](IMPLEMENTATION_NOTES.md#L64-L95) · [Roadmap](PROJECT_DESCRIPTION_FOR_PDF.md#L1120-L1162) |

## 12. Thirty senior-engineer interview questions

1. Trace a successful `POST /api/scan` from the browser event to JSON, including how the checkout lifetime ends and what gets copied during serialization. [Browser](src/web/index.html#L263-L293) · [Service](src/service.py#L14-L20) · [Models](src/models.py#L26-L40)
2. Why can two inputs clone the same repository but persist as distinct repository values? What would you use for stable identity and revision provenance? [Loader](src/repo_loader.py#L16-L44) · [Service](src/service.py#L14-L20)
3. What does `--depth 1` bound, and what remains unbounded for repositories with huge default-branch snapshots? [Clone](src/repo_loader.py#L37-L56)
4. What constraints would URL validation need if the scanner became a hosted service that accepts input from untrusted users? [Validation](src/repo_loader.py#L16-L33)
5. Where does the code follow a symlink, and how would you enforce checkout containment while keeping file/line provenance? [Scanner](src/scanner.py#L39-L63)
6. Why can ignored directories still dominate runtime? How would you measure and fix traversal cost? [Discovery](src/scanner.py#L39-L45)
7. Derive scan time and peak memory in terms of entries, bytes, regexes, candidate matches, and output size. Which term dominates a generated monorepo? [Service](src/service.py#L14-L20) · [Detector](src/ai_detector.py#L64-L109)
8. How does an accepted line generate multiple findings, and how could you eliminate duplicate model work while preserving auditability? [Rule loop](src/ai_detector.py#L72-L100)
9. Why can a SentenceTransformer snippet pass the standalone classifier yet vanish from a repository scan? What measurement would quantify the gate's blind spots? [Rules](src/ai_detector.py#L29-L81) · [Example](data/ai_usage_training.csv#L249-L253)
10. What would happen if the only regex match on a long line occurred after the evidence cutoff? How should extraction preserve context without spreading sensitive content? [Evidence transformation](src/ai_detector.py#L72-L98)
11. Which semantics can `char_wb` with 3–5 characters capture, and which identifier, whitespace and cross-line cues are lost? [Pipeline](src/train_ai_classifier.py#L19-L32)
12. How do smoothed IDF, sublinear TF, L2 normalization and logistic regression regularization interact for a rare SDK signature? [Pipeline](src/train_ai_classifier.py#L27-L31)
13. Why does the observed holdout F1 shift from .966 to .389 when using .75? What business and statistical inputs would justify a replacement threshold? [Metrics](src/train_ai_classifier.py#L50-L63) · [Threshold](src/ai_classifier.py#L37-L51)
14. How would you quantify the effect of duplicate and near-duplicate samples without attributing a changed random split to deduplication alone? [Repeated rows](data/ai_usage_training.csv#L146-L175) · [Split](src/train_ai_classifier.py#L35-L52)
15. How would you design labeled evaluation at both candidate-line and repository levels given class imbalance and incomplete ground truth? [Aggregation](src/ai_detector.py#L95-L109) · [Corpus notes](PROJECT_DESCRIPTION_FOR_PDF.md#L628-L658)
16. What exactly is serialized, what could a version mismatch break, and how would you deploy a retrained artifact without partial writes? [Trainer](src/train_ai_classifier.py#L65-L68) · [Loader](src/ai_classifier.py#L17-L26)
17. Confidence is now always the probability of real AI usage, with a tier and a manual-verification flag. How would you keep that consistent across the model wrapper, scan results, UI and stored metadata, and how would you calibrate it? [Classifier](src/ai_classifier.py#L12-L90) · [Rendering](src/web/index.html)
18. Embedding no longer leaves the process, but evidence is still stored in plaintext columns and JSON. How would you handle secrets in evidence, and what does `finding_text` omit (repository, raw surrounding lines) on purpose? [Payload](src/embeddings.py#L35-L49)
19. What happens for zero findings, a wrong-dimension vector, or a count mismatch between findings and embeddings? Which of those are checked before any database work? [Embedding](src/embeddings.py#L52-L65) · [Storage validation](src/vector_store.py#L94-L106)
20. Batching is now local and bounded by `batch_size=64`, with a lock serializing `encode`. How would you handle very large finding sets, concurrent scans competing for CPU, and an optional GPU, without mismatching rows to vectors? [Embedding](src/embeddings.py#L52-L65) · [Stage ordering](src/service.py#L23-L29)
21. Where is the transaction boundary and what does rollback cover if the third INSERT fails? What if the response is lost after commit? [Transaction](src/vector_store.py#L50-L84)
22. Repeated indexing of the same repository appends duplicate rows. Design an idempotent index operation when two threads scan the same commit or the embedding model changes. Which uniqueness and provenance fields would you add beyond the new `embedding_model` column? [Schema](src/vector_store.py#L17-L35) · [Insert](src/vector_store.py#L94-L143)
23. The index is now HNSW with `vector_cosine_ops`, created with the table. How would you benchmark exact cosine against HNSW (recall at k, build cost, memory) as the table grows, and what would make you tune `m`, `ef_construction` or `ef_search`? [Index DDL](src/vector_store.py#L48-L81)
24. `search_similar()` runs cosine nearest-neighbor over HNSW. What guarantees must hold about dimension, model version and ownership before a future policy retriever filters by metadata? [Search](src/vector_store.py#L168-L190) · [Schema](src/vector_store.py#L17-L35)
25. Configuration now comes from `DATABASE_URL` in the environment or `.env`, read on each call, and no secret crosses the browser. What would you change if tenants needed different databases, and what do `repr=False` and a frozen dataclass protect? [Config](src/runtime_config.py#L19-L30)
26. How would you prevent one heavy or slow request from consuming capacity needed by lightweight requests? What does health currently measure? [Health](src/server.py#L21-L27) · [HTTP lifecycle](src/server.py#L89-L123)
27. Which frontend fields are safe text sinks, what data does the UI omit, and where can error styling or form validation diverge from intent? [Rendering](src/web/index.html#L167-L234) · [Forms](src/web/index.html#L236-L293)
28. What risks remain from coarse URL validation, process-global configuration, wildcard CORS, exception messages and a loopback bind? Which controls belong at each boundary? [URL checks](src/repo_loader.py#L16-L52) · [HTTP](src/server.py#L59-L112)
29. Which new test would give the most confidence in a shipping change to detection quality, and which failures still need real database integration coverage? [Existing tests](tests/test_ai_classifier.py#L9-L64) · [Database writer](src/vector_store.py#L39-L84)
30. How would you add a policy stage with versioned citations, human review and explicit evidence sufficiency? Which parts of this reconstruction can you reuse today? [Profile contract](src/models.py#L7-L40) · [Policy boundary](IMPLEMENTATION_NOTES.md#L64-L95)
