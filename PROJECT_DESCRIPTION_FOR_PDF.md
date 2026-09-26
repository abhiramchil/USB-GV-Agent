# AI Governance Repository Scanner
## Detailed Technical Project Description

## 1. Executive Summary

This project is a local AI Governance Repository Scanner. Its purpose is to inspect an accessible Git repository and identify evidence that the repository contains or uses artificial intelligence, machine learning, large language model, embedding, retrieval, agent, or Model Context Protocol functionality.

The scanner is intended to become the first stage of a larger AI governance system. It does not currently decide whether the detected AI usage complies with company policy. Instead, it creates a structured evidence profile that can later be evaluated against company policies.

The current system has four main analytical stages:

1. Repository acquisition: clone a Git repository into a temporary directory.
2. Rule-based candidate detection: quickly find lines that contain potentially AI-related patterns.
3. Local machine-learning validation: use a TF-IDF and Logistic Regression classifier to decide whether candidate snippets look like real AI implementation or merely contain AI-related wording.
4. Optional semantic indexing: convert validated findings into OpenAI embeddings and store them in PostgreSQL with pgvector for future policy retrieval.

The system also includes a command-line interface and a browser-based local interface.

The current pipeline is:

```text
Git repository URL
        |
        v
Temporary local Git clone
        |
        v
Relevant-file scanner
        |
        v
Rule-based AI candidate detection
        |
        v
TF-IDF + Logistic Regression validation
        |
        v
Structured validated AI findings
        |
        v
Optional OpenAI embeddings
        |
        v
PostgreSQL + pgvector
        |
        v
Future policy retrieval and governance analysis
```

The final policy decision stage is intentionally not implemented yet. The future system may eventually produce PASS, WARNING, or FAIL decisions, but the current project stops before that point.

---

## 2. Problem Being Solved

A simple keyword scanner is useful for finding possible AI-related code, but it is not reliable enough to make governance conclusions by itself.

For example, the following snippets contain strong evidence of actual AI implementation:

```python
from openai import OpenAI
```

```python
client.responses.create(model="gpt-5", input=prompt)
```

```python
model = SentenceTransformer("all-MiniLM-L6-v2")
embedding = model.encode(text)
```

However, the following snippets may contain AI vocabulary without implementing AI:

```python
# TODO: add AI support later
```

```text
AI will transform banking.
```

```python
model = UserModel()
```

```python
embedding_dimension = 384
```

```markdown
Our company uses artificial intelligence as part of its long-term strategy.
```

The system therefore separates two concerns:

- Candidate discovery: maximize the chance of finding relevant lines quickly.
- Candidate validation: reduce false positives by classifying only the candidate snippets.

The machine-learning layer is not intended to understand an entire repository or make a policy judgment. It answers a narrower question:

> Does this candidate snippet look like actual AI implementation?

The later governance engine will answer a different question:

> Does this AI implementation comply with company policy?

---

## 3. Repository Architecture

The important project files are organized as follows:

```text
USB-GV-Agent/
|
|-- data/
|   `-- ai_usage_training.csv
|
|-- models/
|   `-- ai_usage_classifier.joblib
|
|-- src/
|   |-- main.py
|   |-- server.py
|   |-- service.py
|   |-- repo_loader.py
|   |-- scanner.py
|   |-- ai_detector.py
|   |-- ai_classifier.py
|   |-- train_ai_classifier.py
|   |-- models.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- runtime_config.py
|   `-- web/
|       `-- index.html
|
|-- tests/
|   `-- test_ai_classifier.py
|
|-- docker-compose.yml
|-- requirements.txt
|-- README.md
|-- IMPLEMENTATION_NOTES.md
`-- PROJECT_DESCRIPTION_FOR_PDF.md
```

### 3.1 `src/repo_loader.py`

This module owns repository acquisition.

Responsibilities:

- Validate that the supplied value resembles a Git URL.
- Accept HTTP, HTTPS, SSH, Git, and SCP-style Git URLs.
- Remove browser tracking query parameters from HTTP and HTTPS URLs.
- Clone the repository using the system `git` executable.
- Create the clone inside a temporary directory.
- Delete the temporary checkout automatically after scanning.
- Convert Git failures into readable `RepositoryError` messages.

For example, this browser URL:

```text
https://github.com/example/project?utm_source=chatgpt.com
```

is normalized before cloning to:

```text
https://github.com/example/project
```

This prevents browser tracking parameters from being interpreted as part of the Git repository path.

The loader does not send repository content to an external service.

### 3.2 `src/scanner.py`

This module owns file discovery and safe text reading.

It recursively scans the temporary checkout, but intentionally ignores directories that are usually irrelevant or very large:

- `.git`
- `node_modules`
- `.venv`
- `venv`
- `__pycache__`
- `dist`
- `build`

It inspects reasonable source, configuration, and documentation files, including:

- Python: `.py`
- JavaScript: `.js`
- TypeScript: `.ts`
- Java: `.java`
- Go: `.go`
- JSON: `.json`
- YAML: `.yaml`, `.yml`
- TOML: `.toml`
- Markdown: `.md`
- `.env.example`
- `requirements.txt`
- `package.json`
- `Dockerfile`

Safety controls include:

- Skip files larger than 1 MB.
- Skip unreadable files.
- Skip files that cannot be decoded as UTF-8.
- Return repository-relative paths such as `src/chatbot.py`.
- Preserve the original text content for later line-level analysis.

The scanner produces `RepositoryFile` objects containing:

```python
RepositoryFile(
    path="src/chatbot.py",
    content="...file contents...",
)
```

### 3.3 `src/ai_detector.py`

This is the rule-based candidate detector and the integration point for the ML layer.

It contains an extensible `AI_RULES` registry. Each rule has:

- A category.
- A technology name.
- One or more regular expressions.
- A human-readable explanation.

The current rule categories include:

- `MODEL_PROVIDER`
- `MODEL_USAGE`
- `PROMPT_USAGE`
- `EMBEDDINGS`
- `VECTOR_DATABASE`
- `RAG`
- `AI_AGENT`
- `MCP`
- `AI_DATA_FLOW`
- `AI_CONFIGURATION`

The detector recognizes patterns related to:

- OpenAI
- Azure OpenAI
- Anthropic and Claude
- Google Generative AI and Gemini
- Hugging Face and Transformers
- LangChain
- LlamaIndex
- Amazon Bedrock
- Ollama
- PyTorch
- TensorFlow
- Named models such as GPT, Claude, Gemini, Llama, and Mistral
- Completion and inference calls
- Prompts and system prompts
- Embeddings
- Pinecone, Chroma, Weaviate, Qdrant, Milvus, and pgvector
- Retrieval-augmented generation
- AI agent frameworks
- MCP
- AI configuration variables

The rule detector does not classify every repository line with the ML model. It first checks whether a line matches one of the candidate rules. Only matching lines are passed to the classifier.

This is important for performance and precision. Most repository lines are unrelated to AI, so there is no reason to run the classifier on every line.

### 3.4 `src/models.py`

This module defines the structured output models.

`AIFinding` represents one confirmed or fallback candidate finding. It contains:

- `file_path`
- `line_number`
- `line_end`
- `category`
- `detected_technology`
- `evidence`
- `explanation`
- `trigger_rule`
- `classifier_confidence`
- `classifier_status`

Example:

```json
{
  "file_path": "src/chatbot.py",
  "line_number": 21,
  "category": "MODEL_USAGE",
  "detected_technology": "OpenAI",
  "evidence": "client.responses.create(model='gpt-5', input=prompt)",
  "explanation": "Repository contains a model invocation or inference call.",
  "trigger_rule": "Repository contains a model invocation or inference call.",
  "classifier_confidence": 0.94,
  "classifier_status": "REAL_AI_USAGE"
}
```

`RepositoryAIProfile` summarizes the repository:

```json
{
  "repository": "https://github.com/example/project",
  "uses_ai": true,
  "providers": ["OpenAI"],
  "models": ["gpt-5"],
  "ai_features": ["RAG", "Embeddings"],
  "findings": []
}
```

The profile is intentionally structured so a future governance engine can use it as input.

---

## 4. Machine-Learning Layer

### 4.1 Purpose

The ML layer was added to reduce false positives from keyword and regex detection.

The rule detector is good at quickly finding potential evidence, but a keyword alone does not prove implementation. For example, the word `embedding` could appear in a database schema, glossary, or unrelated documentation.

The ML classifier receives only rule-matched candidate snippets and predicts whether the snippet resembles:

- `REAL_AI_USAGE`, label `1`
- `NOT_AI_USAGE`, label `0`

The model does not call OpenAI, Anthropic, Gemini, or any other external LLM during classification. It runs locally using scikit-learn.

### 4.2 Training Dataset

The training dataset is located at:

```text
data/ai_usage_training.csv
```

It has exactly two columns:

```text
text,label
```

The final dataset contains 286 examples:

- 143 positive examples with label `1`.
- 143 negative examples with label `0`.

The dataset is intentionally balanced so the classifier does not receive a strong prior toward either class.

Positive examples include realistic snippets from several ecosystems:

- OpenAI SDK imports and response calls.
- Azure OpenAI clients.
- Anthropic and Claude calls.
- Gemini and Google Generative AI calls.
- Hugging Face pipelines.
- SentenceTransformer model loading and encoding.
- PyTorch and TensorFlow inference.
- Amazon Bedrock invocation.
- Ollama chat and embedding calls.
- LangChain and LlamaIndex chains.
- Prompt construction.
- Embeddings.
- Vector database similarity search.
- RAG chains.
- Agent executors.
- CrewAI and LangGraph examples.
- MCP servers and clients.
- JavaScript and TypeScript model calls.

Negative examples intentionally contain confusing AI terminology without actual AI implementation:

- TODO comments about adding AI later.
- README statements about artificial intelligence.
- Generic `Model` and `UserModel` classes.
- Database models.
- `embedding_dimension` fields.
- Vector geometry examples.
- Documentation-only mentions of GPT, Claude, Gemini, RAG, or OpenAI.
- CI/CD pipelines unrelated to model inference.
- Human prompt or survey text.
- Planned integrations.
- Configuration names that are not used for AI.

The dataset is a development dataset, not a production-grade benchmark. A larger labeled collection of real repositories would be needed to estimate real-world performance.

### 4.3 Training Script

The training script is:

```text
src/train_ai_classifier.py
```

It uses:

- pandas for CSV loading.
- `train_test_split` from scikit-learn.
- Stratification to preserve the positive/negative ratio in both sets.
- `TfidfVectorizer` for text feature extraction.
- `LogisticRegression` for binary classification.
- `Pipeline` to keep feature extraction and classification together.
- `joblib` to save the trained pipeline.

The command is:

```bash
python src/train_ai_classifier.py
```

The training process is:

1. Read the CSV with pandas.
2. Verify that the columns are exactly `text` and `label`.
3. Verify that both labels exist.
4. Split the dataset into training and test subsets.
5. Use stratification so both subsets contain both classes.
6. Fit the TF-IDF and Logistic Regression pipeline on the training set.
7. Predict labels for the test set.
8. Print evaluation metrics.
9. Create the `models` directory if necessary.
10. Save the complete pipeline with joblib.

The training/test split uses:

```python
train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)
```

The fixed random state makes the local evaluation reproducible.

### 4.4 Why TF-IDF Is Used

TF-IDF means Term Frequency-Inverse Document Frequency. It converts text into numerical features based on how important pieces of text are within the dataset.

This project uses character-level TF-IDF with character word boundaries and n-grams from 3 to 5 characters:

```python
TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    sublinear_tf=True,
)
```

Character n-grams are useful for short code snippets because code contains distinctive fragments and punctuation. Examples include:

- `openai`
- `client.`
- `model=`
- `.create(`
- `embed`
- `encode(`
- `invoke`
- `pipeline(`
- `gpt-`
- `claude`

A word-only model can struggle with a one-line code snippet because there are very few words and many meaningful signals are embedded in punctuation and identifiers. Character n-grams preserve more of the structure of code.

TF-IDF is lightweight, local, fast, and understandable for a student project. It does not understand code in the same way a large language model would, but it can learn repeated patterns from labeled examples.

### 4.5 Why Logistic Regression Is Used

Logistic Regression is a suitable first classifier because:

- It is simple to understand.
- It trains quickly on a small dataset.
- It works well with sparse TF-IDF vectors.
- It produces class probabilities.
- Its probabilities can be used with a conservative threshold.
- It is easier to debug than a complex neural model.
- It does not require an external AI API.

The classifier does not simply return a hard label. It estimates the probability that a snippet belongs to the `REAL_AI_USAGE` class.

For example:

```text
real_ai_probability = 0.91
```

means the model estimates a high likelihood of real AI usage, although it is still not a proof of runtime behavior.

### 4.6 Why a Confidence Threshold Is Used

The model does not automatically confirm every snippet with a probability greater than 0.5.

The default threshold is:

```python
AI_USAGE_THRESHOLD = 0.75
```

The decision logic is:

- Probability at or above `0.75`: `REAL_AI_USAGE`.
- Probability from `0.50` up to but below `0.75`: `UNCERTAIN`.
- Probability below `0.50`: `NOT_AI_USAGE`.

The `is_ai_usage` field is only `True` when the positive probability reaches the configured threshold.

This conservative behavior matters in AI governance because false positives can create unnecessary compliance reviews and false confidence in repository findings. The threshold can be changed from the command line:

```bash
python src/ai_classifier.py "snippet" --threshold 0.85
```

The threshold is configurable in the `AIUsageClassifier` constructor as well.

### 4.7 Inference Module

The inference wrapper is:

```text
src/ai_classifier.py
```

The main class is:

```python
AIUsageClassifier(model_path, threshold)
```

It loads the saved joblib pipeline and exposes:

```python
predict_proba(text)
predict(text)
```

`predict_proba` returns both probabilities:

```json
{
  "not_ai_usage": 0.08,
  "real_ai_usage": 0.92
}
```

`predict` returns a structured result:

```json
{
  "is_ai_usage": true,
  "confidence": 0.92,
  "real_ai_probability": 0.92,
  "threshold": 0.75,
  "status": "REAL_AI_USAGE"
}
```

The CLI demonstration is:

```bash
python src/ai_classifier.py "from openai import OpenAI"
```

Expected behavior is a positive result with a confidence value.

A negative example is:

```bash
python src/ai_classifier.py "# TODO: add AI later"
```

Expected behavior is `AI usage: False`.

### 4.8 Classifier and Detector Integration

The classifier is not run independently on every line in a repository scan.

The integration is:

1. The scanner reads a supported file.
2. The rule detector examines each line.
3. If no AI rule matches, the line is ignored by the ML layer.
4. If a rule matches, the line becomes a candidate snippet.
5. The candidate snippet is passed to `AIUsageClassifier.predict`.
6. If the result reaches the threshold, an `AIFinding` is created.
7. The finding preserves the rule, evidence, line number, and confidence.
8. If the result does not reach the threshold, that candidate is not included as a validated finding.

The detector automatically loads:

```text
models/ai_usage_classifier.joblib
```

when the artifact exists.

If the artifact does not exist, the detector retains a rule-only fallback so the scanner can still operate and produce unvalidated candidate evidence. Training the model is therefore recommended before relying on validated findings.

The detector adds these fields to confirmed findings:

```json
{
  "trigger_rule": "Repository contains a model invocation or inference call.",
  "classifier_confidence": 0.94,
  "classifier_status": "REAL_AI_USAGE"
}
```

This preserves the distinction between:

- What caused the line to be considered a candidate.
- What the classifier concluded about the candidate.
- How confident the classifier was.

### 4.9 Interpreting the Reported Metrics

The latest local evaluation was approximately:

- Accuracy: 0.97.
- Precision: 0.97.
- Recall: 0.97.
- F1 score: 0.97.

These numbers are calculated on the held-out portion of the included synthetic dataset.

Accuracy is the fraction of all test examples classified correctly.

Precision answers:

> When the classifier says a snippet is real AI usage, how often is that decision correct?

Precision is especially important because false positives can trigger unnecessary governance investigation.

Recall answers:

> Of the snippets that really represent AI usage, how many did the classifier find?

Recall is important because false negatives could allow real AI implementation to escape review.

F1 is the harmonic mean of precision and recall. It provides a combined measure when both false positives and false negatives matter.

The metrics do not prove that the system will achieve the same results on arbitrary public repositories. The examples are manually written and are much smaller and cleaner than real-world repositories. A future evaluation should use a separately labeled collection of real repository snippets.

---

## 5. CLI and Web Application

### 5.1 Command-Line Scanner

The main CLI is:

```text
src/main.py
```

Run it with:

```bash
python src/main.py 'https://github.com/owner/repository'
```

For JSON output:

```bash
python src/main.py 'https://github.com/owner/repository' --json
```

The CLI uses the shared `scan_repository_url` service. It clones the repository, scans supported files, runs rule detection and ML validation, and prints the resulting profile.

### 5.2 Shared Application Service

`src/service.py` centralizes the scan workflow so the CLI and browser API behave consistently.

The scan-only workflow is:

```text
scan_repository_url(repository_url)
    -> clone_repository
    -> scan_repository
    -> detect_ai_usage
    -> RepositoryAIProfile
```

The indexing workflow is:

```text
scan_and_index_repository(repository_url)
    -> scan_repository_url
    -> embed_findings
    -> index_profile
```

### 5.3 Local Web Server

The local web server is:

```text
src/server.py
```

Start it with:

```bash
python src/server.py
```

It runs at:

```text
http://127.0.0.1:8000
```

The server uses Python's standard-library `http.server` module.

Available endpoints:

#### `GET /`

Serves the browser interface from `src/web/index.html`.

#### `GET /api/health`

Returns:

```json
{"status": "ok"}
```

#### `POST /api/scan`

Receives:

```json
{
  "repository_url": "https://github.com/owner/repository"
}
```

Returns a serialized `RepositoryAIProfile`.

#### `POST /api/configure`

Receives the runtime indexing settings:

```json
{
  "openai_api_key": "sk-...",
  "database_url": "postgresql://...",
  "embedding_model": "text-embedding-3-small"
}
```

The credentials are stored in process memory only. They are not written to disk, returned by the API, or included in scan findings.

#### `POST /api/scan-index`

Receives a repository URL after configuration. It scans the repository, embeds the validated findings, and inserts them into PostgreSQL/pgvector.

It returns the profile and the number of indexed findings.

### 5.4 Browser Interface

The frontend is a single HTML file with embedded CSS and JavaScript:

```text
src/web/index.html
```

The interface includes:

- GitHub repository URL input.
- Scan-only button.
- OpenAI API key field.
- PostgreSQL URL field.
- Embedding model field.
- Runtime configuration button.
- Scan-and-index button.
- Loading state.
- Error state.
- AI detected summary.
- Provider count.
- Model count.
- Evidence count.
- Provider chips.
- Feature chips.
- Evidence register.
- File path and line number display.
- Original evidence text.
- Rule explanation.
- Classifier status and confidence in the returned data.

The OpenAI key is entered into a password field and is not rendered back to the user after submission.

---

## 6. Optional OpenAI Embedding and pgvector Layer

The ML classifier and the OpenAI embedding layer serve different purposes.

### Local classifier

The local classifier answers:

> Does this candidate snippet look like real AI implementation?

It uses:

- pandas
- scikit-learn
- TF-IDF
- Logistic Regression
- joblib

It does not require an OpenAI API key.

### OpenAI embedding layer

The embedding layer answers a future retrieval question:

> Which policy documents or governance concepts are semantically related to this finding?

It is used only when the user explicitly selects the indexing flow and supplies an OpenAI API key.

The embedding module is:

```text
src/embeddings.py
```

It creates a text representation of each finding containing:

- Category.
- Technology.
- File path.
- Evidence.
- Explanation.

That structured text is sent to the OpenAI embeddings endpoint using the configured embedding model.

The default model is:

```text
text-embedding-3-small
```

The OpenAI API key is not used by the local classifier. It is only used to generate embeddings during indexing.

### PostgreSQL/pgvector storage

The vector store is:

```text
src/vector_store.py
```

It creates the `vector` extension and a table called:

```text
ai_governance_findings
```

The table stores:

- Repository URL.
- File path.
- Category.
- Detected technology.
- Evidence.
- Explanation.
- Line number.
- JSON metadata.
- Vector embedding.
- Creation timestamp.

The current schema declares:

```sql
embedding vector(1536)
```

This matches the default `text-embedding-3-small` embedding dimension.

The table also creates an IVFFlat cosine-similarity index for future semantic search.

### Local database setup

The optional Docker Compose file is:

```text
docker-compose.yml
```

It uses the pgvector PostgreSQL image:

```text
pgvector/pgvector:pg16
```

Start it with:

```bash
docker compose up -d postgres
```

The local development connection string is:

```text
postgresql://governance:governance-local-only@127.0.0.1:5432/governance
```

These credentials are intended only for local development and should not be used in production.

---

## 7. Security and Privacy Boundaries

The scanner performs repository cloning and analysis locally.

The scan-only path sends no repository content to external AI services.

The optional indexing path sends only structured finding text to the OpenAI embeddings API. This happens only after the user explicitly configures indexing and chooses the scan-and-index workflow.

The current runtime configuration stores:

- OpenAI API key.
- PostgreSQL connection URL.
- Embedding model name.

These values remain in server memory for the lifetime of the running process. They are not:

- Saved to a file.
- Added to Git.
- Returned in API responses.
- Stored in the finding metadata.
- Displayed after configuration.

A production version would need stronger secret management, authentication, authorization, HTTPS, audit logging, rate limiting, and careful handling of private repository credentials.

---

## 8. Installation and Usage

### Install dependencies

Activate the virtual environment and install the project dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The important Python packages are:

- `pandas`
- `scikit-learn`
- `joblib`
- `openai`
- `psycopg[binary]`

### Train the local classifier

```bash
python src/train_ai_classifier.py
```

This creates or replaces:

```text
models/ai_usage_classifier.joblib
```

### Test individual snippets

```bash
python src/ai_classifier.py "from openai import OpenAI"
python src/ai_classifier.py "client.responses.create(model='gpt-5', input=prompt)"
python src/ai_classifier.py "# TODO: add AI later"
python src/ai_classifier.py "model = UserModel()"
```

### Run the CLI repository scanner

```bash
python src/main.py 'https://github.com/owner/repository'
```

Use quotes around URLs containing `?` or `&` in zsh.

### Run the web interface

```bash
python src/server.py
```

Then open:

```text
http://127.0.0.1:8000
```

### Run tests

```bash
pytest -q
```

---

## 9. Current Validation Results

The project has tests covering:

- OpenAI SDK imports.
- Chat completion calls.
- SentenceTransformer encoding.
- Transformers pipelines.
- Bedrock invocation.
- TODO comments.
- Database model names.
- Documentation-only AI language.
- Embedding dimension fields.
- Generic user model classes.
- Configurable confidence thresholds.

The current classifier test suite passes 11 tests.

The local training evaluation produced approximately:

```text
Accuracy: 0.97
Precision: 0.97
Recall: 0.97
F1 score: 0.97
```

The dataset check confirms:

```text
286 total examples
143 positive examples
143 negative examples
```

These values should be presented in a PDF as development validation results, not as a guarantee of production performance.

---

## 10. Important Limitations

### The classifier is not a code-understanding model

TF-IDF and Logistic Regression learn statistical patterns from the dataset. They do not execute code or understand the full meaning of a repository.

### The dataset is manually authored

The training data is realistic but small compared with the variety of production repositories. It should be expanded with labeled examples from real projects.

### A provider import is not proof of runtime execution

An import may be unused. A model call may be inside dead code or a test. A dependency may be installed but never used.

### The detector is line-oriented

Some AI implementations span multiple lines. A future version should use context windows around a candidate, function-level analysis, import graphs, dependency analysis, and call-site relationships.

### The threshold is not a formal probability guarantee

The Logistic Regression probability is a model score. It is not automatically calibrated to represent a true real-world probability.

### There is no policy evaluation yet

The system does not determine whether an implementation violates company policy. It only generates and optionally indexes AI usage evidence.

### There is no full execution analysis yet

The scanner does not run repository code. It does not verify network calls, runtime configuration, or whether a detected model invocation is reachable during application execution.

### The vector index is only a storage foundation

The pgvector layer stores semantic representations, but policy documents, retrieval logic, compliance reasoning, and remediation generation are not yet implemented.

---

## 11. Future Roadmap

### Detection quality

- Add confidence calibration.
- Add more labeled real-world repositories.
- Track false positives and false negatives.
- Add separate validation and evaluation datasets.
- Use repository context rather than isolated lines.
- Detect whether dependencies are actually imported.
- Distinguish production code from tests, documentation, and examples.
- Add language-aware parsing for Python, JavaScript, TypeScript, Java, and Go.

### Better ML modeling

- Compare word-level, character-level, and combined TF-IDF features.
- Test linear SVM, calibrated classifiers, and gradient-boosted models.
- Measure precision-recall curves.
- Tune the threshold against governance review costs.
- Calibrate probabilities using a held-out calibration set.
- Add explainability showing the most influential features.
- Consider a local code-aware model only after collecting a sufficiently large dataset.

### Repository analysis

- Build import and dependency graphs.
- Associate configuration values with client construction.
- Trace model calls through functions.
- Inspect environment variable use.
- Detect whether a provider client is instantiated and invoked.
- Use context windows instead of only individual lines.
- Track whether the evidence appears in production code.

### Governance retrieval

- Load company AI policies.
- Chunk and embed policy documents.
- Store policies in pgvector.
- Retrieve policy passages related to each validated finding.
- Preserve policy citations and evidence links.
- Add remediation recommendations.

### Governance agent

A future governance agent may combine:

```text
Validated AI finding
        |
        v
Related company policy passages
        |
        v
Policy reasoning
        |
        v
PASS / WARNING / FAIL
        |
        v
Evidence and remediation
```

That future agent should receive structured evidence and retrieved policies rather than raw repository contents whenever possible.

---

## 12. Suggested PDF Structure

For a polished PDF, organize this material into the following sections:

1. Title page: AI Governance Repository Scanner.
2. Executive summary.
3. Problem statement.
4. System architecture diagram.
5. Repository acquisition and file scanning.
6. Rule-based candidate detection.
7. Machine-learning validation layer.
8. Training dataset design.
9. TF-IDF feature extraction.
10. Logistic Regression classifier.
11. Confidence threshold and uncertainty handling.
12. Structured findings and evidence preservation.
13. CLI and browser interface.
14. OpenAI embedding boundary.
15. PostgreSQL/pgvector storage.
16. Security and secret handling.
17. Installation and usage commands.
18. Tests and evaluation results.
19. Current limitations.
20. Future roadmap.
21. Final architecture diagram.

The most important message for readers is that the local ML classifier improves candidate validation, while the OpenAI API key and pgvector system are separate semantic-indexing infrastructure. The OpenAI key is not used to train or classify snippets. The local classifier is responsible for the `REAL_AI_USAGE` versus `NOT_AI_USAGE` decision, subject to its threshold and training data limitations.
