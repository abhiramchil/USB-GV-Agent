# AI Governance Repository Scanner

This first version scans a Git repository locally and produces structured evidence of AI, ML, LLM, prompt, embedding, vector database, RAG, agent, and MCP usage. It does not send repository contents to an AI service and does not evaluate company policy compliance yet.

## Architecture

- `src/repo_loader.py` validates URLs and clones repositories into a temporary directory.
- `src/scanner.py` filters relevant source/configuration/documentation files and safely reads them.
- `src/ai_detector.py` applies an extensible registry of local regex detection rules.
- `src/models.py` defines `AIFinding` and `RepositoryAIProfile` dataclasses.
- `src/main.py` provides the command-line interface and readable or JSON output.

## Install and run

Python 3.10+ and the `git` command are required. Install the optional embedding and vector database dependencies with:

```bash
pip install -r requirements.txt
```

The scan-only workflow does not require those packages. The indexing workflow requires an accessible PostgreSQL database with the `pgvector` extension available.

For a local development database, start the included pgvector service:

```bash
docker compose up -d postgres
```

Use `postgresql://governance:governance-local-only@127.0.0.1:5432/governance` as the PostgreSQL URL in the UI. These credentials are intended only for local development.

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

For vector indexing, enter an OpenAI API key and PostgreSQL connection URL in the **Indexing connection** panel, configure the session, and select **Scan + index findings**. The backend sends only structured finding text to OpenAI's embeddings endpoint, then stores finding metadata and vectors in `ai_governance_findings`. Credentials remain in server memory only and are not written to disk or returned by the API. The default `text-embedding-3-small` model uses a 1536-dimensional pgvector column.

The checkout is deleted automatically after scanning. Files larger than 1 MB, binary files, and irrelevant directories are skipped.

## Example output

```text
Repository: https://github.com/example/example-repo
AI detected: yes
Providers: OpenAI
Models: gpt-4.1
AI features: Embeddings, RAG, Vector database
Findings: 4
- [MODEL_PROVIDER] src/assistant.py:1 | OpenAI: from openai import OpenAI
```

The JSON profile preserves file paths, line numbers, evidence, categories, and explanations for a future governance policy engine.
