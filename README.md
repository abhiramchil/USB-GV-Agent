# AI Governance Repository Scanner

This first version scans a Git repository locally and produces structured evidence of AI, ML, LLM, prompt, embedding, vector database, RAG, agent, and MCP usage. It does not send repository contents to an AI service and does not evaluate company policy compliance yet.

## Architecture

- `src/repo_loader.py` validates URLs and clones repositories into a temporary directory.
- `src/scanner.py` filters relevant source/configuration/documentation files and safely reads them.
- `src/ai_detector.py` applies an extensible registry of local regex detection rules.
- `src/models.py` defines `AIFinding` and `RepositoryAIProfile` dataclasses.
- `src/main.py` provides the command-line interface and readable or JSON output.

## Install and run

Python 3.10+ and the `git` command are required. There are no third-party Python dependencies for this version.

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
