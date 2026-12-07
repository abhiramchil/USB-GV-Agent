"""Environment-based configuration for local embeddings and vector indexing.

Settings come from the process environment, with ``.env`` in the project root
loaded as a fallback. Secrets are never accepted from the browser, logged, or
returned by the API.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384


@dataclass(frozen=True)
class RuntimeConfig:
    # repr=False keeps the connection string (which embeds a password) out of logs and tracebacks.
    database_url: str = field(default="", repr=False)
    embedding_model: str = EMBEDDING_MODEL_NAME
    embedding_dimensions: int = EMBEDDING_DIMENSIONS


def get_config() -> RuntimeConfig:
    """Read configuration fresh each call; existing environment variables win over .env."""
    load_dotenv(ROOT / ".env", override=False)
    return RuntimeConfig(database_url=os.environ.get("DATABASE_URL", "").strip())
