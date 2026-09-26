"""Process-local configuration for optional embedding and vector indexing."""

from dataclasses import dataclass
import threading


@dataclass
class RuntimeConfig:
    openai_api_key: str = ""
    database_url: str = ""
    embedding_model: str = "text-embedding-3-small"


_config = RuntimeConfig()
_lock = threading.Lock()


def configure(openai_api_key: str, database_url: str, embedding_model: str) -> None:
    """Replace runtime credentials without persisting them to disk."""
    with _lock:
        _config.openai_api_key = openai_api_key.strip()
        _config.database_url = database_url.strip()
        _config.embedding_model = embedding_model.strip() or "text-embedding-3-small"


def get_config() -> RuntimeConfig:
    with _lock:
        return RuntimeConfig(
            openai_api_key=_config.openai_api_key,
            database_url=_config.database_url,
            embedding_model=_config.embedding_model,
        )