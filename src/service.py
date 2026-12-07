"""Application service shared by the CLI and web API."""

from pathlib import Path

from ai_detector import detect_ai_usage
from embeddings import embed_findings
from models import RepositoryAIProfile
from repo_loader import RepositoryError, clone_repository
from runtime_config import get_config
from scanner import scan_repository
from vector_store import index_profile


def scan_repository_url(repository_url: str) -> RepositoryAIProfile:
    """Clone, scan, and detect AI usage for one repository URL."""
    with clone_repository(repository_url) as checkout_path:
        files = list(scan_repository(Path(checkout_path)))
        if not files:
            raise RepositoryError("Repository contains no readable files in the supported scan scope.")
        return detect_ai_usage(files, repository_url)


def scan_and_index_repository(repository_url: str) -> tuple[RepositoryAIProfile, int]:
    """Scan a repository, embed its findings locally, and persist them in pgvector."""
    profile = scan_repository_url(repository_url)
    config = get_config()
    embeddings = embed_findings(profile.findings, config)  # one batched local call set
    indexed_count = index_profile(profile, embeddings, config)
    return profile, indexed_count