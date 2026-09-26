"""Application service shared by the CLI and web API."""

from pathlib import Path

from ai_detector import detect_ai_usage
from models import RepositoryAIProfile
from repo_loader import RepositoryError, clone_repository
from scanner import scan_repository


def scan_repository_url(repository_url: str) -> RepositoryAIProfile:
    """Clone, scan, and detect AI usage for one repository URL."""
    with clone_repository(repository_url) as checkout_path:
        files = list(scan_repository(Path(checkout_path)))
        if not files:
            raise RepositoryError("Repository contains no readable files in the supported scan scope.")
        return detect_ai_usage(files, repository_url)