"""Application service shared by the CLI and web API."""

from dataclasses import dataclass
from pathlib import Path

from ai_detector import detect_ai_usage
from embeddings import embed_findings
from models import RepositoryAIProfile
from repo_loader import RepositoryError, clone_repository
from runtime_config import get_config
from scanner import scan_repository
from vector_store import index_profile_with_ids


def scan_repository_url(repository_url: str) -> RepositoryAIProfile:
    """Clone, scan, and detect AI usage for one repository URL."""
    with clone_repository(repository_url) as checkout_path:
        files = list(scan_repository(Path(checkout_path)))
        if not files:
            raise RepositoryError("Repository contains no readable files in the supported scan scope.")
        return detect_ai_usage(files, repository_url)


@dataclass(frozen=True)
class IndexedScan:
    """A scanned profile plus where its findings were stored."""

    profile: RepositoryAIProfile
    scan_id: str
    finding_ids: list[int]


def scan_and_index(repository_url: str) -> IndexedScan:
    """Scan a repository, embed its findings locally, and persist them under a new scan_id."""
    profile = scan_repository_url(repository_url)
    config = get_config()
    embeddings = embed_findings(profile.findings, config)  # one batched local call set
    result = index_profile_with_ids(profile, embeddings, config)
    return IndexedScan(profile=profile, scan_id=result.scan_id, finding_ids=result.finding_ids)


def scan_and_index_repository(repository_url: str) -> tuple[RepositoryAIProfile, int]:
    """Scan and index a repository, returning the profile and the number of stored findings."""
    indexed = scan_and_index(repository_url)
    return indexed.profile, len(indexed.finding_ids)
