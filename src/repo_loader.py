"""Clone remote Git repositories into temporary directories."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlsplit, urlunsplit


class RepositoryError(RuntimeError):
    """Raised when a repository cannot be validated or cloned."""


def normalize_repository_url(repository_url: str) -> str:
    """Remove browser tracking parameters that are not part of a Git URL."""
    repository_url = repository_url.strip()
    if repository_url.startswith(("http://", "https://")):
        parsed_url = urlsplit(repository_url)
        return urlunsplit((parsed_url.scheme, parsed_url.netloc, parsed_url.path, "", ""))
    return repository_url


def validate_repository_url(repository_url: str) -> None:
    """Reject values that are clearly not Git repository URLs."""
    if not repository_url or not repository_url.strip():
        raise RepositoryError("Repository URL cannot be empty.")

    is_scp_style = re.match(r"^[\w.-]+@[\w.-]+:.+", repository_url) is not None
    has_supported_scheme = repository_url.startswith(("https://", "http://", "ssh://", "git://"))
    if not is_scp_style and not has_supported_scheme:
        raise RepositoryError("Repository URL must be an HTTP(S), SSH, Git, or SCP-style Git URL.")


@contextmanager
def clone_repository(repository_url: str) -> Iterator[Path]:
    """Clone a repository and remove the checkout when the context exits."""
    repository_url = normalize_repository_url(repository_url)
    validate_repository_url(repository_url)

    with tempfile.TemporaryDirectory(prefix="ai-governance-") as temporary_directory:
        checkout_path = Path(temporary_directory) / "repository"
        command = ["git", "clone", "--depth", "1", repository_url, str(checkout_path)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError as error:
            raise RepositoryError("Git is required to clone repositories.") from error

        if result.returncode != 0:
            detail = result.stderr.strip() or "unknown Git error"
            raise RepositoryError(f"Repository clone failed: {detail}")

        if not checkout_path.exists():
            raise RepositoryError("Git reported success, but no checkout was created.")
        yield checkout_path