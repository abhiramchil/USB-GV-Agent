"""Repository file discovery and safe text reading."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


IGNORED_DIRECTORIES = {
	".git",
	"node_modules",
	".venv",
	"venv",
	"__pycache__",
	"dist",
	"build",
}
ALLOWED_EXTENSIONS = {
	".py",
	".js",
	".ts",
	".java",
	".go",
	".json",
	".yaml",
	".yml",
	".toml",
	".md",
}
ALLOWED_FILENAMES = {".env.example", "requirements.txt", "package.json", "Dockerfile"}
MAX_FILE_SIZE = 1_000_000


@dataclass(frozen=True)
class RepositoryFile:
	path: str
	content: str


def find_relevant_files(repository_path: Path) -> Iterator[Path]:
	"""Yield relevant files without descending into generated/vendor folders."""
	for path in repository_path.rglob("*"):
		if not path.is_file() or any(part in IGNORED_DIRECTORIES for part in path.parts):
			continue
		if path.name in ALLOWED_FILENAMES or path.suffix.lower() in ALLOWED_EXTENSIONS:
			yield path


def read_text_file(path: Path) -> str | None:
	"""Read a modest-sized UTF-8 text file, returning None for unsafe files."""
	try:
		if path.stat().st_size > MAX_FILE_SIZE:
			return None
		return path.read_text(encoding="utf-8")
	except (OSError, UnicodeDecodeError):
		return None


def scan_repository(repository_path: Path) -> Iterator[RepositoryFile]:
	"""Find and safely read files that can contain AI usage evidence."""
	for path in find_relevant_files(repository_path):
		content = read_text_file(path)
		if content is not None:
			yield RepositoryFile(path=path.relative_to(repository_path).as_posix(), content=content)
