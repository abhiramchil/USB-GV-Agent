"""Data models returned by the repository AI scanner."""

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class AIFinding:
    """One piece of local evidence that a repository uses AI technology."""

    file_path: str
    category: str
    detected_technology: str
    evidence: str
    explanation: str
    line_number: Optional[int] = None
    line_end: Optional[int] = None
    trigger_rule: Optional[str] = None
    classifier_confidence: Optional[float] = None
    classifier_status: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepositoryAIProfile:
    """Structured summary suitable for a later policy evaluation stage."""

    repository: str
    uses_ai: bool = False
    providers: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    ai_features: list[str] = field(default_factory=list)
    findings: list[AIFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["findings"] = [finding.to_dict() for finding in self.findings]
        return result