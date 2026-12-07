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
    confidence_tier: Optional[str] = None  # HIGH_CONFIDENCE, LOW_CONFIDENCE or UNVALIDATED
    requires_manual_verification: bool = False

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

    @property
    def high_confidence_count(self) -> int:
        return sum(1 for finding in self.findings if finding.confidence_tier == "HIGH_CONFIDENCE")

    @property
    def manual_verification_count(self) -> int:
        return sum(1 for finding in self.findings if finding.requires_manual_verification)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["findings"] = [finding.to_dict() for finding in self.findings]
        result["high_confidence_count"] = self.high_confidence_count
        result["manual_verification_count"] = self.manual_verification_count
        return result