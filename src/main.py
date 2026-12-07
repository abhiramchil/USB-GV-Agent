"""Command-line entry point for the AI Governance Repository Scanner."""

import argparse
import json

from models import RepositoryAIProfile
from repo_loader import RepositoryError
from service import scan_repository_url


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Detect AI usage in a Git repository.")
	parser.add_argument("repository_url", help="URL of the Git repository to scan")
	parser.add_argument("--json", action="store_true", dest="as_json", help="Print the complete profile as JSON")
	return parser


def print_summary(profile: RepositoryAIProfile) -> None:
	print(f"Repository: {profile.repository}")
	print(f"AI detected: {'yes' if profile.uses_ai else 'no'}")
	print(f"Providers: {', '.join(profile.providers) or 'none'}")
	print(f"Models: {', '.join(profile.models) or 'none'}")
	print(f"AI features: {', '.join(profile.ai_features) or 'none'}")
	print(f"Findings: {len(profile.findings)} ({profile.high_confidence_count} high confidence, {profile.manual_verification_count} need manual verification)")
	for finding in profile.findings:
		location = f"{finding.file_path}:{finding.line_number or '?'}"
		score = f"{finding.classifier_confidence:.2f}" if finding.classifier_confidence is not None else "n/a"
		flag = " (verify manually)" if finding.requires_manual_verification else ""
		print(f"- [{finding.category}] [{finding.confidence_tier} {score}]{flag} {location} | {finding.detected_technology}: {finding.evidence}")


def main() -> int:
	args = build_parser().parse_args()
	try:
		profile = scan_repository_url(args.repository_url)
	except RepositoryError as error:
		print(f"Error: {error}")
		return 1

	if args.as_json:
		print(json.dumps(profile.to_dict(), indent=2))
	else:
		print_summary(profile)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
