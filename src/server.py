"""Local web server for the AI Governance Repository Scanner."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from repo_loader import RepositoryError
from context_augmentation import build_context
from policy_retrieval import (
    DEFAULT_MAX_CHUNKS_PER_POLICY, DEFAULT_TOP_K, FindingNotFoundError, InvalidRetrievalRequest,
    retrieve_for_finding, retrieve_for_scan,
)
from governance_assessment import AssessmentSettings, assess_scan
from runtime_config import get_config
import threading
from service import scan_and_index, scan_repository_url
from embeddings import EmbeddingError
from vector_store import VectorStoreError


WEB_ROOT = Path(__file__).parent / "web"
FINDING_POLICIES_ROUTE = re.compile(r"^/api/scans/([^/]+)/findings/(\d+)/policies$")
SCAN_POLICIES_ROUTE = re.compile(r"^/api/scans/([^/]+)/policies$")
ASSESSMENT_ROUTE = re.compile(r"^/api/scans/([^/]+)/assessment$")
# Server-side ceilings: a browser request can lower these limits but never raise them.
MAX_ASSESSED_FINDINGS_CEILING = 10
MAX_TOTAL_TOKENS_CEILING = 100_000
# One assessment at a time, so repeated clicks cannot multiply API spend.
ASSESSMENT_LOCK = threading.Lock()


class ScannerRequestHandler(BaseHTTPRequestHandler):
    """Serve the dashboard and expose the repository scan endpoint."""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self.send_json(200, {"status": "ok"})
            return
        if parsed.path.startswith("/api/scans/"):
            self.serve_policies(parsed.path, parse_qs(parsed.query))
            return
        if self.path != "/":
            self.send_error(404, "Not found")
            return

        try:
            page = (WEB_ROOT / "index.html").read_bytes()
        except OSError:
            self.send_error(500, "Frontend is unavailable")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        if ASSESSMENT_ROUTE.match(urlparse(self.path).path):
            self.serve_assessment(ASSESSMENT_ROUTE.match(urlparse(self.path).path).group(1))
            return
        if self.path != "/api/scan":
            if self.path != "/api/scan-index":
                self.send_error(404, "Not found")
                return

        try:
            payload = self.read_json()
            repository_url = payload.get("repository_url", "")
            if not isinstance(repository_url, str):
                raise ValueError("repository_url must be a string.")
            if self.path == "/api/scan-index":
                indexed = scan_and_index(repository_url)
                profile_dict = indexed.profile.to_dict()
                for finding, finding_id in zip(profile_dict["findings"], indexed.finding_ids):
                    finding["finding_id"] = finding_id  # lets the UI request policies for each finding
                self.send_json(200, {
                    "profile": profile_dict, "indexed_findings": len(indexed.finding_ids), "scan_id": indexed.scan_id,
                })
                return
            profile = scan_repository_url(repository_url)
        except (ValueError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
            return
        except (RepositoryError, EmbeddingError, VectorStoreError) as error:
            self.send_json(422, {"error": str(error)})
            return
        except Exception:
            self.send_json(500, {"error": "Unexpected scanner error."})
            return

        self.send_json(200, profile.to_dict())

    def serve_policies(self, path: str, query: dict[str, list[str]]) -> None:
        """GET /api/scans/<scan_id>/findings/<id>/policies and GET /api/scans/<scan_id>/policies.

        Retrieval is limited to the scan in the URL and uses the embeddings stored when it was indexed.
        """
        finding_match = FINDING_POLICIES_ROUTE.match(path)
        scan_match = SCAN_POLICIES_ROUTE.match(path)
        if not finding_match and not scan_match:
            self.send_error(404, "Not found")
            return
        try:
            k = int(query.get("k", [str(DEFAULT_TOP_K)])[0])
            per_policy = int(query.get("max_chunks_per_policy", [str(DEFAULT_MAX_CHUNKS_PER_POLICY)])[0])
            floor = query.get("min_similarity", [None])[0]
            min_similarity = float(floor) if floor is not None else None
            config = get_config()
            if finding_match:
                result = retrieve_for_finding(config, int(finding_match.group(2)), finding_match.group(1), k, per_policy, min_similarity)
                self.send_json(200, {"retrieval": result.to_dict(), "context": build_context(result.finding, result)})
                return
            results = retrieve_for_scan(config, scan_match.group(1), k, per_policy, min_similarity)
            self.send_json(200, {
                "scan_id": scan_match.group(1),
                "findings": [{"finding_id": r.finding_id, "retrieval": r.to_dict(), "context": build_context(r.finding, r)} for r in results],
            })
        except FindingNotFoundError as error:
            self.send_json(404, {"error": str(error)})
        except (InvalidRetrievalRequest, ValueError) as error:
            self.send_json(400, {"error": str(error)})
        except VectorStoreError as error:
            self.send_json(422, {"error": str(error)})
        except Exception:
            self.send_json(500, {"error": "Unexpected retrieval error."})

    def serve_assessment(self, scan_id: str) -> None:
        """POST /api/scans/<scan_id>/assessment: run the LLM governance assessment for an indexed scan.

        Optional JSON body: {"max_findings": int, "finding_ids": [int]}. Limits are clamped to server ceilings.
        The API key stays server-side and is never returned.
        """
        try:
            body = self.read_json() if int(self.headers.get("Content-Length", "0")) else {}
            limit = body.get("max_findings", AssessmentSettings.max_findings)
            finding_ids = body.get("finding_ids")
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("max_findings must be an integer.")
            if finding_ids is not None and (not isinstance(finding_ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in finding_ids)):
                raise ValueError("finding_ids must be a list of integers.")
            settings = AssessmentSettings(
                max_findings=max(1, min(limit, MAX_ASSESSED_FINDINGS_CEILING)),
                max_total_tokens=min(AssessmentSettings.max_total_tokens, MAX_TOTAL_TOKENS_CEILING),
            )
            if not ASSESSMENT_LOCK.acquire(blocking=False):
                self.send_json(409, {"error": "An assessment is already running. Wait for it to finish."})
                return
            try:
                report = assess_scan(get_config(), scan_id, settings, finding_ids=finding_ids)
            finally:
                ASSESSMENT_LOCK.release()
            self.send_json(200, report)
        except FindingNotFoundError as error:
            self.send_json(404, {"error": str(error)})
        except (InvalidRetrievalRequest, ValueError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
        except VectorStoreError as error:
            self.send_json(422, {"error": str(error)})
        except Exception:
            self.send_json(500, {"error": "Unexpected assessment error."})

    def read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > 10_000:
            raise ValueError("Request is too large.")
        payload = json.loads(self.rfile.read(content_length))
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        return payload

    def send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        response = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format_string: str, *args: Any) -> None:
        print(f"[scanner] {format_string % args}")


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), ScannerRequestHandler)
    print(f"AI Governance Scanner UI: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping scanner server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()