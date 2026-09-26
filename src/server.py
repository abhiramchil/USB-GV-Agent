"""Local web server for the AI Governance Repository Scanner."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from repo_loader import RepositoryError
from runtime_config import configure
from service import scan_and_index_repository, scan_repository_url
from embeddings import EmbeddingError
from vector_store import VectorStoreError


WEB_ROOT = Path(__file__).parent / "web"


class ScannerRequestHandler(BaseHTTPRequestHandler):
    """Serve the dashboard and expose the repository scan endpoint."""

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self.send_json(200, {"status": "ok"})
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
        if self.path == "/api/configure":
            self.configure_runtime()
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
                profile, indexed_count = scan_and_index_repository(repository_url)
                self.send_json(200, {"profile": profile.to_dict(), "indexed_findings": indexed_count})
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

    def configure_runtime(self) -> None:
        try:
            payload = self.read_json()
            openai_api_key = payload.get("openai_api_key", "")
            database_url = payload.get("database_url", "")
            embedding_model = payload.get("embedding_model", "text-embedding-3-small")
            if not all(isinstance(value, str) for value in (openai_api_key, database_url, embedding_model)):
                raise ValueError("Configuration values must be strings.")
            if not openai_api_key.strip():
                raise ValueError("An OpenAI API key is required.")
            if not database_url.strip():
                raise ValueError("A PostgreSQL database URL is required.")
            configure(openai_api_key, database_url, embedding_model)
        except (ValueError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
            return
        self.send_json(200, {"status": "configured", "embedding_model": embedding_model})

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