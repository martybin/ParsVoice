"""Tests for resumable HTTP downloads against a local server."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from parsvoice.data.download import download_file

PAYLOAD = b"parsvoice-download-test-" * 1000


class _Handler(BaseHTTPRequestHandler):
    payload = PAYLOAD

    def do_GET(self) -> None:  # noqa: N802
        data = self.payload
        header = self.headers.get("Range")
        if header and header.startswith("bytes="):
            start = int(header.removeprefix("bytes=").split("-", 1)[0] or "0")
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        return


def _server() -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def test_download_can_resume_a_partial_file(tmp_path) -> None:
    server, port = _server()
    try:
        url = f"http://127.0.0.1:{port}/payload.bin"
        destination = tmp_path / "payload.bin"
        expected = hashlib.sha256(PAYLOAD).hexdigest()
        first = download_file(url, destination, expected_sha256=expected)
        assert first.skipped is False
        assert destination.read_bytes() == PAYLOAD
        destination.write_bytes(PAYLOAD[:100])
        resumed = download_file(url, destination, expected_sha256=expected)
        assert resumed.resumed is True
        assert destination.read_bytes() == PAYLOAD
        skipped = download_file(url, destination, expected_sha256=expected)
        assert skipped.skipped is True
    finally:
        server.shutdown()
