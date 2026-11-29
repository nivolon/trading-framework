"""Files fetched for the application, as a worker with network access does."""
from __future__ import annotations

import http.server
import threading

import pytest

from tradingkit.archive import fetch


@pytest.fixture
def server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/day.zip":
                body = b"x" * 100
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_a_file_is_fetched(server):
    assert fetch(f"{server}/day.zip") == b"x" * 100


def test_a_missing_file_says_so(server):
    with pytest.raises(FileNotFoundError, match="No file"):
        fetch(f"{server}/other.zip")


def test_a_file_over_the_limit_is_refused(server):
    with pytest.raises(ValueError, match="larger than"):
        fetch(f"{server}/day.zip", max_bytes=10)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x", "/etc/passwd"])
def test_only_http_is_fetched(url):
    with pytest.raises(ValueError, match="Only http"):
        fetch(url)
