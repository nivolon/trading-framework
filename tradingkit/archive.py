"""
tradingkit.archive — files fetched from the internet for the application that asks, such
as an exchange's public history archives. It runs in a worker with network access, via
executor.call(network=True), so the process that asks needs none; what the file means is
the asker's business.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from urllib.parse import urlparse


def fetch(url: str, timeout: float = 300.0, max_bytes: int = 1 << 30) -> bytes:
    """The bytes at an http(s) `url`. A missing file raises FileNotFoundError, a file over
    `max_bytes` ValueError."""
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http and https files are fetched, not {url!r}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise FileNotFoundError(f"No file at {url}") from exc
        raise
    if len(data) > max_bytes:
        raise ValueError(f"{url} is larger than {max_bytes} bytes")
    return data


__all__ = ["fetch"]
