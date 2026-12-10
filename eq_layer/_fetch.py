"""Bounded HTTP downloads for corpus ingestion.

``urlopen(timeout=...)`` is a per-socket-operation timeout, not a total
deadline: a server dripping one byte at a time under the interval would
reset it forever while ``read()`` accumulates unbounded memory. These
helpers enforce both a total deadline and a hard byte cap.
"""

from __future__ import annotations

import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path


def _request(url: str, headers: Mapping[str, str] | None) -> urllib.request.Request:
    return urllib.request.Request(url, headers=dict(headers or {}))


def fetch_bytes(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 120,
    maximum: int,
) -> bytes:
    """Download ``url`` under a total deadline and a hard byte cap."""
    deadline = time.monotonic() + timeout
    chunks: list[bytes] = []
    total = 0
    with urllib.request.urlopen(_request(url, headers), timeout=timeout) as response:
        while True:
            if time.monotonic() > deadline:
                raise ValueError(f"download timed out after {timeout:g} seconds")
            chunk = response.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise ValueError(f"download exceeds hard limit of {maximum} bytes")
            chunks.append(chunk)
    return b"".join(chunks)


def download_file(
    url: str,
    dest: str | Path,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 120,
    maximum: int,
) -> int:
    """Stream ``url`` to ``dest`` under a total deadline and a hard byte cap."""
    deadline = time.monotonic() + timeout
    total = 0
    with urllib.request.urlopen(_request(url, headers), timeout=timeout) as response, \
            open(dest, "wb") as out:
        while True:
            if time.monotonic() > deadline:
                raise ValueError(f"download timed out after {timeout:g} seconds")
            chunk = response.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise ValueError(f"download exceeds hard limit of {maximum} bytes")
            out.write(chunk)
    return total
