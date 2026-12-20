"""Resumable, hash-verified downloads using only the standard library."""
from __future__ import annotations

import hashlib
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

ProgressFn = Callable[[int, int], None]  # bytes done, bytes total (0 if unknown)
CHUNK = 1 << 20
USER_AGENT = "pipeline-installer/1.0"


class DownloadError(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward the Authorization header to a different host (e.g. a CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlparse(newurl).netloc != urlparse(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_SafeRedirect)


def sha256_file(path: Path, progress: Optional[ProgressFn] = None, cancel: Optional[threading.Event] = None) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    return h.hexdigest()


def download(
    url: str,
    dest: Path,
    size: int = 0,
    sha256: str = "",
    token: str = "",
    progress: Optional[ProgressFn] = None,
    cancel: Optional[threading.Event] = None,
    retries: int = 4,
) -> Path:
    """Download `url` to `dest`, resuming a `.part` file and verifying size and SHA256 when known."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and (not size or dest.stat().st_size == size):
        if not sha256 or sha256_file(dest, cancel=cancel) == sha256:
            if progress:
                progress(dest.stat().st_size, dest.stat().st_size)
            return dest
        dest.unlink()  # present but corrupt

    part = dest.with_name(dest.name + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            _fetch(url, part, size, token, progress, cancel)
            if sha256:
                actual = sha256_file(part, cancel=cancel)
                if actual != sha256:
                    part.unlink(missing_ok=True)
                    raise DownloadError(f"Checksum mismatch for {dest.name}")
            part.replace(dest)
            return dest
        except Cancelled:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise DownloadError(
                    f"Access denied ({exc.code}) for {dest.name}. The file may need a Hugging Face account token."
                ) from exc
            if exc.code == 416:  # nothing left to fetch; let the hash check decide
                part.unlink(missing_ok=True)
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, DownloadError) as exc:
            last_error = exc
        time.sleep(min(2 ** attempt, 15))
    raise DownloadError(f"Could not download {dest.name}: {last_error}")


def _fetch(url: str, part: Path, size: int, token: str, progress: Optional[ProgressFn], cancel: Optional[threading.Event]) -> None:
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if token and urlparse(url).netloc.endswith("huggingface.co"):
        headers["Authorization"] = f"Bearer {token}"
    if have:
        headers["Range"] = f"bytes={have}-"

    with _opener.open(urllib.request.Request(url, headers=headers), timeout=60) as resp:
        if have and resp.status != 206:
            have = 0  # server ignored the range request; start over
        total = size or (int(resp.headers.get("Content-Length", 0)) + have)
        with open(part, "ab" if have else "wb") as fh:
            done = have
            while chunk := resp.read(CHUNK):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
