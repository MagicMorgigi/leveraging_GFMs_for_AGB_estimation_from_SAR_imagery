"""Downloads over HTTP(S): two parts at once, resumable, with a progress bar.

A file is fetched in SEGMENTS parts over separate connections if the server
answers range requests (Zenodo limits the speed per connection). Each part is
written to its own ``.part`` file, so an interrupted download resumes where it
stopped. Without range requests, the file is fetched over one connection. A
connection that breaks off or times out, or a temporary server error (HTTP 500,
502, 503, 504), is tried again after the pauses in RETRY_WAITS, and the download
resumes where it stopped. Only attempts that bring no new data count, so a
download that makes progress goes on.
"""

from __future__ import annotations

import http.client
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from gfm_agb.data import DataError
from gfm_agb.progress import Progress, format_size

Log = Callable[[str], None]

SEGMENTS = 2
MIN_SPLIT_SIZE = 32 * 10**6
_CHUNK = 1 << 20
_TIMEOUT = 60
_CONTENT_RANGE = re.compile(r"bytes \d+-\d+/(\d+)")
RETRY_WAITS = (5, 15, 30, 60, 120)
_SERVER_ERRORS = (500, 502, 503, 504)


class _Interrupted(DataError):
    """The connection broke off or timed out after it was made (worth retrying)."""


class _ServerError(_Interrupted):
    """A temporary server error (worth retrying)."""

    def __init__(self, url: str, code: int) -> None:
        super().__init__(
            f"Download of {url} failed: HTTP {code} (server error). Wait a few minutes, then "
            "run the command again. The download resumes where it stopped."
        )
        self.code = code


class _NoConnection(DataError):
    """No connection could be made (retried only once a download has started)."""


def download(url: str, path: Path, log: Log = print) -> None:
    """Download ``url`` to ``path`` and resume an interrupted download if the server allows it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    best = 0  # most bytes on disk so far
    failures = 0  # failed attempts in a row without new data
    while True:
        try:
            if not parts:
                total, ranges = _probe(url)
                n = SEGMENTS if ranges and total is not None and total >= MIN_SPLIT_SIZE else 1
                parts = [_part_file(path, i) for i in range(n)]
                present = _present(parts) if ranges else 0
                best = present
                log(f"{path.name}: downloading"
                    + (f" (resuming at {format_size(present)})" if present else ""))
            if len(parts) == 1:
                _download_single(url, parts[0], path.name, ranges)
            else:
                _download_segments(url, parts, path.name, total)
            break
        except (_Interrupted, _NoConnection) as exc:
            # Without any connection (e.g. offline) the error is reported at once.
            if isinstance(exc, _NoConnection) and not parts:
                raise
            if _present(parts) > best:
                best, failures = _present(parts), 0
            if failures == len(RETRY_WAITS):
                raise
            wait = RETRY_WAITS[failures]
            failures += 1
            reason = (f"server error (HTTP {exc.code})" if isinstance(exc, _ServerError)
                      else "connection interrupted")
            log(f"{path.name}: {reason}, trying again in {wait} s "
                f"(retry {failures} of {len(RETRY_WAITS)})")
            time.sleep(wait)
    if len(parts) > 1:
        with parts[0].open("ab") as out:
            for part in parts[1:]:
                with part.open("rb") as f:
                    shutil.copyfileobj(f, out, _CHUNK)
        for part in parts[1:]:
            part.unlink()
    parts[0].replace(path)


def _part_file(path: Path, index: int) -> Path:
    return path.with_name(path.name + (".part" if index == 0 else f".part{index}"))


def _present(parts: list[Path]) -> int:
    return sum(p.stat().st_size for p in parts if p.exists())


def _open(url: str, first: int = 0, last: int | None = None):
    request = urllib.request.Request(url)
    if first or last is not None:
        request.add_header("Range", f"bytes={first}-{'' if last is None else last}")
    # A new opener per call picks up the current proxy settings from the environment.
    try:
        return urllib.request.build_opener().open(request, timeout=_TIMEOUT)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise DataError(
                f"The server limits the number of requests (HTTP 429 for {url}). "
                "Wait a few minutes, then run the command again. The download resumes "
                "where it stopped."
            ) from exc
        if exc.code in _SERVER_ERRORS:
            raise _ServerError(url, exc.code) from exc
        raise
    except urllib.error.URLError as exc:
        raise _NoConnection(_network_message(url, exc)) from exc


def _network_message(url: str, exc: BaseException) -> str:
    reason = getattr(exc, "reason", exc)
    return (
        f"Download of {url} failed ({reason}). Check the internet connection, then run "
        "the command again. The download resumes where it stopped."
    )


def _probe(url: str) -> tuple[int | None, bool]:
    """Size of the file and whether the server answers range requests."""
    try:
        with _open(url, 0, 0) as response:
            match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if getattr(response, "status", None) == 206 and match:
                return int(match.group(1)), True
            length = response.headers.get("Content-Length")
            return (int(length) if length else None), False
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # empty file
            return 0, False
        raise DataError(f"Download of {url} failed: HTTP {exc.code}.") from exc
    except (OSError, http.client.HTTPException) as exc:
        # e.g. no answer within the timeout after the connection was made
        raise _Interrupted(_network_message(url, exc)) from exc


def _download_single(url: str, part: Path, name: str, ranges: bool) -> None:
    offset = part.stat().st_size if part.exists() and ranges else 0
    progress = None
    try:
        with _open(url, offset) as response:
            if offset and getattr(response, "status", None) != 206:
                offset = 0
            length = response.headers.get("Content-Length")
            total = int(length) + offset if length else None
            progress = Progress(name, total, offset)
            with part.open("ab" if offset else "wb") as f:
                while chunk := response.read(_CHUNK):
                    f.write(chunk)
                    progress.update(progress.done + len(chunk))
    except urllib.error.HTTPError as exc:
        # 416: the range starts at the end of the file, i.e. the part file is complete.
        if not (exc.code == 416 and offset):
            raise DataError(f"Download of {url} failed: HTTP {exc.code}.") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _Interrupted(_network_message(url, exc)) from exc
    finally:
        if progress is not None:
            progress.finish()
    # http.client ends a response that the server closes early without an error.
    if progress is not None and progress.total is not None and progress.done < progress.total:
        raise _Interrupted(f"Download of {url} is incomplete. Run the command again to resume.")


def _download_segments(url: str, parts: list[Path], name: str, total: int) -> None:
    bounds = [(i * total // len(parts), (i + 1) * total // len(parts)) for i in range(len(parts))]
    done = []
    for part, (first, end) in zip(parts, bounds):
        size = part.stat().st_size if part.exists() else 0
        if size > end - first:
            # Only the first part can be longer: a prefix of the file from a
            # download over one connection.
            with part.open("r+b") as f:
                f.truncate(end - first)
            size = end - first
        done.append(size)

    errors: list[BaseException] = []
    stop = threading.Event()

    def fetch_segment(index: int) -> None:
        first, end = bounds[index]
        if done[index] == end - first:
            return
        try:
            with _open(url, first + done[index], end - 1) as response:
                if getattr(response, "status", None) != 206:
                    raise DataError(f"Download of {url} failed: the server sent the whole file "
                                    "instead of the requested part.")
                with parts[index].open("ab") as f:
                    while not stop.is_set() and (chunk := response.read(_CHUNK)):
                        f.write(chunk)
                        done[index] += len(chunk)
        except urllib.error.HTTPError as exc:
            errors.append(DataError(f"Download of {url} failed: HTTP {exc.code}."))
        except DataError as exc:
            errors.append(exc)
        except (OSError, http.client.HTTPException) as exc:
            errors.append(_Interrupted(_network_message(url, exc)))

    progress = Progress(name, total, sum(done))
    threads = [threading.Thread(target=fetch_segment, args=(i,), daemon=True)
               for i in range(len(parts))]
    for thread in threads:
        thread.start()
    try:
        while any(t.is_alive() for t in threads):
            for thread in threads:
                thread.join(timeout=0.5)
            progress.update(sum(done))
            if errors:
                stop.set()
    except KeyboardInterrupt:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)
        progress.finish()
        raise
    progress.update(sum(done))
    progress.finish()
    if errors:
        raise errors[0]
    if sum(done) != total:
        raise _Interrupted(f"Download of {url} is incomplete. Run the command again to resume.")
