from __future__ import annotations

import http.server
import threading
import time
from pathlib import Path

import pytest

from gfm_agb.data import DataError
from gfm_agb.data import download as dl
from gfm_agb.data.download import download

PAYLOAD = bytes(range(256)) * 4000


def no_log(message: str) -> None:
    pass


class _Handler(http.server.BaseHTTPRequestHandler):
    payload = b""
    honour_range = True
    status = 200
    cut = 0
    slow = 0  # number of requests answered only after a delay
    errors: list[int] = []  # status codes for the next requests, 0 for a normal answer
    ranges: list[str | None] = []

    def do_GET(self) -> None:
        # Taken before the delay, so that a late answer to an earlier test does not
        # use up the status codes of the next one.
        errors = _Handler.errors
        requested = self.headers.get("Range")
        self.ranges.append(requested)
        if _Handler.slow:
            _Handler.slow -= 1
            time.sleep(1.5)
        status = errors.pop(0) if errors else 0
        status = status or self.status
        if status != 200:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if requested and self.honour_range:
            first, last = requested.removeprefix("bytes=").split("-")
            start = int(first)
            end = int(last) + 1 if last else len(self.payload)
            body = self.payload[start:end]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(self.payload)}")
        else:
            body = self.payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # Simulates a dropped connection: fewer bytes than announced.
        self.wfile.write(body[: self.cut] if self.cut and requested != "bytes=0-0" else body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture()
def server(monkeypatch: pytest.MonkeyPatch):
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(_Handler, "payload", PAYLOAD)
    monkeypatch.setattr(_Handler, "ranges", [])
    monkeypatch.setattr(_Handler, "slow", 0)
    monkeypatch.setattr(_Handler, "errors", [])
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture()
def split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "MIN_SPLIT_SIZE", 1000)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "RETRY_WAITS", (0, 0, 0, 0, 0))


def test_download_in_two_parts(tmp_path: Path, server: str, split: None) -> None:
    path = tmp_path / "file.bin"
    download(server, path, log=no_log)
    assert path.read_bytes() == PAYLOAD
    middle = len(PAYLOAD) // 2
    assert sorted(_Handler.ranges[1:]) == [f"bytes=0-{middle - 1}",
                                           f"bytes={middle}-{len(PAYLOAD) - 1}"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file.bin"]


def test_parts_resume(tmp_path: Path, server: str, split: None) -> None:
    middle = len(PAYLOAD) // 2
    (tmp_path / "file.bin.part").write_bytes(PAYLOAD[:100_000])
    (tmp_path / "file.bin.part1").write_bytes(PAYLOAD[middle:middle + 100_000])
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert sorted(_Handler.ranges[1:]) == [f"bytes=100000-{middle - 1}",
                                           f"bytes={middle + 100000}-{len(PAYLOAD) - 1}"]
    assert messages == ["file.bin: downloading (resuming at 200.0 kB)"]


def test_interrupted_download_resumes(tmp_path: Path, server: str, split: None,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "RETRY_WAITS", ())
    monkeypatch.setattr(_Handler, "cut", 200_000)
    with pytest.raises(DataError, match="Run the command again"):
        download(server, tmp_path / "file.bin", log=no_log)
    assert (tmp_path / "file.bin.part").stat().st_size == 200_000
    assert not (tmp_path / "file.bin").exists()
    monkeypatch.setattr(_Handler, "cut", 0)
    download(server, tmp_path / "file.bin", log=no_log)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD


def test_interruptions_are_resumed_automatically(tmp_path: Path, server: str, split: None,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "cut", 200_000)
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    # Each attempt brings new data, so the count starts again.
    assert messages[1:] == ["file.bin: connection interrupted, trying again in 0 s (retry 1 of 5)"] * 2


def test_download_with_progress_goes_on(tmp_path: Path, server: str, split: None,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "cut", 10_000)
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert len(messages) > len(dl.RETRY_WAITS) + 1


def test_retries_stop_without_progress(tmp_path: Path, server: str,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "_TIMEOUT", 0.2)
    monkeypatch.setattr(_Handler, "slow", 6)
    messages: list[str] = []
    with pytest.raises(DataError, match="run the command again"):
        download(server, tmp_path / "file.bin", log=messages.append)
    assert [m.split("(")[-1] for m in messages] == [f"retry {i} of 5)" for i in range(1, 6)]


def test_server_errors_are_retried(tmp_path: Path, server: str,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "errors", [503, 502])
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert messages == ["file.bin: server error (HTTP 503), trying again in 0 s (retry 1 of 5)",
                        "file.bin: server error (HTTP 502), trying again in 0 s (retry 2 of 5)",
                        "file.bin: downloading"]


def test_server_error_during_parts_is_resumed(tmp_path: Path, server: str, split: None,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "errors", [0, 500])
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert messages == ["file.bin: downloading",
                        "file.bin: server error (HTTP 500), trying again in 0 s (retry 1 of 5)"]


def test_lasting_server_error(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "status", 504)
    messages: list[str] = []
    with pytest.raises(DataError, match=r"HTTP 504 \(server error\).*The download resumes"):
        download(server, tmp_path / "file.bin", log=messages.append)
    assert len(messages) == 5


def test_other_server_errors_are_not_retried(tmp_path: Path, server: str,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "status", 501)
    messages: list[str] = []
    with pytest.raises(DataError, match="HTTP 501"):
        download(server, tmp_path / "file.bin", log=messages.append)
    assert messages == []


def test_single_connection_resumes_short_response(tmp_path: Path, server: str,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "cut", 400_000)
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert _Handler.ranges[1:] == [None, "bytes=400000-", "bytes=800000-"]
    assert len(messages) == 3


def test_no_answer_to_the_first_request_is_retried(tmp_path: Path, server: str,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "_TIMEOUT", 0.5)
    monkeypatch.setattr(_Handler, "slow", 1)
    messages: list[str] = []
    download(server, tmp_path / "file.bin", log=messages.append)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert messages[0].startswith("file.bin: connection interrupted, trying again")
    assert messages[1] == "file.bin: downloading"


def test_longer_first_part_from_single_download(tmp_path: Path, server: str, split: None) -> None:
    (tmp_path / "file.bin.part").write_bytes(PAYLOAD[:900_000])
    download(server, tmp_path / "file.bin", log=no_log)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert len(_Handler.ranges) == 2  # probe and the second part only


def test_small_file_resumes_over_one_connection(tmp_path: Path, server: str) -> None:
    (tmp_path / "file.bin.part").write_bytes(PAYLOAD[:300_000])
    download(server, tmp_path / "file.bin", log=no_log)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert _Handler.ranges[1:] == ["bytes=300000-"]


def test_server_without_ranges(tmp_path: Path, server: str, split: None,
                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "honour_range", False)
    (tmp_path / "file.bin.part").write_bytes(b"x" * 1000)
    download(server, tmp_path / "file.bin", log=no_log)
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD
    assert _Handler.ranges[1:] == [None]


def test_too_many_requests(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "status", 429)
    with pytest.raises(DataError, match="HTTP 429.*run the command again"):
        download(server, tmp_path / "file.bin", log=no_log)


def test_http_error(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Handler, "status", 404)
    with pytest.raises(DataError, match="HTTP 404"):
        download(server, tmp_path / "file.bin", log=no_log)


def test_no_connection(tmp_path: Path, server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "_TIMEOUT", 5)
    messages: list[str] = []
    with pytest.raises(DataError, match="Check the internet connection"):
        download("http://127.0.0.1:9/file", tmp_path / "file.bin", log=messages.append)
    assert messages == []  # no retries without a first connection


def test_local_file_url(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(PAYLOAD)
    download(source.resolve().as_uri(), tmp_path / "copy.bin", log=no_log)
    assert (tmp_path / "copy.bin").read_bytes() == PAYLOAD
