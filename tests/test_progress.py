from __future__ import annotations

import io

from gfm_agb.progress import Progress, format_duration, format_size


def test_sizes_and_durations() -> None:
    assert format_size(115_300_000) == "115.3 MB"
    assert format_size(5_900_000_000) == "5.90 GB"
    assert format_size(1_470_000_000, 5_900_000_000) == "1.47 GB"
    assert format_size(450_000_000, 5_900_000_000) == "0.45 GB"
    assert format_size(8_300) == "8.3 kB"
    assert format_size(4_000, 8_300) == "4.0 kB"
    assert format_duration(42) == "42 s"
    assert format_duration(21 * 60 + 10) == "21 min"
    assert format_duration(2 * 3600 + 5 * 60) == "2 h 5 min"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_progress_line() -> None:
    clock = _Clock()
    progress = Progress("s1_test.tar.gz", 2_300_000_000, stream=io.StringIO(), clock=clock)
    clock.now = 100.0
    progress.update(350_000_000)
    assert progress.line() == (
        "  s1_test.tar.gz [###-----------------]  15%  0.35 of 2.30 GB  3.5 MB/s  9 min left"
    )


def test_progress_without_terminal_writes_every_ten_percent() -> None:
    clock = _Clock()
    out = io.StringIO()
    progress = Progress("a.tar.gz", 1000, stream=out, clock=clock)
    for done in range(0, 1001, 50):
        clock.now += 1
        progress.update(done)
    progress.finish()
    lines = out.getvalue().splitlines()
    assert len(lines) == 10
    assert lines[-1].startswith("  a.tar.gz [####################] 100%")
    assert lines[-1].endswith("on average")
    assert "\r" not in out.getvalue()


def test_progress_in_terminal_redraws_one_line() -> None:
    clock = _Clock()
    out = _Terminal()
    progress = Progress("a.tar.gz", 10**8, stream=out, clock=clock)
    for done in range(0, 10**8 + 1, 10**7):
        clock.now += 1
        progress.update(done)
    progress.finish()
    text = out.getvalue()
    assert text.count("\n") == 1 and text.endswith("\n")
    assert text.count("\r") >= 10
    assert text.isascii()


def test_final_line_shows_average_speed() -> None:
    clock = _Clock()
    out = io.StringIO()
    progress = Progress("x.tar.gz", 3 * 10**9, stream=out, clock=clock)
    clock.now = 990.0
    progress.update(2_900_000_000)
    clock.now = 1000.0
    progress.update(3 * 10**9)
    assert progress.line() == "  x.tar.gz [####################] 100%  3.00 of 3.00 GB  10.0 MB/s"
    progress.finish()
    assert out.getvalue().splitlines()[-1] == (
        "  x.tar.gz [####################] 100%  3.00 of 3.00 GB  3.0 MB/s on average"
    )


def test_progress_of_counted_items() -> None:
    clock = _Clock()
    out = io.StringIO()
    progress = Progress("lp_1", 2773, stream=out, clock=clock, unit="tiles")
    clock.now = 20.0
    progress.update(1000)
    assert progress.line() == (
        "  lp_1 [#######-------------]  36%  1000 of 2773 tiles  50.0 tiles/s  35 s left"
    )
    clock.now = 50.0
    progress.update(2773)
    progress.finish()
    assert out.getvalue().splitlines()[-1].endswith("2773 of 2773 tiles  55.5 tiles/s on average")


def test_progress_without_size() -> None:
    clock = _Clock()
    progress = Progress("a.zip", None, stream=io.StringIO(), clock=clock)
    clock.now = 2.0
    progress.update(4_000_000)
    assert progress.line() == "  a.zip: 4.0 MB  2.0 MB/s"
