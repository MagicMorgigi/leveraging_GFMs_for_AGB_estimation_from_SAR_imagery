"""Progress bar for long operations: downloads (bytes) or counted items (e.g. tiles)."""

from __future__ import annotations

import sys
import time
from typing import Callable, TextIO


def format_size(n: float, unit_of: float | None = None) -> str:
    """Size in decimal units (kB, MB, GB), the unit chosen by ``unit_of`` (default ``n``)."""
    scale = n if unit_of is None else unit_of
    if scale >= 10**9:
        return f"{n / 10**9:.2f} GB"
    if scale >= 10**6:
        return f"{n / 10**6:.1f} MB"
    return f"{n / 10**3:.1f} kB"


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{max(int(seconds), 1)} s"
    if seconds < 3600:
        return f"{round(seconds / 60)} min"
    hours, rest = divmod(round(seconds / 60), 60)
    return f"{hours} h {rest} min"


class Progress:
    """Progress bar of one download (bytes) or of counted items (``unit``, e.g. "tiles").

    In a terminal the line is redrawn in place. Otherwise (e.g. output to a log
    file) one line is written per 10 percent. While running, the speed is that
    of the last WINDOW seconds, and the final line shows the average.
    """

    WIDTH = 20
    WINDOW = 10.0

    def __init__(self, name: str, total: int | None, done: int = 0,
                 stream: TextIO | None = None, clock: Callable[[], float] = time.monotonic,
                 unit: str | None = None):
        self.name = name
        self.unit = unit
        self.total = total
        self.done = done
        self.stream = stream if stream is not None else sys.stderr
        self.clock = clock
        self.terminal = self.stream.isatty()
        self.samples = [(clock(), done)]
        self.start = self.samples[0]
        self.last_draw = float("-inf")
        self.last_step = done * 10 // total if total else 0
        self.width = 0

    def speed(self) -> float | None:
        """Bytes (or items) per second over the last WINDOW seconds."""
        (t0, d0), (t1, d1) = self.samples[0], self.samples[-1]
        return (d1 - d0) / (t1 - t0) if t1 > t0 else None

    def average_speed(self) -> float | None:
        (t0, d0), now = self.start, self.clock()
        return (self.done - d0) / (now - t0) if now > t0 else None

    def line(self, final: bool = False) -> str:
        speed = self.average_speed() if final else self.speed()
        if not speed:
            rate = ""
        elif self.unit is None:
            rate = f"{speed / 10**6:.1f} MB/s"
        else:
            rate = f"{speed:.1f} {self.unit}/s"
        if rate and final:
            rate += " on average"
        if not self.total:
            amount = format_size(self.done) if self.unit is None else f"{self.done} {self.unit}"
            return f"  {self.name}: {amount}  {rate}".rstrip()
        fraction = min(self.done / self.total, 1.0)
        filled = int(fraction * self.WIDTH)
        bar = "#" * filled + "-" * (self.WIDTH - filled)
        if self.unit is None:
            size = f"{format_size(self.done, self.total).split()[0]} of {format_size(self.total)}"
        else:
            size = f"{self.done} of {self.total} {self.unit}"
        left = ""
        if speed and not final and self.done < self.total:
            left = f"{format_duration((self.total - self.done) / speed)} left"
        return f"  {self.name} [{bar}] {int(fraction * 100):3d}%  {size}  {rate}  {left}".rstrip()

    def update(self, done: int) -> None:
        now = self.clock()
        self.done = done
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[1][0] >= self.WINDOW:
            self.samples.pop(0)
        if self.terminal:
            if now - self.last_draw >= 0.5:
                self._draw()
                self.last_draw = now
        elif self.total:
            step = done * 10 // self.total
            if self.last_step < step < 10:
                self.last_step = step
                self.stream.write(self.line() + "\n")
                self.stream.flush()

    def _draw(self, final: bool = False) -> None:
        text = self.line(final)
        self.stream.write("\r" + text.ljust(self.width))
        self.stream.flush()
        self.width = len(text)

    def finish(self) -> None:
        if self.terminal:
            self._draw(final=True)
            self.stream.write("\n")
        else:
            self.stream.write(self.line(final=True) + "\n")
        self.stream.flush()
