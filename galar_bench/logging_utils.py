"""Logging and lightweight profiling shared by every entry point.

``setup_logging`` writes to stderr and, when a directory is given, to
``<dir>/<name>.log``. ``Profiler`` records wall time per named block plus
call counters and token usage, and dumps them as JSON next to the run.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(log_dir: Path | None = None, name: str = "run", level: int = logging.INFO) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8"))
    logging.basicConfig(level=level, format=FORMAT, handlers=handlers, force=True)
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "openai", "py7zr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class Profiler:
    """Thread-safe wall-clock timers + counters. One instance per run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.timings: dict[str, list[float]] = defaultdict(list)
        self.counters: dict[str, float] = defaultdict(float)

    @contextmanager
    def time(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            with self._lock:
                self.timings[name].append(time.perf_counter() - start)

    def time_value(self, name: str, seconds: float) -> None:
        with self._lock:
            self.timings[name].append(seconds)

    def count(self, name: str, value: float = 1) -> None:
        with self._lock:
            self.counters[name] += value

    def summary(self) -> dict:
        with self._lock:
            return {
                "timings": {
                    name: {
                        "calls": len(values),
                        "total_s": round(sum(values), 3),
                        "mean_s": round(sum(values) / len(values), 4) if values else 0.0,
                        "max_s": round(max(values), 3) if values else 0.0,
                    }
                    for name, values in self.timings.items()
                },
                "counters": dict(self.counters),
            }

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2))
