"""Structured plain-text reporting.

Writes a single human-readable log per run and mirrors it to stdout, so a
dataloader check leaves an artefact that can be diffed against the next one.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import pathlib
import platform
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

RULE = "=" * 78
THIN = "-" * 78


class Reporter:
    def __init__(self, path: os.PathLike | str, echo: bool = True,
                 title: Optional[str] = None):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w")
        self.echo = echo
        if title:
            self.banner(title)

    # -- primitives -------------------------------------------------------

    def write(self, text: str = "") -> None:
        self.fh.write(text + "\n")
        self.fh.flush()
        if self.echo:
            print(text, flush=True)

    def banner(self, title: str) -> None:
        self.write(RULE)
        self.write(title)
        self.write(RULE)

    def section(self, title: str) -> None:
        self.write("")
        self.write(THIN)
        self.write(title)
        self.write(THIN)

    def kv(self, mapping: Mapping[str, Any], width: int = 28) -> None:
        for k, v in mapping.items():
            self.write(f"  {str(k):<{width}} {v}")

    def bullet(self, text: str) -> None:
        self.write(f"  - {text}")

    def table(self, rows: Sequence[Sequence[Any]],
              headers: Sequence[str], align_right: Optional[Iterable[int]] = None) -> None:
        if not rows:
            self.write("  (empty)")
            return
        right = set(align_right or range(1, len(headers)))
        cols = [[str(h)] + [str(r[i]) for r in rows] for i, h in enumerate(headers)]
        widths = [max(len(c) for c in col) for col in cols]
        def fmt(cells):
            return "  " + "  ".join(
                (str(c).rjust(w) if i in right else str(c).ljust(w))
                for i, (c, w) in enumerate(zip(cells, widths)))
        self.write(fmt(headers))
        self.write("  " + "  ".join("-" * w for w in widths))
        for r in rows:
            self.write(fmt(r))

    def counter(self, counts: Mapping[str, int], headers=("class", "n", "share"),
                total: Optional[int] = None, limit: Optional[int] = None) -> None:
        total = total or sum(counts.values()) or 1
        items = sorted(counts.items(), key=lambda kv: -kv[1])
        if limit:
            items = items[:limit]
        rows = [[k, v, f"{100.0 * v / total:5.1f}%"] for k, v in items]
        rows.append(["TOTAL", sum(counts.values()), ""])
        self.table(rows, headers)

    def json_block(self, obj: Any, indent: int = 2) -> None:
        for line in json.dumps(obj, indent=indent, default=str).splitlines():
            self.write("  " + line)

    def code_block(self, text: str, prefix: str = "  | ", limit: Optional[int] = None) -> None:
        lines = text.splitlines() or [""]
        shown = lines[:limit] if limit else lines
        for line in shown:
            self.write(prefix + line)
        if limit and len(lines) > limit:
            self.write(prefix + f"... ({len(lines) - limit} more lines)")

    def close(self) -> None:
        self.write("")
        self.write(RULE)
        self.write(f"log written to {self.path}")
        self.write(RULE)
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self.fh.closed:
            self.close()


def env_summary() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_devices"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:                                   # pragma: no cover
        info["torch"] = f"unavailable ({e})"
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception as e:                                   # pragma: no cover
        info["transformers"] = f"unavailable ({e})"
    try:
        import PIL
        info["pillow"] = PIL.__version__
    except Exception:                                        # pragma: no cover
        pass
    for var in ("HF_HOME", "HF_HUB_OFFLINE", "SLURM_JOB_ID"):
        if os.environ.get(var):
            info[var] = os.environ[var]
    return info


def default_log_path(log_dir: os.PathLike | str, stem: str) -> pathlib.Path:
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return pathlib.Path(log_dir) / f"{stem}_{ts}.log"
