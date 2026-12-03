"""Stream-extract ONE Galar video's frames out of a remote solid 7z archive.

The Galar frame archives are 23-203 GB solid 7z files. A video that is the
first entry of a solid block can be decompressed from that block's start and
the download stopped as soon as the next video's first file appears, so the
cost is roughly that one video's compressed size.

Usage:
    python -m galar_bench.data.galar_fetch --video 21 --out C:/Users/acer/galar_data/frames
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import py7zr
from py7zr.io import Py7zIO, WriterFactory

from galar_bench.data.httpfile import HttpRangeFile
from galar_bench.logging_utils import setup_logging

log = logging.getLogger("galar_fetch")

#: video id -> figshare file id of the archive that holds it.
ARCHIVE_FOR = {
    **{v: 44724816 for v in range(1, 11)},
    **{v: 44725302 for v in range(11, 21)},
    **{v: 45258019 for v in range(21, 31)},
    **{v: 44755700 for v in range(31, 41)},
    **{v: 44809350 for v in range(41, 51)},
    **{v: 44809828 for v in range(51, 61)},
    **{v: 44724651 for v in range(61, 71)},
    **{v: 45257488 for v in range(71, 81)},
}


class StopExtraction(RuntimeError):
    pass


class _DiskWriter(Py7zIO):
    def __init__(self, path: Path, jpeg_dir: Path | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.jpeg_dir = jpeg_dir
        self.handle = open(path, "wb")
        self._size = 0

    def write(self, s):
        self._size += len(s)
        return self.handle.write(s)

    def read(self, size=None):
        return b""

    def seek(self, offset, whence=0):
        return self.handle.seek(offset, whence)

    def flush(self):
        self.handle.flush()

    def size(self):
        return self._size

    def close(self):
        if not self.handle.closed:
            self.handle.close()
            if self.jpeg_dir is not None and self.path.suffix.upper() == ".PNG" and self._size:
                # disk-saving mode: write the pipeline's JPEG cache entry, drop the PNG
                from galar_bench.pipeline.stages import jpeg_bytes
                frame = int(self.path.stem.split("_")[-1])
                self.jpeg_dir.mkdir(parents=True, exist_ok=True)
                (self.jpeg_dir / f"{frame:06d}.jpg").write_bytes(jpeg_bytes(self.path))
                self.path.unlink()


class _OneVideoFactory(WriterFactory):
    def __init__(self, video: int, out_dir: Path, source: HttpRangeFile, expected: int,
                 max_files: int | None = None, jpeg_dir: Path | None = None):
        self.max_files = max_files
        self.jpeg_dir = jpeg_dir
        self.prefix = f"{video}/"
        self.out_dir = out_dir
        self.source = source
        self.expected = expected
        self.written = 0
        self.started = time.perf_counter()

    def create(self, filename: str) -> Py7zIO:
        name = filename.replace("\\", "/")
        if not name.startswith(self.prefix):
            # First file of the next video: everything we need is on disk.
            self.source.abort_reason = f"reached {name}; stopping"
            raise StopExtraction(name)
        if self.max_files is not None and self.written >= self.max_files:
            self.source.abort_reason = f"max_files={self.max_files} reached; stopping"
            raise StopExtraction(name)
        self.written += 1
        if self.written % 500 == 0:
            elapsed = time.perf_counter() - self.started
            log.info(
                "%d/%d files, %.0f MB fetched, %.1f MB/s",
                self.written,
                self.expected,
                self.source.bytes_fetched / 1e6,
                self.source.bytes_fetched / 1e6 / max(elapsed, 1e-6),
            )
        return _DiskWriter(self.out_dir / name, self.jpeg_dir)


def fetch_video(video: int, out_root: Path, max_files: int | None = None, jpeg_only: bool = False) -> Path:
    url = f"https://ndownloader.figshare.com/files/{ARCHIVE_FOR[video]}"
    source = HttpRangeFile(url)
    archive = py7zr.SevenZipFile(source, mode="r")
    names = [e.filename.replace("\\", "/") for e in archive.list() if not e.is_directory]
    mine = [n for n in names if n.startswith(f"{video}/")]
    if not mine:
        raise SystemExit(f"video {video} not in archive {url}")
    first_index = names.index(mine[0])
    log.info(
        "archive %.1f GB, video %d: %d files, first file index %d (0 = cheap)",
        source.size / 1e9,
        video,
        len(mine),
        first_index,
    )
    if first_index != 0:
        log.warning("video is not at the start of the archive; this will stream through earlier videos")

    target_dir = out_root / str(video)
    done_marker = target_dir / ".complete"
    if done_marker.exists():
        log.info("already complete: %s", target_dir)
        return target_dir

    from galar_bench import config
    jpeg_dir = config.DATA_ROOT / "jpeg" / str(video) if jpeg_only else None
    factory = _OneVideoFactory(video, out_root, source, len(mine), max_files, jpeg_dir)
    started = time.perf_counter()
    try:
        archive.extractall(factory=factory)
    except (StopExtraction, EOFError) as stop:
        log.info("stopped early: %s", stop)
    except Exception as error:  # py7zr re-raises worker errors wrapped
        if source.abort_reason:
            log.info("stopped early: %s (%s)", source.abort_reason, type(error).__name__)
        else:
            raise
    elapsed = time.perf_counter() - started
    on_disk = sum(1 for _ in target_dir.glob("*.PNG"))
    log.info(
        "done: %d PNG on disk, %.0f MB fetched in %d requests, %.0f s",
        on_disk,
        source.bytes_fetched / 1e6,
        source.requests_made,
        elapsed,
    )
    expected_png = sum(1 for n in mine if n.upper().endswith(".PNG"))
    if jpeg_only:
        log.info("jpeg-only: %d JPEGs in %s", sum(1 for _ in jpeg_dir.glob("*.jpg")), jpeg_dir)
    elif on_disk >= expected_png:
        done_marker.write_text(f"{on_disk}\n")
    else:
        log.error("incomplete: %d of %d PNGs", on_disk, expected_png)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--max-files", type=int, default=None, help="stop after the first N files of the video")
    parser.add_argument("--jpeg-only", action="store_true",
                        help="keep only the pipeline JPEG cache (data/jpeg/<video>), delete each PNG")
    args = parser.parse_args()
    setup_logging(args.log_dir, name=f"fetch_{args.video}")
    fetch_video(args.video, args.out, args.max_files, args.jpeg_only)


if __name__ == "__main__":
    main()
