"""Seekable, read-only file object over HTTP range requests.

Figshare hands out S3 presigned URLs that expire after ~10 s and refuse HEAD,
so every block is fetched through the stable ``ndownloader`` URL and the
redirect is re-resolved per request. Blocks are kept in a tiny LRU so a
sequential multi-GB stream never sits in RAM (this machine has <1 GB free).
"""

from __future__ import annotations

import io
import logging
import time
from collections import OrderedDict

import requests

log = logging.getLogger(__name__)


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 8 << 20, cache_blocks: int = 4, retries: int = 6):
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.retries = retries
        self.session = requests.Session()
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.pos = 0
        self.bytes_fetched = 0
        self.requests_made = 0
        self.abort_reason: str | None = None
        first = self._get(0, 0)
        self.size = int(first.headers["Content-Range"].split("/")[1])

    # -- io protocol -------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.abort_reason:
            raise EOFError(self.abort_reason)
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            index, offset = divmod(self.pos, self.block_size)
            chunk = self._block(index)[offset : offset + n]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    # -- internals ---------------------------------------------------------
    def _get(self, start: int, end: int) -> requests.Response:
        delay = 2.0
        for attempt in range(self.retries):
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120
                )
                if response.status_code == 206:
                    self.requests_made += 1
                    return response
                log.warning("range %d-%d -> HTTP %s", start, end, response.status_code)
            except requests.RequestException as error:
                log.warning("range %d-%d failed (%s), attempt %d", start, end, error, attempt + 1)
            time.sleep(delay)
            delay *= 2
        raise OSError(f"range request {start}-{end} failed after {self.retries} attempts")

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        data = self._get(start, end).content
        self.bytes_fetched += len(data)
        self.cache[index] = data
        while len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data
