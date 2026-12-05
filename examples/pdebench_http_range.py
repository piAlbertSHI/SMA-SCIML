"""Read selected PDEBench HDF5 ranges without downloading full archives.

The official DaRUS endpoint redirects to a temporary signed object URL. This
module follows redirects internally and never includes that URL in diagnostics.
Only HTTP 206 range responses are accepted, preventing an accidental full-file
download if the host ignores a Range request.
"""

from __future__ import annotations

from collections import OrderedDict
import io
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only HDF5 file backed by cached HTTP byte ranges."""

    def __init__(
        self,
        file_id: int,
        *,
        block_size: int = 4 * 1024 * 1024,
        cache_blocks: int = 8,
        max_fetch_bytes: int = 128 * 1024 * 1024,
        timeout: float = 30.0,
    ) -> None:
        super().__init__()
        if (file_id <= 0 or block_size < 64 * 1024 or cache_blocks < 1
                or max_fetch_bytes < block_size):
            raise ValueError("invalid remote file configuration")
        self.file_id = int(file_id)
        self.block_size = int(block_size)
        self.cache_blocks = int(cache_blocks)
        self.max_fetch_bytes = int(max_fetch_bytes)
        self.timeout = float(timeout)
        self.position = 0
        self.bytes_fetched = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.size = self._fetch_size()

    @property
    def name(self) -> str:
        return f"PDEBench-DaRUS-file-{self.file_id}"

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.position + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise ValueError("negative seek position")
        self.position = target
        return target

    def _request_range(self, start: int, end: int) -> tuple[int, bytes, str | None]:
        request = Request(
            f"https://darus.uni-stuttgart.de/api/access/datafile/{self.file_id}",
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "HRO-General-Operator-Research/1.0"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                status = int(response.status)
                if status != 206:
                    response.close()
                    raise OSError(
                        f"remote data host did not honor byte-range request (HTTP {status})"
                    )
                content_range = response.headers.get("Content-Range")
                payload = response.read(end - start + 1)
                return status, payload, content_range
        except (HTTPError, URLError, TimeoutError) as exc:
            raise OSError(f"PDEBench range request failed for byte block {start}-{end}") from exc

    def _fetch_size(self) -> int:
        status, payload, content_range = self._request_range(0, 0)
        if status != 206 or len(payload) != 1 or content_range is None:
            raise OSError("could not determine remote PDEBench file size safely")
        match = re.fullmatch(r"bytes\s+0-0/(\d+)", content_range.strip())
        if match is None:
            raise OSError("remote host returned an invalid Content-Range header")
        return int(match.group(1))

    def _block(self, block_id: int) -> bytes:
        cached = self._cache.get(block_id)
        if cached is not None:
            self._cache.move_to_end(block_id)
            return cached
        start = block_id * self.block_size
        end = min(start + self.block_size, self.size) - 1
        if start >= self.size:
            return b""
        requested_bytes = end - start + 1
        if self.bytes_fetched + requested_bytes > self.max_fetch_bytes:
            raise OSError(
                "PDEBench range-read budget reached; increase max_fetch_bytes only for a planned subset"
            )
        _, payload, content_range = self._request_range(start, end)
        expected = f"bytes {start}-{end}/{self.size}"
        if content_range is None or content_range.strip() != expected or len(payload) != end - start + 1:
            raise OSError("remote host returned an incomplete or mismatched byte range")
        self._cache[block_id] = payload
        self.bytes_fetched += len(payload)
        self._cache.move_to_end(block_id)
        while len(self._cache) > self.cache_blocks:
            self._cache.popitem(last=False)
        return payload

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            size = max(0, self.size - self.position)
        size = min(size, max(0, self.size - self.position))
        if size == 0:
            return b""
        result = bytearray()
        while size:
            block_id, offset = divmod(self.position, self.block_size)
            block = self._block(block_id)
            take = min(size, len(block) - offset)
            if take <= 0:
                break
            result.extend(block[offset:offset + take])
            self.position += take
            size -= take
        return bytes(result)

    def readinto(self, buffer: bytearray | memoryview) -> int:
        payload = self.read(len(buffer))
        buffer[:len(payload)] = payload
        return len(payload)


