"""Download the three pinned GGUF ranges into a caller-owned temporary file."""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import sys
import time
import urllib.request


def download(pin, target):
    repo, revision, filename, whole_digest, length, *digests = pin.read_text().splitlines()
    size = int(length)
    if size < 3 or len(digests) != 3 or not all(
        re.fullmatch(r"[0-9a-f]{64}", digest) for digest in [whole_digest, *digests]
    ):
        raise ValueError("invalid GGUF range manifest")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"

    def fetch(part):
        start = size * part // 3
        end = size * (part + 1) // 3 - 1
        request = urllib.request.Request(f"{url}?range={start}-{end}",
                                         headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=90) as response, target.open("r+b") as out:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError(f"unexpected Content-Range for GGUF part {part + 1}")
                    out.seek(start)
                    remaining = end - start + 1
                    digest = hashlib.sha256()
                    first = response.read(1)
                    if not first:
                        raise EOFError("empty GGUF range")
                    first_byte = time.monotonic()
                    out.write(first)
                    digest.update(first)
                    remaining -= 1
                    while remaining:
                        chunk = response.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise EOFError("incomplete GGUF range")
                        out.write(chunk)
                        digest.update(chunk)
                        remaining -= len(chunk)
                    if response.read(1) or digest.hexdigest() != digests[part]:
                        raise ValueError(f"GGUF range {part + 1} failed verification")
                print(f"Gemma range {part + 1}: bytes={end-start+1} retries={attempt} "
                      f"first_byte_ms={(first_byte-started)*1000:.0f} "
                      f"transfer_verify_ms={(time.monotonic()-first_byte)*1000:.0f}", flush=True)
                return
            except (OSError, EOFError, ValueError) as error:
                print(f"Gemma range {part + 1}: attempt={attempt+1} "
                      f"elapsed_ms={(time.monotonic()-started)*1000:.0f} error={type(error).__name__}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    with target.open("wb") as out:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(out.fileno(), 0, size)
        else:
            out.truncate(size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, range(3)))


if __name__ == "__main__":
    download(Path(__file__).with_name("gemma.pin"), Path(sys.argv[1]))
