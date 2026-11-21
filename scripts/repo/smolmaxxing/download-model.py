"""Download pinned GGUF ranges or prepare the ranges bundled into the runtime."""
import argparse
import concurrent.futures
from dataclasses import dataclass
import hashlib
import http.client
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

MIB = 1024 * 1024
RANGE_SIZE = 32 * MIB
WORKERS = 16
SEED_LIMIT = 8
SEED_BYTES = SEED_LIMIT * RANGE_SIZE
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    filename: str
    digest: str
    size: int

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"


@dataclass(frozen=True)
class Pin:
    model: Model
    workers: int
    bounds: list
    digests: list
    seeds: frozenset


def read_pin(path):
    repo, revision, filename, checksum, length, *lines = path.read_text().splitlines()
    model = Model(repo, revision, filename, checksum, int(length))
    # Legacy pins describe three evenly divided ranges.
    workers = 3
    bounds = [(model.size * i // 3, model.size * (i + 1) // 3) for i in range(3)]
    if lines and (layout := re.fullmatch(r"ranges ([1-9][0-9]*) ([1-9][0-9]*)", lines[0])):
        span, workers = map(int, layout.groups())
        lines.pop(0)
        if (model.size + span - 1) // span > len(lines):
            raise ValueError("invalid GGUF range count")
        bounds = [(start, min(start + span, model.size)) for start in range(0, model.size, span)]
    seeds = frozenset()
    if lines and lines[0].startswith("seed "):
        seeds = frozenset(lines.pop(0).split()[1:])
    if (model.size < 3 or not 1 <= workers <= 32 or len(lines) != len(bounds)
            or not all(SHA256.fullmatch(digest) for digest in [checksum, *lines])
            or not seeds.issubset(lines) or len(seeds) > SEED_LIMIT):
        raise ValueError("invalid GGUF range manifest")
    lengths = {}
    for digest, (start, stop) in zip(lines, bounds):
        if lengths.setdefault(digest, stop - start) != stop - start:
            raise ValueError("a range hash must have a consistent size")
    if sum(lengths[digest] for digest in seeds) > SEED_BYTES:
        raise ValueError("baked GGUF ranges exceed the byte budget")
    return Pin(model, workers, bounds, lines, seeds)


def copy_range(stream, out, offset, length, expected):
    out.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining:
        chunk = stream.read(min(remaining, MIB))
        if not chunk:
            raise EOFError("incomplete GGUF range")
        out.write(chunk)
        digest.update(chunk)
        remaining -= len(chunk)
    if stream.read(1) or (expected is not None and digest.hexdigest() != expected):
        raise ValueError("GGUF range failed verification")


def fetch_range(model, bounds, target, offset, expected):
    start, stop = bounds
    end = stop - 1
    for attempt in range(3):
        suffix = f"&retry={attempt}" if attempt else ""
        request = urllib.request.Request(f"{model.url}?range={start}-{end}{suffix}",
                                         headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response, target.open("r+b") as out:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{model.size}":
                    raise ValueError("unexpected GGUF Content-Range")
                copy_range(response, out, offset, stop - start, expected)
            return attempt
        except (OSError, EOFError, http.client.HTTPException, ValueError) as error:
            print(f"Gemma range {start}-{end}: attempt={attempt+1} error={type(error).__name__}", flush=True)
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def allocate(target, size):
    with target.open("wb") as out:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(out.fileno(), 0, size)
        else:
            out.truncate(size)


def download(pin, target, seed_dir=None, seed_command=None):
    pin = read_pin(pin)
    if seed_command is not None and (seed_dir is None or not pin.seeds):
        raise ValueError("preparing an image requires a directory and a pin with baked ranges")
    started = time.monotonic()
    allocate(target, pin.model.size)

    def prepare(i):
        start, stop = pin.bounds[i]
        digest = pin.digests[i]
        if seed_dir is not None and digest in pin.seeds:
            try:
                with (seed_dir / digest).open("rb") as stream, target.open("r+b") as out:
                    copy_range(stream, out, start, stop - start, digest)
                return 0, stop - start
            except FileNotFoundError:
                pass
            except (OSError, EOFError, ValueError):
                print(f"Gemma baked range {i + 1} failed verification. Fetching it again.", flush=True)
        return fetch_range(pin.model, (start, stop), target, start, digest), 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=pin.workers) as pool:
        if seed_command is None:
            results = list(pool.map(prepare, range(len(pin.bounds))))
        else:
            baked = [i for i, digest in enumerate(pin.digests) if digest in pin.seeds]
            # A slow image reserves its pinned offsets. Only a missing or
            # bad range in a successfully prepared image falls back to HTTP.
            with subprocess.Popen(seed_command) as image:
                print(f"Gemma fetching {len(pin.bounds) - len(baked)} unbaked ranges while preparing the image", flush=True)
                jobs = [pool.submit(prepare, i) for i in range(len(pin.bounds)) if i not in baked]
                if image.wait() != 0:
                    for job in jobs:
                        job.cancel()
                    raise subprocess.CalledProcessError(image.returncode, seed_command)
            jobs.extend(pool.submit(prepare, i) for i in baked)
            results = [job.result() for job in jobs]
    print(f"Gemma download: bytes={pin.model.size} ranges={len(pin.bounds)} workers={pin.workers} "
          f"http_ranges={sum(b == 0 for _, b in results)} baked_bytes={sum(b for _, b in results)} "
          f"retries={sum(n for n, _ in results)} "
          f"transfer_verify_ms={(time.monotonic()-started)*1000:.0f}", flush=True)


def bake(pin, directory):
    pin = read_pin(pin)
    if not pin.seeds:
        raise ValueError("model pin has no baked ranges; regenerate it with update-model.py")
    directory.mkdir()
    indexes = {digest: i for i, digest in enumerate(pin.digests) if digest in pin.seeds}

    def prepare(item):
        digest, i = item
        path = directory / digest
        path.touch()
        fetch_range(pin.model, pin.bounds[i], path, 0, digest)
        return path.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=pin.workers) as pool:
        size = sum(pool.map(prepare, indexes.items()))
    print(f"Gemma baked ranges: ranges={len(indexes)} bytes={size}", flush=True)


def verify_baked(pin, directory):
    pin = read_pin(pin)
    if not pin.seeds or {path.name for path in directory.iterdir()} != pin.seeds:
        raise ValueError("cached baked ranges do not match the model pin")
    for digest in pin.seeds:
        path = directory / digest
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid cached baked range")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("cached baked range failed verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--pin", type=Path, default=Path(__file__).with_name("gemma.pin"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed-dir", type=Path)
    mode.add_argument("--bake", action="store_true")
    mode.add_argument("--verify-baked", action="store_true")
    parser.add_argument("--prepare-seed", type=Path, help="Shell entry point for preparing the baked ranges")
    args = parser.parse_args()
    if args.prepare_seed is not None and args.seed_dir is None:
        parser.error("--prepare-seed requires --seed-dir")
    if args.bake:
        bake(args.pin, args.target)
    elif args.verify_baked:
        verify_baked(args.pin, args.target)
    else:
        command = None if args.prepare_seed is None else ["bash", str(args.prepare_seed), "extract", str(args.seed_dir)]
        download(args.pin, args.target, args.seed_dir, command)


if __name__ == "__main__":
    main()
