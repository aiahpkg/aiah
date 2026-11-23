"""Download pinned GGUF ranges or prepare the ranges bundled into the runtime."""
import argparse
import concurrent.futures
from concurrent.futures import FIRST_COMPLETED
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

MIB = 1024 * 1024
RANGE_SIZE = 32 * MIB
WORKERS = 16
SEED_LIMIT = 8
SEED_BYTES = SEED_LIMIT * RANGE_SIZE
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 20
RETRYABLE_HTTP = {408, 425, 429}


class TransientRangeError(Exception):
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class PermanentRangeError(ValueError):
    pass


class DownloadCancelled(Exception):
    pass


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


def copy_range(stream, out, offset, length, expected, cancel=None, network=False):
    out.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining:
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("range download cancelled")
        try:
            chunk = stream.read(min(remaining, MIB))
        except (OSError, http.client.HTTPException, socket.timeout) as error:
            if network:
                raise TransientRangeError("network read failed") from error
            raise
        if not chunk:
            if network:
                raise TransientRangeError("incomplete GGUF range")
            raise EOFError("incomplete GGUF range")
        if out.write(chunk) != len(chunk):
            raise OSError("incomplete local GGUF write")
        digest.update(chunk)
        remaining -= len(chunk)
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled("range download cancelled")
    try:
        extra = stream.read(1)
    except (OSError, http.client.HTTPException, socket.timeout) as error:
        if network:
            raise TransientRangeError("network read failed") from error
        raise
    if extra:
        raise PermanentRangeError("GGUF range returned too many bytes")
    if expected is not None and digest.hexdigest() != expected:
        raise PermanentRangeError("GGUF range failed verification")


def retry_after_seconds(value):
    if not value:
        return None
    try:
        return min(30.0, max(0.0, float(value)))
    except ValueError:
        try:
            delay = (parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return None
        return min(30.0, max(0.0, delay))


def fetch_range(model, bounds, target, offset, expected, cancel=None):
    start, stop = bounds
    end = stop - 1
    for attempt in range(MAX_ATTEMPTS):
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("range download cancelled")
        suffix = f"&retry={attempt}" if attempt else ""
        request = urllib.request.Request(f"{model.url}?range={start}-{end}{suffix}",
                                         headers={"Range": f"bytes={start}-{end}"})
        try:
            try:
                response = urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT)
            except urllib.error.HTTPError as error:
                if error.code in RETRYABLE_HTTP or 500 <= error.code < 600:
                    failure = TransientRangeError(
                        f"transient HTTP {error.code}",
                        retry_after_seconds(
                            None if error.headers is None else error.headers.get("Retry-After"),
                        ),
                    )
                else:
                    failure = PermanentRangeError(f"permanent HTTP {error.code}")
                error.close()
                raise failure from error
            except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
                raise TransientRangeError("network request failed") from error
            with response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{model.size}":
                    raise PermanentRangeError("unexpected GGUF Content-Range")
                with target.open("r+b") as out:
                    copy_range(response, out, offset, stop - start, expected,
                               cancel=cancel, network=True)
            return attempt
        except TransientRangeError as error:
            print(f"Gemma range {start}-{end}: attempt={attempt+1} error={type(error).__name__}", flush=True)
            if attempt + 1 == MAX_ATTEMPTS:
                raise
            delay = error.retry_after
            if delay is None:
                delay = random.uniform(0.8, 1.2) * min(8, 2 ** attempt)
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                raise DownloadCancelled("range download cancelled") from error


def allocate(target, size):
    with target.open("wb") as out:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(out.fileno(), 0, size)
        else:
            out.truncate(size)


def stop_and_reap(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        # The leader may exit on TERM while a descendant ignores it.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return
    elif process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_bounded_jobs(pool, items, worker, cancel, workers, process=None,
                     command=None):
    iterator = iter(enumerate(items))
    active = {}
    results = [None] * len(items)
    exhausted = False

    def submit_until_full():
        nonlocal exhausted
        while not exhausted and len(active) < workers:
            try:
                index, item = next(iterator)
            except StopIteration:
                exhausted = True
                return
            active[pool.submit(worker, item)] = index

    try:
        submit_until_full()
        while active or (process is not None and process.poll() is None):
            if process is not None and process.poll() is not None:
                returncode = process.wait()
                if returncode != 0:
                    raise subprocess.CalledProcessError(returncode, command)
            if not active:
                time.sleep(0.05)
                continue
            done, _ = concurrent.futures.wait(
                active, timeout=0.05, return_when=FIRST_COMPLETED,
            )
            for job in done:
                index = active.pop(job)
                results[index] = job.result()
            submit_until_full()
        if process is not None:
            returncode = process.wait()
            if returncode != 0:
                raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        cancel.set()
        jobs = tuple(active)
        for job in jobs:
            job.cancel()
        if process is not None:
            stop_and_reap(process)
        concurrent.futures.wait(jobs)
        raise
    return results


def download(pin, target, seed_dir=None, seed_command=None):
    pin = read_pin(pin)
    if seed_command is not None and (seed_dir is None or not pin.seeds):
        raise ValueError("preparing an image requires a directory and a pin with baked ranges")
    started = time.monotonic()
    allocate(target, pin.model.size)

    def prepare(i, cancel):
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
        return fetch_range(pin.model, (start, stop), target, start, digest, cancel), 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=pin.workers) as pool:
        if seed_command is None:
            cancel = threading.Event()
            results = run_bounded_jobs(
                pool,
                range(len(pin.bounds)),
                lambda i: prepare(i, cancel),
                cancel,
                pin.workers,
            )
        else:
            baked = [i for i, digest in enumerate(pin.digests) if digest in pin.seeds]
            # A slow image reserves its pinned offsets. Only a missing or
            # bad range in a successfully prepared image falls back to HTTP.
            with subprocess.Popen(seed_command, start_new_session=True) as image:
                print(f"Gemma fetching {len(pin.bounds) - len(baked)} unbaked ranges while preparing the image", flush=True)
                cancel = threading.Event()
                results = run_bounded_jobs(
                    pool,
                    [i for i in range(len(pin.bounds)) if i not in baked],
                    lambda i: prepare(i, cancel),
                    cancel,
                    pin.workers,
                    process=image,
                    command=seed_command,
                )
            cancel = threading.Event()
            baked_results = run_bounded_jobs(
                pool,
                baked,
                lambda i: prepare(i, cancel),
                cancel,
                pin.workers,
            )
            results.extend(baked_results)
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
    cancel = threading.Event()

    def prepare(item):
        digest, i = item
        path = directory / digest
        path.touch()
        fetch_range(pin.model, pin.bounds[i], path, 0, digest, cancel)
        return path.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=pin.workers) as pool:
        size = sum(run_bounded_jobs(pool, indexes.items(), prepare, cancel, pin.workers))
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
