"""Download and verify pinned GGUF ranges."""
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
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MIB = 1024 * 1024
COPY_BUFFER_SIZE = 1024 * 1024
RANGE_SIZE = 32 * MIB
WORKERS = 16
SEED_LIMIT = 8
SEED_BYTES = SEED_LIMIT * RANGE_SIZE
SHARED_MEMORY = Path("/dev/shm")
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_ATTEMPTS = 3
MAX_REDIRECTS = 5
TLS_CONTEXT = ssl.create_default_context()
TLS_CONTEXT.set_alpn_protocols(["http/1.1"])
REQUEST_TIMEOUT = 20
RETRYABLE_HTTP = {408, 425, 429}
REDIRECT_HTTP = {301, 302, 303, 307, 308}


def _urlopen_is_patched():
    fn = urllib.request.urlopen
    return getattr(fn, "__module__", None) != "urllib.request" or getattr(fn, "__name__", None) != "urlopen"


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


class KeepAlivePool:
    """Per-worker persistent HTTP/HTTPS connection pool for keep-alive range fetches."""

    def __init__(self, timeout=None, context=None):
        self._timeout = timeout
        self._context = context
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns = []

    def _timeout_value(self):
        return REQUEST_TIMEOUT if self._timeout is None else self._timeout

    def _tls_context(self):
        return TLS_CONTEXT if self._context is None else self._context

    def _thread_conns(self):
        conns = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        return conns

    def _make_conn(self, scheme, host, port):
        timeout = self._timeout_value()
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=self._tls_context(),
            )
        elif scheme == "http":
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        else:
            raise PermanentRangeError(f"unsupported URL scheme: {scheme}")
        with self._lock:
            self._all_conns.append(conn)
        return conn

    def acquire(self, scheme, host, port):
        key = (scheme, host, port)
        conns = self._thread_conns()
        conn = conns.get(key)
        if conn is not None:
            return key, conn, True
        conn = self._make_conn(scheme, host, port)
        conns[key] = conn
        return key, conn, False

    def drop(self, key, conn):
        conns = self._thread_conns()
        if conns.get(key) is conn:
            del conns[key]
        try:
            conn.close()
        except Exception:
            pass

    def close_all(self):
        with self._lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        conns_map = getattr(self._local, "conns", None)
        if conns_map is not None:
            conns_map.clear()

    def request(self, method, url, headers=None):
        cur_url = url
        req_headers = {"Connection": "keep-alive"}
        if headers:
            req_headers.update(headers)
        for _ in range(MAX_REDIRECTS + 1):
            parsed = urllib.parse.urlsplit(cur_url)
            scheme = parsed.scheme.lower()
            host = parsed.hostname
            if not host:
                raise PermanentRangeError(f"invalid URL: {cur_url}")
            port = parsed.port or (443 if scheme == "https" else 80)
            target = parsed.path or "/"
            if parsed.query:
                target = f"{target}?{parsed.query}"
            key, conn, reused = self.acquire(scheme, host, port)
            try:
                conn.request(method, target, headers=req_headers)
                response = conn.getresponse()
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ) as error:
                self.drop(key, conn)
                if not reused:
                    raise TransientRangeError("network request failed") from error
                key, conn, _ = self.acquire(scheme, host, port)
                try:
                    conn.request(method, target, headers=req_headers)
                    response = conn.getresponse()
                except (OSError, http.client.HTTPException) as retry_error:
                    self.drop(key, conn)
                    raise TransientRangeError("network request failed") from retry_error
            except http.client.HTTPException as error:
                self.drop(key, conn)
                raise TransientRangeError("network request failed") from error

            if response.status in REDIRECT_HTTP:
                location = response.getheader("Location")
                try:
                    response.read()
                except Exception:
                    self.drop(key, conn)
                else:
                    if response.will_close:
                        self.drop(key, conn)
                if not location:
                    raise PermanentRangeError(f"redirect without Location: HTTP {response.status}")
                cur_url = urllib.parse.urljoin(cur_url, location)
                continue
            return cur_url, key, conn, response
        raise PermanentRangeError("too many HTTP redirects")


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
    # Older range manifests also describe slices once shipped in preload images.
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
    return Pin(model, workers, bounds, lines)


def copy_range(stream, out, offset, length, expected, cancel=None, network=False, last=True, fd=None):
    digest = hashlib.sha256()
    remaining = length
    use_pwrite = fd is not None and hasattr(os, "pwrite") and hasattr(stream, "readinto")
    if use_pwrite:
        buf = bytearray(min(length, COPY_BUFFER_SIZE))
        view = memoryview(buf)
        pos = offset
        while remaining:
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled("range download cancelled")
            want = min(remaining, len(buf))
            try:
                count = stream.readinto(view[:want])
            except (OSError, http.client.HTTPException, socket.timeout) as error:
                if network:
                    raise TransientRangeError("network read failed") from error
                raise
            if not count:
                if network:
                    raise TransientRangeError("incomplete GGUF range")
                raise EOFError("incomplete GGUF range")
            chunk_view = view[:count]
            written = 0
            while written < count:
                wrote = os.pwrite(fd, chunk_view[written:], pos + written)
                if wrote <= 0:
                    raise OSError("incomplete local GGUF write")
                written += wrote
            digest.update(chunk_view)
            pos += count
            remaining -= count
    else:
        out.seek(offset)
        while remaining:
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled("range download cancelled")
            try:
                chunk = stream.read(min(remaining, COPY_BUFFER_SIZE))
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
    if expected is not None and digest.hexdigest() != expected:
        raise PermanentRangeError("GGUF range failed verification")
    if not last:
        return
    try:
        extra = stream.read(1)
    except (OSError, http.client.HTTPException, socket.timeout) as error:
        if network:
            raise TransientRangeError("network read failed") from error
        raise
    if extra:
        raise PermanentRangeError("GGUF range returned too many bytes")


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


def resolve_download_url(url, pool=None):
    if _urlopen_is_patched():
        return url
    own_pool = pool is None
    active_pool = KeepAlivePool() if own_pool else pool
    try:
        final_url, key, conn, response = active_pool.request("HEAD", url)
        try:
            response.read()
        finally:
            if response.will_close or own_pool:
                active_pool.drop(key, conn)
        if final_url and (final_url.startswith("https://") or final_url.startswith("http://")):
            return final_url
    except Exception:
        pass
    finally:
        if own_pool:
            active_pool.close_all()
    return url


def _fetch_range_urllib(model, bounds, target, offset, expected, cancel, parts, direct_url, fd):
    start, stop = bounds
    end = stop - 1
    base_url = direct_url or model.url
    for attempt in range(MAX_ATTEMPTS):
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("range download cancelled")
        suffix = f"&retry={attempt}" if attempt else ""
        sep = "&" if "?" in base_url else "?"
        request_url = f"{base_url}{sep}range={start}-{end}{suffix}" if base_url == model.url else base_url
        request = urllib.request.Request(
            request_url,
            headers={"Range": f"bytes={start}-{end}"},
        )
        try:
            try:
                response = urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT, context=TLS_CONTEXT)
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
                segments = parts or [(offset, stop - start, expected)]
                if fd is not None:
                    for index, (destination, length, digest) in enumerate(segments):
                        copy_range(response, None, destination, length, digest, cancel=cancel,
                                   network=True, last=index == len(segments) - 1, fd=fd)
                else:
                    with target.open("r+b") as out:
                        for index, (destination, length, digest) in enumerate(segments):
                            copy_range(response, out, destination, length, digest, cancel=cancel,
                                       network=True, last=index == len(segments) - 1)
            return attempt
        except TransientRangeError as error:
            print(f"Model range {start}-{end}: attempt={attempt+1} error={type(error).__name__}", flush=True)
            if attempt + 1 == MAX_ATTEMPTS:
                raise
            delay = error.retry_after
            if delay is None:
                delay = random.uniform(0.8, 1.2) * min(8, 2 ** attempt)
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                raise DownloadCancelled("range download cancelled") from error


def fetch_range(model, bounds, target, offset, expected, cancel=None, parts=None, direct_url=None, fd=None, pool=None):
    if _urlopen_is_patched():
        return _fetch_range_urllib(model, bounds, target, offset, expected, cancel, parts, direct_url, fd)

    start, stop = bounds
    end = stop - 1
    base_url = direct_url or model.url
    own_pool = pool is None
    active_pool = KeepAlivePool() if own_pool else pool
    try:
        for attempt in range(MAX_ATTEMPTS):
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled("range download cancelled")
            suffix = f"&retry={attempt}" if attempt else ""
            sep = "&" if "?" in base_url else "?"
            request_url = f"{base_url}{sep}range={start}-{end}{suffix}" if base_url == model.url else base_url
            try:
                _final_url, key, conn, response = active_pool.request(
                    "GET",
                    request_url,
                    headers={"Range": f"bytes={start}-{end}"},
                )
                try:
                    if response.status != 206:
                        retry_after = retry_after_seconds(response.getheader("Retry-After"))
                        active_pool.drop(key, conn)
                        if response.status in RETRYABLE_HTTP or 500 <= response.status < 600:
                            raise TransientRangeError(f"transient HTTP {response.status}", retry_after)
                        raise PermanentRangeError(f"permanent HTTP {response.status}")
                    if response.getheader("Content-Range") != f"bytes {start}-{end}/{model.size}":
                        active_pool.drop(key, conn)
                        raise PermanentRangeError("unexpected GGUF Content-Range")
                    segments = parts or [(offset, stop - start, expected)]
                    if fd is not None:
                        for index, (destination, length, digest) in enumerate(segments):
                            copy_range(response, None, destination, length, digest, cancel=cancel,
                                       network=True, last=index == len(segments) - 1, fd=fd)
                    else:
                        with target.open("r+b") as out:
                            for index, (destination, length, digest) in enumerate(segments):
                                copy_range(response, out, destination, length, digest, cancel=cancel,
                                           network=True, last=index == len(segments) - 1)
                except BaseException:
                    active_pool.drop(key, conn)
                    raise
                if response.will_close:
                    active_pool.drop(key, conn)
                return attempt
            except TransientRangeError as error:
                print(f"Model range {start}-{end}: attempt={attempt+1} error={type(error).__name__}", flush=True)
                if attempt + 1 == MAX_ATTEMPTS:
                    raise
                delay = error.retry_after
                if delay is None:
                    delay = random.uniform(0.8, 1.2) * min(8, 2 ** attempt)
                if cancel is None:
                    time.sleep(delay)
                elif cancel.wait(delay):
                    raise DownloadCancelled("range download cancelled") from error
    finally:
        if own_pool:
            active_pool.close_all()


def allocate(target, size):
    with target.open("wb") as out:
        # On runner shared memory, let range writes allocate pages as bytes arrive.
        if hasattr(os, "posix_fallocate") and SHARED_MEMORY not in target.resolve().parents:
            os.posix_fallocate(out.fileno(), 0, size)
        else:
            out.truncate(size)


def run_bounded_jobs(pool, items, worker, cancel, workers):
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
        while active:
            done, _ = concurrent.futures.wait(
                active, return_when=FIRST_COMPLETED,
            )
            for job in done:
                index = active.pop(job)
                results[index] = job.result()
            submit_until_full()
    except BaseException:
        cancel.set()
        jobs = tuple(active)
        for job in jobs:
            job.cancel()
        concurrent.futures.wait(jobs)
        raise
    return results


def parse_also_arg(spec):
    out_str, sep, pin_str = spec.rpartition(":")
    if not sep or not out_str or not pin_str:
        raise ValueError(f"invalid --also target (expected OUT:PIN): {spec}")
    return Path(out_str), Path(pin_str)


def download(pin, target, group_ranges=1, also=None, range0_ready=None):
    if not 1 <= group_ranges <= 8:
        raise ValueError("group size must be between 1 and 8")
    specs = [(Path(target), read_pin(Path(pin)))]
    for extra_target, extra_pin in (also or ()):
        specs.append((Path(extra_target), read_pin(Path(extra_pin))))

    primary_pin = specs[0][1]
    override = os.environ.get("AIAH_DOWNLOAD_WORKERS") or "pin"
    workers = primary_pin.workers if override == "pin" else int(override)
    if not 1 <= workers <= 32:
        raise ValueError("download worker count must be between 1 and 32")

    started = time.monotonic()
    for out_path, spec_pin in specs:
        allocate(out_path, spec_pin.model.size)

    # Resolve redirect URLs for all targets in parallel.
    if len(specs) == 1:
        direct_urls = [resolve_download_url(specs[0][1].model.url)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as resolve_pool:
            direct_urls = list(
                resolve_pool.map(lambda s: resolve_download_url(s[1].model.url), specs),
            )

    fds = [os.open(out_path, os.O_RDWR) if hasattr(os, "pwrite") else None for out_path, _ in specs]
    conn_pool = KeepAlivePool()
    ready_path = Path(range0_ready) if range0_ready is not None else None
    try:
        # Queue Range 0 of the primary model FIRST so header/metadata is ready earliest.
        jobs = []
        for target_idx, (_out_path, spec_pin) in enumerate(specs):
            for first in range(0, len(spec_pin.bounds), group_ranges):
                jobs.append((target_idx, first))

        def prepare_group(job, cancel):
            target_idx, first = job
            out_path, spec_pin = specs[target_idx]
            parts = [(start, stop - start, spec_pin.digests[i])
                     for i, (start, stop) in enumerate(spec_pin.bounds[first:first + group_ranges], first)]
            start = parts[0][0]
            stop = parts[-1][0] + parts[-1][1]
            retries = fetch_range(
                spec_pin.model,
                (start, stop),
                out_path,
                start,
                None,
                cancel,
                parts,
                direct_urls[target_idx],
                fd=fds[target_idx],
                pool=conn_pool,
            )
            if target_idx == 0 and first == 0 and ready_path is not None:
                ready_path.write_bytes(b"")
            return retries

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            cancel = threading.Event()
            results = run_bounded_jobs(pool, jobs, lambda j: prepare_group(j, cancel), cancel, workers)
    finally:
        conn_pool.close_all()
        for fd in fds:
            if fd is not None:
                os.close(fd)

    total_bytes = sum(spec_pin.model.size for _, spec_pin in specs)
    total_ranges = sum(len(spec_pin.bounds) for _, spec_pin in specs)
    print(f"Model download: bytes={total_bytes} ranges={total_ranges} workers={workers} "
          f"http_ranges={len(results)} "
          f"retries={sum(results)} "
          f"transfer_verify_ms={(time.monotonic()-started)*1000:.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--pin", type=Path, default=Path(__file__).with_name("model.pin"))
    parser.add_argument("--group-ranges", type=int, default=1)
    parser.add_argument(
        "--also",
        action="append",
        default=[],
        help="additional OUT_PATH:PIN_PATH target to download in the shared worker pool",
    )
    parser.add_argument(
        "--range0-ready",
        type=Path,
        default=None,
        help="touch this file as soon as Range 0 of the primary model is written and verified",
    )
    args = parser.parse_args()
    also = [parse_also_arg(spec) for spec in args.also]
    download(args.pin, args.target, args.group_ranges, also=also, range0_ready=args.range0_ready)


if __name__ == "__main__":
    main()
