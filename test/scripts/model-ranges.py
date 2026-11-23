import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import threading
import tempfile
import time
import urllib.error
import unittest
from email.message import Message
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "repo" / "smolmaxxing"
UPDATE = runpy.run_path(str(SCRIPTS / "update-model.py"))
DOWNLOAD = UPDATE["ranges"]
SPAN = 64
REVISION = "a" * 40
# The first two ranges have identical contents. The last range is short.
DATA = bytes(range(SPAN)) * 2 + b"z" * SPAN + b"tail"
SHA = hashlib.sha256(DATA).hexdigest()


class ModelRanges(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pin = self.root / "gemma.pin"
        self.target = self.root / "assembled"
        self.seed = self.root / "seed"
        self.requests = []
        self.published = DATA

    def reply(self, request, timeout):
        if "/paths-info/" in request.full_url:
            return io.BytesIO(json.dumps([{
                "path": "test.gguf", "size": len(DATA), "lfs": {"oid": SHA},
            }]).encode())
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
        self.requests.append(start)
        response = io.BytesIO(self.published[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(DATA)}"}
        return response

    def run_update(self):
        with (
            patch.dict(DOWNLOAD, RANGE_SIZE=SPAN, WORKERS=2, SEED_LIMIT=2),
            patch.object(sys, "argv", ["update-model.py", "test/repo", REVISION, "test.gguf", "--pin", str(self.pin)]),
            patch("urllib.request.urlopen", self.reply),
        ):
            UPDATE["main"]()

    def test_update_bake_and_download(self):
        self.run_update()
        self.assertCountEqual(self.requests, [0, SPAN, 2 * SPAN, 3 * SPAN])
        pin = DOWNLOAD["read_pin"](self.pin)
        duplicate = pin.digests[0]
        self.assertEqual(duplicate, pin.digests[1])
        self.assertEqual(len(pin.seeds), 2)
        self.requests.clear()
        with patch("urllib.request.urlopen", self.reply):
            DOWNLOAD["bake"](self.pin, self.seed)
        self.assertEqual(len(list(self.seed.iterdir())), 2)
        self.assertEqual(sum(p.stat().st_size for p in self.seed.iterdir()), 2 * SPAN)
        self.assertCountEqual(self.requests, [SPAN, 2 * SPAN])
        DOWNLOAD["verify_baked"](self.pin, self.seed)

        image = self.root / "image"
        fetching = self.root / "fetching-unbaked"
        self.seed.rename(image)

        def reply_during_pull(request, timeout):
            # The fake image cannot arrive until the unbaked range starts.
            fetching.touch()
            return self.reply(request, timeout)

        command = [sys.executable, "-c", """
from pathlib import Path
import sys
import time
signal, image, seed = map(Path, sys.argv[1:])
deadline = time.monotonic() + 3
while not signal.exists():
    if time.monotonic() >= deadline:
        sys.exit(1)
    time.sleep(0.01)
image.rename(seed)
""", str(fetching), str(image), str(self.seed)]
        self.requests.clear()
        with patch("urllib.request.urlopen", reply_during_pull):
            DOWNLOAD["download"](self.pin, self.target, self.seed, command)
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertEqual(self.requests, [3 * SPAN])

        # Corrupt and missing image blobs always fall back to verified HTTP.
        self.requests.clear()
        (self.seed / duplicate).write_bytes(b"!" * SPAN)
        with self.assertRaisesRegex(ValueError, "failed verification"):
            DOWNLOAD["verify_baked"](self.pin, self.seed)
        (self.seed / pin.digests[2]).unlink()
        with patch("urllib.request.urlopen", self.reply):
            DOWNLOAD["download"](self.pin, self.target, self.seed)
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertCountEqual(self.requests, [0, SPAN, 2 * SPAN, 3 * SPAN])

    def test_bake_cancels_sibling_range_after_permanent_failure(self):
        self.run_update()
        started = threading.Event()
        stopped = threading.Event()
        failure = DOWNLOAD["PermanentRangeError"]

        def fetch(model, bounds, target, offset, expected, cancel):
            if bounds[0] == SPAN:
                if not started.wait(2):
                    raise AssertionError("sibling range did not start")
                raise failure("missing baked range")
            started.set()
            if cancel.wait(2):
                stopped.set()
            return 0

        with (
            patch.dict(DOWNLOAD["bake"].__globals__, fetch_range=fetch),
            self.assertRaisesRegex(failure, "missing baked range"),
        ):
            DOWNLOAD["bake"](self.pin, self.seed)
        self.assertTrue(stopped.is_set(), "bake did not cancel the active sibling")

    def test_image_failure_does_not_request_reserved_ranges(self):
        self.run_update()
        self.requests.clear()
        command = [sys.executable, "-c", "raise SystemExit(1)"]
        with patch("urllib.request.urlopen", self.reply), self.assertRaises(subprocess.CalledProcessError):
            DOWNLOAD["download"](self.pin, self.target, self.seed, command)
        self.assertLessEqual(set(self.requests), {3 * SPAN})

    def test_transient_range_retries_honor_retry_after_then_verify(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "retry-target"
        DOWNLOAD["allocate"](target, len(DATA))
        calls = 0

        def reply(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                headers = Message()
                headers["Retry-After"] = "0"
                raise urllib.error.HTTPError(
                    request.full_url, 503, "busy", headers, io.BytesIO(),
                )
            response = io.BytesIO(DATA[:SPAN])
            response.status = 206
            response.headers = {"Content-Range": f"bytes 0-{SPAN - 1}/{len(DATA)}"}
            return response

        with patch("urllib.request.urlopen", reply):
            retries = DOWNLOAD["fetch_range"](
                model, (0, SPAN), target, 0, hashlib.sha256(DATA[:SPAN]).hexdigest(),
            )
        self.assertEqual(retries, 1)
        self.assertEqual(calls, 2)
        self.assertEqual(target.read_bytes()[:SPAN], DATA[:SPAN])

    def test_transient_range_exhaustion_is_bounded(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "retry-exhausted"
        DOWNLOAD["allocate"](target, len(DATA))
        calls = 0

        def unavailable(request, timeout):
            nonlocal calls
            calls += 1
            headers = Message()
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(
                request.full_url, 503, "busy", headers, io.BytesIO(),
            )

        with patch("urllib.request.urlopen", unavailable), self.assertRaises(
            DOWNLOAD["TransientRangeError"],
        ):
            DOWNLOAD["fetch_range"](model, (0, SPAN), target, 0, None)
        self.assertEqual(calls, DOWNLOAD["MAX_ATTEMPTS"])

    def test_truncated_body_recovers_on_a_fresh_verified_attempt(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "truncated-target"
        DOWNLOAD["allocate"](target, len(DATA))
        calls = 0

        def reply(request, timeout):
            nonlocal calls
            calls += 1
            content = DATA[:SPAN - 1] if calls == 1 else DATA[:SPAN]
            response = io.BytesIO(content)
            response.status = 206
            response.headers = {"Content-Range": f"bytes 0-{SPAN - 1}/{len(DATA)}"}
            return response

        with patch("urllib.request.urlopen", reply):
            DOWNLOAD["fetch_range"](
                model, (0, SPAN), target, 0, hashlib.sha256(DATA[:SPAN]).hexdigest(),
            )
        self.assertEqual(calls, 2)
        self.assertEqual(target.read_bytes()[:SPAN], DATA[:SPAN])

    def test_invalid_range_digest_and_local_io_fail_without_retry(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "permanent-target"
        DOWNLOAD["allocate"](target, len(DATA))

        for status, content_range, expected, exception in (
            (206, "bytes 1-64/196", None, DOWNLOAD["PermanentRangeError"]),
            (206, f"bytes 0-{SPAN - 1}/{len(DATA)}", "0" * 64, DOWNLOAD["PermanentRangeError"]),
        ):
            calls = 0

            def invalid_response(request, timeout):
                nonlocal calls
                calls += 1
                response = io.BytesIO(DATA[:SPAN])
                response.status = status
                response.headers = {"Content-Range": content_range}
                return response

            with patch("urllib.request.urlopen", invalid_response), self.assertRaises(exception):
                DOWNLOAD["fetch_range"](model, (0, SPAN), target, 0, expected)
            self.assertEqual(calls, 1)

        calls = 0
        directory = self.root / "not-a-file"
        directory.mkdir()

        def valid_response(request, timeout):
            nonlocal calls
            calls += 1
            response = io.BytesIO(DATA[:SPAN])
            response.status = 206
            response.headers = {"Content-Range": f"bytes 0-{SPAN - 1}/{len(DATA)}"}
            return response

        with patch("urllib.request.urlopen", valid_response), self.assertRaises(OSError):
            DOWNLOAD["fetch_range"](model, (0, SPAN), directory, 0, None)
        self.assertEqual(calls, 1)

    def test_permanent_failure_cancels_and_drains_stalled_workers(self):
        self.run_update()
        release = threading.Event()
        first_read = threading.Event()
        calls = []

        class SlowResponse(io.BytesIO):
            def read(self, size=-1):
                first_read.set()
                release.wait(1)
                return super().read(size)

        def reply(request, timeout):
            start, end = map(
                int,
                re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups(),
            )
            calls.append(start)
            if start == 0:
                response = SlowResponse(DATA[start:end + 1])
                response.status = 206
                response.headers = {
                    "Content-Range": f"bytes {start}-{end}/{len(DATA)}",
                }
                return response
            first_read.wait(1)
            release.set()
            raise urllib.error.HTTPError(
                request.full_url, 404, "missing range", Message(), io.BytesIO(),
            )

        started = time.monotonic()
        with patch("urllib.request.urlopen", reply), self.assertRaisesRegex(
            DOWNLOAD["PermanentRangeError"], "permanent HTTP 404",
        ):
            DOWNLOAD["download"](self.pin, self.target)
        self.assertLess(time.monotonic() - started, 1)
        snapshot = self.target.read_bytes()
        time.sleep(0.05)
        self.assertEqual(self.target.read_bytes(), snapshot)
        self.assertCountEqual(calls, [0, SPAN])

    def test_range_timeout_bounds_a_blocked_request(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "timeout-target"
        DOWNLOAD["allocate"](target, len(DATA))
        seen = []

        def blocked(request, timeout):
            seen.append(timeout)
            time.sleep(timeout)
            raise TimeoutError("connection timed out")

        with (
            patch.dict(DOWNLOAD["fetch_range"].__globals__, REQUEST_TIMEOUT=0.05, MAX_ATTEMPTS=1),
            patch("urllib.request.urlopen", blocked),
            self.assertRaises(DOWNLOAD["TransientRangeError"]),
        ):
            DOWNLOAD["fetch_range"](model, (0, SPAN), target, 0, None)
        self.assertEqual(seen, [0.05])

    @unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
    def test_download_failure_terminates_and_reaps_seed_process_group(self):
        self.run_update()
        pid_file = self.root / "child.pid"
        marker = self.root / "child-finished"
        child = (
            "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "time.sleep(0.6); "
            f"open({str(marker)!r}, 'w').write('alive')"
        )
        seed_script = (
            "import subprocess, sys, time\n"
            "child_code = sys.argv[1]\n"
            "subprocess.Popen([sys.executable, '-c', child_code])\n"
            "time.sleep(5)\n"
        )
        command = [sys.executable, "-c", seed_script, child]

        def permanent(request, timeout):
            deadline = time.monotonic() + 1
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            if not pid_file.exists():
                raise AssertionError("seed child did not start")
            raise urllib.error.HTTPError(
                request.full_url, 404, "missing range", Message(), io.BytesIO(),
            )

        with patch("urllib.request.urlopen", permanent), self.assertRaises(
            DOWNLOAD["PermanentRangeError"],
        ):
            DOWNLOAD["download"](self.pin, self.target, self.seed, command)
        time.sleep(0.7)
        self.assertFalse(marker.exists(), "seed process descendant survived failure cleanup")

    def run_prepare(self, pull_error, image_override="", cached_model=False):
        self.run_update()
        project = self.root / "aiah"
        script_dir = project / "scripts/repo/smolmaxxing"
        script_dir.mkdir(parents=True)
        (script_dir / "gemma.pin").write_bytes(self.pin.read_bytes())
        preload = "ghcr.io/example/aiah@sha256:" + "a" * 64
        runtime = "ghcr.io/example/aiah@sha256:" + "b" * 64
        (script_dir / "images.pin").write_text(f"gemma-preload {preload}\nruntime {runtime}\n")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()

        def command(name, contents):
            script = bin_dir / name
            script.write_text("#!/bin/bash\n" + contents)
            script.chmod(0o755)
            return str(script)

        command("timeout", 'shift\nexec "$@"\n')
        command("date", 'echo 123000\n')
        command("curl", 'exit 0\n')
        node = command("node", 'echo 4096\n')
        command("docker", '''printf '%s\\n' "$*" >> "$DOCKER_TRACE"
case "$1" in
  pull)
    if [[ $2 != "$TEST_RUNTIME_IMAGE" ]]; then
      printf '%s\\n' "$TEST_PULL_ERROR" >&2
      exit 1
    fi
    ;;
  run) echo container-id ;;
  port) echo 127.0.0.1:32765 ;;
  logs) echo model loaded ;;
  *) exit 1 ;;
esac
''')
        # Exercise the real downloader with a local replacement for HF range IO.
        runner = self.root / "prepare-download.py"
        runner.write_text('''import io, os, re, runpy, sys
from unittest.mock import patch
data = bytes.fromhex(os.environ["TEST_GGUF_BYTES"])
def response(request, timeout):
    start, end = map(int, re.fullmatch(r"bytes=(\\d+)-(\\d+)", request.get_header("Range")).groups())
    with open(os.environ["RANGE_TRACE"], "a") as trace:
        trace.write(f"{start}\\n")
    reply = io.BytesIO(data[start:end + 1])
    reply.status = 206
    reply.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
    return reply
sys.argv = [os.environ["TEST_DOWNLOADER"], *sys.argv[2:], "--pin", os.environ["TEST_PIN"]]
with patch("urllib.request.urlopen", response):
    runpy.run_path(sys.argv[0], run_name="__main__")
''')
        command("python3", f'exec "{sys.executable}" "{runner}" "$@"\n')
        trace = self.root / "docker.log"
        ranges = self.root / "ranges.log"
        output = self.root / "output"
        model_cache = self.root / "models"
        if cached_model:
            model_cache.mkdir()
            (model_cache / f"{SHA}.gguf").write_bytes(DATA)
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "AIAH_ROOT": str(project),
            "AIAH_NODE": node,
            "AIAH_MODEL_CACHE_DIR": str(model_cache),
            "DOCKER_TRACE": str(trace),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STATE": str(self.root / "state"),
            "INPUT_BAKED_RANGES": "true",
            "INPUT_CACHE": "false",
            "INPUT_IMAGE": image_override,
            "INPUT_SERVE": "true",
            "INPUT_TOKEN": "",
            "RANGE_TRACE": str(ranges),
            "TEST_DOWNLOADER": str(SCRIPTS / "download-model.py"),
            "TEST_GGUF_BYTES": DATA.hex(),
            "TEST_PIN": str(script_dir / "gemma.pin"),
            "TEST_PULL_ERROR": pull_error,
            "TEST_RUNTIME_IMAGE": runtime,
        }
        result = subprocess.run(
            ["bash", str(ROOT / ".github/actions/prepare-gemma/prepare.sh")],
            env=env, capture_output=True, text=True, timeout=15,
        )
        return result, trace, ranges, output, runtime

    def test_default_preload_falls_back_after_transient_pull_failure(self):
        result, trace, ranges, output, runtime = self.run_prepare("HTTP 503 Service Unavailable")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Switching to the pinned runtime image", result.stderr)
        calls = trace.read_text().splitlines()
        self.assertEqual(calls[1], "pull " + runtime)
        self.assertIn(runtime, next(call for call in calls if call.startswith("run ")))
        self.assertCountEqual(ranges.read_text().splitlines(), ["0", "64", "128", "192"])
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        self.assertEqual(Path(outputs["model"]).read_bytes(), DATA)
        self.assertEqual(outputs["endpoint"], "http://127.0.0.1:32765/v1")

    def test_preload_does_not_replace_an_explicit_image(self):
        explicit = "ghcr.io/example/custom@sha256:" + "c" * 64
        result, trace, _, output, _ = self.run_prepare("HTTP 503 Service Unavailable", explicit)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(trace.read_text().splitlines(), ["pull " + explicit])
        self.assertFalse(output.exists())

    def test_preload_fallback_keeps_a_verified_cached_model(self):
        result, trace, ranges, output, runtime = self.run_prepare(
            "connection reset by peer", cached_model=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(runtime, trace.read_text().splitlines()[1])
        self.assertFalse(ranges.exists())
        self.assertIn("endpoint=http://127.0.0.1:32765/v1", output.read_text())

    def test_preload_does_not_fall_back_on_registry_authentication_errors(self):
        result, trace, _, output, _ = self.run_prepare("403 Forbidden: denied")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(trace.read_text().splitlines()), 1)
        self.assertFalse(output.exists())

    def test_failed_update_preserves_old_pin(self):
        self.run_update()
        original = self.pin.read_bytes()
        self.published = b"q" * len(DATA)
        with self.assertRaisesRegex(ValueError, "published size and SHA-256"):
            self.run_update()
        self.assertEqual(self.pin.read_bytes(), original)

    def test_selection_prefers_reuse_then_compression_and_caps_count(self):
        hashes = list("abcdefghij") + ["j"]
        seeds = UPDATE["choose_seeds"](hashes, [SPAN] * len(hashes), list(range(10, -1, -1)))
        self.assertEqual(seeds, list("jihgfedc"))

    def test_legacy_pin_and_invalid_remote_data(self):
        header = ["test/repo", REVISION, "test.gguf", SHA, str(len(DATA))]
        digests = [hashlib.sha256(DATA[len(DATA) * i // 3:len(DATA) * (i + 1) // 3]).hexdigest()
                   for i in range(3)]
        self.pin.write_text("\n".join(header + digests))
        with self.assertRaisesRegex(ValueError, "no baked ranges"):
            DOWNLOAD["bake"](self.pin, self.seed)
        with patch("urllib.request.urlopen", self.reply):
            DOWNLOAD["download"](self.pin, self.target, self.seed)
        self.assertEqual(self.target.read_bytes(), DATA)
        self.published = b"q" * len(DATA)
        with patch("urllib.request.urlopen", self.reply), patch("time.sleep"):
            with self.assertRaisesRegex(ValueError, "GGUF range failed verification"):
                DOWNLOAD["download"](self.pin, self.target)
        self.pin.write_text("\n".join(header + ["seed " + "0" * 64] + digests))
        with self.assertRaisesRegex(ValueError, "invalid GGUF range manifest"):
            DOWNLOAD["read_pin"](self.pin)


if __name__ == "__main__":
    unittest.main()
