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
SCRIPTS = ROOT / "scripts" / "smolmaxxing"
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
        self.requests = []
        self.published = DATA

    def reply(self, request, timeout, *, context=None):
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
            patch.dict(DOWNLOAD, RANGE_SIZE=SPAN, WORKERS=2),
            patch.object(sys, "argv", ["update-model.py", "test/repo", REVISION, "test.gguf", "--pin", str(self.pin)]),
            patch("urllib.request.urlopen", self.reply),
        ):
            UPDATE["main"]()

    def test_shared_memory_allocation_sizes_and_resets_the_target(self):
        self.target.write_bytes(b"x" * 128)
        with (
            patch.dict(DOWNLOAD["allocate"].__globals__, SHARED_MEMORY=self.root.resolve()),
            patch.object(os, "posix_fallocate", create=True) as reserve,
        ):
            DOWNLOAD["allocate"](self.target, 64)
            reserve.assert_not_called()
        self.assertEqual(self.target.read_bytes(), bytes(64))

    def test_disk_allocation_still_reserves_space(self):
        with patch.object(os, "posix_fallocate", create=True) as reserve:
            DOWNLOAD["allocate"](self.target, 64)
            reserve.assert_called_once()
            self.assertEqual(reserve.call_args.args[1:], (0, 64))

    def test_grouped_ranges_verify_each_part_and_handle_short_tail(self):
        self.run_update()
        self.requests.clear()
        with (
            patch("urllib.request.urlopen", self.reply),
            patch.dict(DOWNLOAD["copy_range"].__globals__, COPY_BUFFER_SIZE=7),
        ):
            DOWNLOAD["download"](self.pin, self.target, group_ranges=3)
            self.assertCountEqual(self.requests, [0, 3 * SPAN])
            self.assertEqual(self.target.read_bytes(), DATA)
            self.published = DATA[:SPAN] + b"?" + DATA[SPAN + 1:]
            with self.assertRaisesRegex(ValueError, "verification"):
                DOWNLOAD["download"](self.pin, self.target, group_ranges=3)

    def test_transient_range_retries_honor_retry_after_then_verify(self):
        self.run_update()
        model = DOWNLOAD["read_pin"](self.pin).model
        target = self.root / "retry-target"
        DOWNLOAD["allocate"](target, len(DATA))
        calls = 0

        def reply(request, timeout, *, context=None):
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

        def unavailable(request, timeout, *, context=None):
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

        def reply(request, timeout, *, context=None):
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

            def invalid_response(request, timeout, *, context=None):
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

        def valid_response(request, timeout, *, context=None):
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

        def reply(request, timeout, *, context=None):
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

        def blocked(request, timeout, *, context=None):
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
    def run_prepare(self, pull_error, image_override="", cached_model=False, image_matches=False):
        self.run_update()
        project = self.root / "aiah"
        script_dir = project / "scripts/smolmaxxing"
        script_dir.mkdir(parents=True)
        (script_dir / "gemma.pin").write_bytes(self.pin.read_bytes())
        runtime = "ghcr.io/example/aiah@sha256:" + "b" * 64
        (script_dir / "images.pin").write_text(f"runtime {runtime}\n")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()

        def command(name, contents):
            script = bin_dir / name
            script.write_text("#!/bin/bash\n" + contents)
            script.chmod(0o755)
            return str(script)

        command("nproc", 'echo 4\n')
        command("timeout", 'shift\nexec "$@"\n')
        command("date", 'echo 123000\n')
        command("curl", 'exit 0\n')
        node = command("node", 'echo 4096\n')
        command("docker", '''if [[ $1 == image && $4 == *RepoDigests* ]]; then
  [[ $TEST_IMAGE_MATCHES == true ]] || exit 1
  echo "$5"
  exit 0
fi
printf '%s\\n' "$*" >> "$DOCKER_TRACE"
case "$1" in
  pull)
    if [[ -n $TEST_PULL_ERROR ]]; then
      printf '%s\\n' "$TEST_PULL_ERROR" >&2
      exit 1
    fi
    ;;
  image)
    if [[ $TEST_IMAGE_MATCHES == true ]]; then
      hash=$(sha256sum < "$TEST_PIN")
      echo "${hash%% *}"
    else
      echo stale-model-pin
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
def response(request, timeout, *, context=None):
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
            "INPUT_CACHE": "false",
            "INPUT_IMAGE": image_override,
            "INPUT_SERVE": "true",
            "INPUT_TOKEN": "",
            "RANGE_TRACE": str(ranges),
            "TEST_DOWNLOADER": str(SCRIPTS / "download-model.py"),
            "TEST_GGUF_BYTES": DATA.hex(),
            "TEST_PIN": str(script_dir / "gemma.pin"),
            "TEST_PULL_ERROR": pull_error,
            "TEST_IMAGE_MATCHES": str(image_matches).lower(),
            "TEST_RUNTIME_IMAGE": runtime,
        }
        result = subprocess.run(
            ["bash", str(ROOT / ".github/actions/prepare-gemma/prepare.sh")],
            env=env, capture_output=True, text=True, timeout=15,
        )
        return result, trace, ranges, output, runtime

    def test_standard_runner_groups_unseeded_download_and_uses_allocated_cpus(self):
        result, trace, ranges, output, _ = self.run_prepare("")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(ranges.read_text().splitlines(), ["0"])
        calls = trace.read_text().splitlines()
        self.assertIn("-t 4 ", next(call for call in calls if call.startswith("run ")))
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        self.assertEqual(Path(outputs["model"]).read_bytes(), DATA)

    def test_pull_error_does_not_replace_an_explicit_image(self):
        explicit = "ghcr.io/example/custom@sha256:" + "c" * 64
        result, trace, _, output, _ = self.run_prepare("HTTP 503 Service Unavailable", explicit)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(trace.read_text().splitlines(), ["pull " + explicit])
        self.assertFalse(output.exists())

    def test_uses_the_runtime_with_a_cached_model(self):
        result, trace, ranges, _, runtime = self.run_prepare("", cached_model=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(ranges.exists())
        self.assertIn(runtime, next(call for call in trace.read_text().splitlines() if call.startswith("run ")))

    def test_matching_runtime_is_used_with_a_cached_model(self):
        result, trace, ranges, _, runtime = self.run_prepare(
            "", cached_model=True, image_matches=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(ranges.exists())
        self.assertIn(runtime, trace.read_text())
        self.assertFalse(any(call.startswith("pull ") for call in trace.read_text().splitlines()))

    def test_image_conformance_uses_the_same_model_in_both_cache_modes(self):
        trace = self.root / "conformance.log"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for command, body in {
            "docker": r"""
printf 'docker %s\n' "$*" >> "$TEST_TRACE"
case "$1" in
  run) echo fake-container ;;
  port) echo 127.0.0.1:32765 ;;
  rm) ;;
  *) exit 1 ;;
esac
""",
            "curl": "exit 0",
            "python3": r"""
printf 'request %s\n' "$2" >> "$TEST_TRACE"
""",
        }.items():
            path = bin_dir / command
            path.write_text("#!/bin/bash\n" + body + "\n")
            path.chmod(0o755)
        model = self.root / "verified.gguf"
        image = "ghcr.io/example/aiah@sha256:" + "b" * 64
        result = subprocess.run(
            ["bash", str(ROOT / "test/scripts/gemma-image-conformance.sh"), image, str(model), "true"],
            env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "TEST_TRACE": str(trace)},
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = trace.read_text().splitlines()
        self.assertEqual(len(calls), 10)
        for offset, keep_cache in [(0, 0), (5, 1)]:
            self.assertIn(f"-e AIAH_KEEP_MODEL_FILE_CACHE={keep_cache} -v {model}:/model.gguf:ro {image}", calls[offset])
            self.assertEqual(calls[offset + 2:offset + 4], ["request http://127.0.0.1:32765/v1"] * 2)
            self.assertEqual(calls[offset + 4], "docker rm -f fake-container")

    def test_reports_registry_authentication_errors(self):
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

    def test_legacy_pin_and_invalid_remote_data(self):
        header = ["test/repo", REVISION, "test.gguf", SHA, str(len(DATA))]
        digests = [hashlib.sha256(DATA[len(DATA) * i // 3:len(DATA) * (i + 1) // 3]).hexdigest()
                   for i in range(3)]
        self.pin.write_text("\n".join(header + digests))
        with patch("urllib.request.urlopen", self.reply):
            DOWNLOAD["download"](self.pin, self.target)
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
