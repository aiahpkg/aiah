import hashlib
import io
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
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

    def test_image_failure_does_not_request_reserved_ranges(self):
        self.run_update()
        self.requests.clear()
        command = [sys.executable, "-c", "raise SystemExit(1)"]
        with patch("urllib.request.urlopen", self.reply), self.assertRaises(subprocess.CalledProcessError):
            DOWNLOAD["download"](self.pin, self.target, self.seed, command)
        self.assertLessEqual(set(self.requests), {3 * SPAN})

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
