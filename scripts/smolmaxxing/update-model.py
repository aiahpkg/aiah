"""Generate a model pin from an immutable GGUF revision."""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import re
import runpy
import tempfile
import urllib.request
import json

ranges = runpy.run_path(str(Path(__file__).with_name("download-model.py")))


def write_pin(model, source, target):
    span = ranges["RANGE_SIZE"]
    whole = hashlib.sha256()
    digests = []
    with source.open("rb") as stream:
        for data in iter(lambda: stream.read(span), b""):
            whole.update(data)
            digests.append(hashlib.sha256(data).hexdigest())
    if source.stat().st_size != model.size or whole.hexdigest() != model.digest:
        raise ValueError("GGUF does not match the published size and SHA-256")
    text = "\n".join([model.repo, model.revision, model.filename, model.digest, str(model.size),
                      f"ranges {span} {ranges['WORKERS']}", *digests]) + "\n"
    # Replace the old pin only after the source has passed verification.
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        temporary.write_text(text)
        ranges["read_pin"](temporary)
        temporary.chmod(0o644)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Model pin: ranges={len(digests)} unique={len(set(digests))}")


def published_model(repo, revision, filename):
    if (not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or not re.fullmatch(r"[\w.-]+\.gguf", filename)):
        raise ValueError("supply a repository, an immutable 40-digit commit, and a GGUF filename")
    url = f"https://huggingface.co/api/models/{repo}/paths-info/{revision}"
    request = urllib.request.Request(url, data=json.dumps({"paths": [filename]}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        entries = json.load(response)
    entry = next(item for item in entries if item["path"] == filename)
    size, digest = entry["size"], entry["lfs"]["oid"]
    if size < 3 or not ranges["SHA256"].fullmatch(digest):
        raise ValueError("invalid published GGUF metadata")
    return ranges["Model"](repo, revision, filename, digest, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("filename")
    parser.add_argument("--source", type=Path, help="Use an existing GGUF after verifying it")
    parser.add_argument("--pin", type=Path, default=Path(__file__).with_name("model.pin"))
    args = parser.parse_args()
    model = published_model(args.repo, args.revision, args.filename)
    if args.source is not None:
        write_pin(model, args.source, args.pin)
        return
    with tempfile.TemporaryDirectory(prefix="aiah-model-update-") as directory:
        model_file = Path(directory) / "model.gguf"
        ranges["allocate"](model_file, model.size)
        span = ranges["RANGE_SIZE"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=ranges["WORKERS"]) as pool:
            list(pool.map(lambda start: ranges["fetch_range"](
                model, (start, min(start + span, model.size)), model_file, start, None,
            ), range(0, model.size, span)))
        write_pin(model, model_file, args.pin)


if __name__ == "__main__":
    main()
