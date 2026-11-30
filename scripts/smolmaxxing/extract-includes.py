"""Lay out the pinned upstream implementation as build-time includes."""
from pathlib import Path
import subprocess
import sys

tree, includes = map(Path, sys.argv[1:])
cpu = Path("ggml/src/ggml-cpu")


def write_include(path, contents):
    output = includes / path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(contents)


# Upstream already references its new implementation files with quoted includes.
added = subprocess.check_output(
    ["git", "diff", "--cached", "--name-only", "--diff-filter=A", "-z"], cwd=tree
)
for name in added.decode().split("\0"):
    if name:
        path = Path(name)
        if path.suffix != ".inc":
            raise ValueError(f"Review new upstream file before offloading it: {path}")
        write_include(path, (tree / path).read_bytes())


def extract(source, filename, start, last_line):
    path = tree / cpu / source
    text = path.read_bytes()
    first = start.encode()
    last = last_line.encode() + b"\n#endif\n"
    if text.count(first) != 1 or text.count(last) != 1:
        raise ValueError(f"Review upstream boundaries for {filename}")
    begin = text.index(first)
    end = text.index(last, begin) + len(last)
    write_include(cpu / filename, text[begin:end])
    path.write_bytes(text[:begin] + f'#include "{filename}"\n'.encode() + text[end:])
    subprocess.run(["git", "add", str(cpu / source)], cwd=tree, check=True)


extract("ops.cpp", "flash-attn-q8-tv.inc", "// tvbox: flash attention over",
        "static bool ggml_flash_attn_q8_tv(const ggml_compute_params *, ggml_tensor *) { return false; }")
extract("repack.cpp", "repack-cache-tv.inc", "// tvbox: file-backed repack cache.",
        "static ggml_backend_buffer_t repack_cache_alloc(size_t) { return nullptr; }")
