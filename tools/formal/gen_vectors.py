# /// script
# requires-python = ">=3.10"
# ///
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal"
ANTT = ROOT / "third_party" / "rattle" / "antt" / "target" / "release" / "antt"
OUT = FORMAL / "vectors"

VECTORS = {
    "kv": ("KvVectors.antt", "allocator"),
    "kv_store": ("KvVectors.antt", "store"),
    "sampler": ("SamplerVectors.antt", "sampler"),
    "text": ("TextVectors.antt", "text"),
    "rl": ("RlVectors.antt", "rl"),
    "prefix_cache": ("PrefixCacheVectors.antt", "prefix_cache"),
}

SIMPLE = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'", "0": "\0"}


def unquote(literal: str) -> str:
    if len(literal) < 2 or literal[0] != '"' or literal[-1] != '"':
        raise ValueError(f"not a quoted text: {literal[:80]!r}")
    body, out, i = literal[1:-1], [], 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        e = body[i + 1]
        if e in SIMPLE:
            out.append(SIMPLE[e])
            i += 2
        elif e == "u" and body[i + 2] == "{":
            end = body.index("}", i)
            out.append(chr(int(body[i + 3 : end], 16)))
            i = end + 1
        elif e == "x":
            out.append(chr(int(body[i + 2 : i + 4], 16)))
            i += 4
        else:
            raise ValueError(f"unknown escape \\{e}")
    return "".join(out)


def normal_form(file: str, name: str) -> str:
    run = subprocess.run(
        [str(ANTT), "nf", str(FORMAL / "src" / file), name],
        cwd=FORMAL,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith('"')]
    if run.returncode != 0 or len(lines) != 1:
        sys.exit(f"antt nf {file} {name} failed ({run.returncode}):\n{run.stdout}\n{run.stderr}")
    return unquote(lines[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for module, (file, name) in VECTORS.items():
        if only and module not in only:
            continue
        cases = json.loads(normal_form(file, name))
        if not isinstance(cases, list) or not all({"input", "output"} <= set(c) for c in cases):
            sys.exit(f"{module}: expected a list of {{input, output}} cases")
        text = json.dumps(cases, indent=2, ensure_ascii=False) + "\n"
        (OUT / f"{module}.json").write_text(text, encoding="utf-8")
        print(f"{module}: {len(cases)} cases")


if __name__ == "__main__":
    main()
