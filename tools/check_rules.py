#!/usr/bin/env python3
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_MD = {"README.md", "AGENTS.md"}
C_LIKE = {".rs", ".metal", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm"}
HASH_COMMENTED = {"Makefile", ".toml", ".sh", ".yml", ".yaml", ".gitignore", ".gitmodules", ".gitattributes"}
PY_DIRECTIVE = re.compile(r"#\s*(noqa|type:|pragma|fmt:|ruff:|isort:|pyright:|mypy:)")
UNIT_TEST = re.compile(r"#\[\s*(cfg\s*\(\s*test\s*\)|test\b|[a-z_]+::test\b)|\bmod\s+tests?\b")


def files():
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    for name in out.decode().split("\0"):
        path = ROOT / name
        if name and path.is_file() and not name.startswith("third_party/"):
            yield name, path


def line_of(src, offset):
    return src.count("\n", 0, offset) + 1


def c_like_comments(src, rust):
    found = []
    i, n = 0, len(src)
    while i < n:
        c, nx = src[i], src[i + 1 : i + 2]
        if c == "/" and nx == "/":
            found.append(i)
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and nx == "*":
            found.append(i)
            depth, j = 1, i + 2
            while j < n and depth:
                if rust and src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            i = j
            continue
        if rust and c in "rbc" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            raw = re.match(r"(br|cr|r)(#*)\"", src[i:])
            if raw:
                hashes = raw.group(2)
                end = src.find('"' + hashes, i + len(raw.group(0)))
                i = n if end < 0 else end + 1 + len(hashes)
                continue
            if re.match(r"[bc]\"", src[i:]):
                i += 1
                c = '"'
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            i = j + 1
            continue
        if c == "'":
            if nx == "\\":
                i = src.find("'", i + 3) + 1
            elif i + 2 < n and src[i + 2] == "'":
                i += 3
            elif not rust:
                i = src.find("'", i + 1) + 1
            else:
                i += 1
            continue
        i += 1
    return [line_of(src, k) for k in found]


def antt_comments(src):
    found = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"':
            j = i + 1
            while j < n and src[j] not in '"\n':
                j += 2 if src[j] == "\\" else 1
            i = j + 1
            continue
        if src.startswith("{-", i):
            found.append(i)
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("{-", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("-}", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            i = j
            continue
        if src.startswith("--", i) and (i == 0 or src[i - 1] in " \t\n()[]{};,"):
            found.append(i)
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        i += 1
    return [line_of(src, k) for k in found]


def python_comments(src):
    lines = []
    in_script = False
    script = set()
    for k, text in enumerate(src.split("\n"), 1):
        if text.strip() == "# /// script":
            in_script = True
        if in_script:
            script.add(k)
            if text.strip() == "# ///":
                in_script = False
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        row = tok.start[0]
        if row in script or (row == 1 and tok.string.startswith("#!")) or PY_DIRECTIVE.match(tok.string):
            continue
        lines.append(row)
    return lines


def python_docstrings(tree):
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                lines.append(first.lineno)
    return lines


def private(name):
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def private_uses(tree, packages):
    modules = set()
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in packages:
                    modules.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in packages:
            for alias in node.names:
                if private(alias.name):
                    lines.append(node.lineno)
                else:
                    modules.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and private(node.attr):
            base = node.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name) and base.id in modules:
                lines.append(node.lineno)
    return lines


def python_packages():
    return {p.parent.name for p in ROOT.glob("agent/**/__init__.py") if "tests" not in p.parts and ".venv" not in p.parts}


def hash_comments(src):
    lines = []
    for k, text in enumerate(src.split("\n"), 1):
        if text.lstrip().startswith("#") and not (k == 1 and text.startswith("#!")):
            lines.append(k)
    return lines


def check():
    packages = python_packages()
    violations = []
    for name, path in files():
        parts = Path(name).parts
        suffix = path.suffix if path.suffix else path.name
        if suffix == ".md" and name not in ALLOWED_MD:
            violations.append((name, 1, "documentation file outside README.md / AGENTS.md"))
            continue
        try:
            src = path.read_text()
        except UnicodeDecodeError:
            continue
        if suffix in C_LIKE:
            for k in c_like_comments(src, suffix == ".rs"):
                violations.append((name, k, "comment"))
            if suffix == ".rs" and "src" in parts:
                for m in UNIT_TEST.finditer(src):
                    violations.append((name, line_of(src, m.start()), "unit test in src/"))
        elif suffix == ".antt":
            for k in antt_comments(src):
                violations.append((name, k, "comment"))
        elif suffix == ".py":
            for k in python_comments(src):
                violations.append((name, k, "comment"))
            tree = ast.parse(src, name)
            for k in python_docstrings(tree):
                violations.append((name, k, "docstring"))
            if "tests" in parts:
                for k in private_uses(tree, packages):
                    violations.append((name, k, "test reaches a private name"))
        elif suffix in HASH_COMMENTED:
            for k in hash_comments(src):
                violations.append((name, k, "comment"))
    return violations


def main():
    violations = check()
    for name, line, rule in sorted(violations):
        print(f"{name}:{line}: {rule}")
    if violations:
        print(f"{len(violations)} rule violations", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
