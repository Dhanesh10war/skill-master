#!/usr/bin/env python3
"""Repository gate checker for Skill Master.

Enforces:
- No committed .env files or obvious secret token patterns.
- No hardcoded local user home paths in tracked/non-ignored text files.
- Valid YAML frontmatter (name, description) in every SKILL.md.
- Required layout for published entries under mcp-servers/* and skills/*/*.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}

TEXT_EXTENSIONS = {
    ".md",
    ".py",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".txt",
    ".sh",
    ".js",
    ".ts",
    ".cfg",
    ".ini",
}

LOCAL_PATH_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\"),
]

# Basic high-confidence prefixes built without embedding sample secrets.
SECRET_PATTERNS = [
    ("OpenAI/Anthropic-style key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]


def iter_files(root: Path):
    for path in root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def parse_frontmatter(skill_md: Path) -> dict[str, str] | None:
    """Parse flat YAML frontmatter, including folded/literal multiline scalars."""
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end == -1:
        return None
    lines = text[4:end].splitlines()
    meta: dict[str, str] = {}
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        idx += 1
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val in {">", ">-", ">+", "|", "|-", "|+"}:
            block: list[str] = []
            while idx < len(lines) and (lines[idx].startswith((" ", "\t")) or not lines[idx].strip()):
                part = lines[idx].strip()
                if part:
                    block.append(part)
                idx += 1
            meta[key] = " ".join(block)
        else:
            meta[key] = val.strip('"').strip("'")
    return meta


def has_tests(entry_dir: Path) -> bool:
    if (entry_dir / "tests").is_dir():
        return True
    return any(entry_dir.glob("test_*.py")) or any(entry_dir.glob("*.test.ts"))


def check_entries(errors: list[str]) -> None:
    mcp_root = ROOT / "mcp-servers"
    if mcp_root.is_dir():
        for entry in sorted(p for p in mcp_root.iterdir() if p.is_dir()):
            rel = entry.relative_to(ROOT)
            for req in ("README.md", "SKILL.md"):
                if not (entry / req).is_file():
                    errors.append(f"{rel}: missing required file {req}")
            if not ((entry / "pyproject.toml").is_file() or (entry / "package.json").is_file()):
                errors.append(f"{rel}: missing pyproject.toml or package.json")
            if not has_tests(entry):
                errors.append(f"{rel}: missing tests/ directory or test_*.py")
            if not (entry / "bench").is_dir():
                errors.append(f"{rel}: missing bench/ directory")

    skills_root = ROOT / "skills"
    if skills_root.is_dir():
        for category in sorted(p for p in skills_root.iterdir() if p.is_dir()):
            for entry in sorted(p for p in category.iterdir() if p.is_dir()):
                rel = entry.relative_to(ROOT)
                for req in ("README.md", "SKILL.md"):
                    if not (entry / req).is_file():
                        errors.append(f"{rel}: missing required file {req}")
                if not has_tests(entry):
                    errors.append(f"{rel}: missing tests/ directory or test_*.py")
                if not (entry / "bench").is_dir():
                    errors.append(f"{rel}: missing bench/ directory")


def main() -> int:
    errors: list[str] = []

    for path in iter_files(ROOT):
        rel = path.relative_to(ROOT)

        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            errors.append(f"{rel}: .env file must not be present in repository")
            continue

        if path.name == "SKILL.md":
            meta = parse_frontmatter(path)
            if meta is None:
                errors.append(f"{rel}: missing or malformed YAML frontmatter")
            else:
                for key in ("name", "description"):
                    if not meta.get(key):
                        errors.append(f"{rel}: frontmatter missing non-empty '{key}'")

        if path.resolve() == SELF:
            continue

        if path.suffix in TEXT_EXTENSIONS:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for lineno, line in enumerate(content.splitlines(), start=1):
                for pat in LOCAL_PATH_PATTERNS:
                    if pat.search(line):
                        errors.append(f"{rel}:{lineno}: hardcoded local home path detected")
                for label, pat in SECRET_PATTERNS:
                    if pat.search(line):
                        errors.append(f"{rel}:{lineno}: possible secret detected ({label})")

    check_entries(errors)

    if errors:
        print("Repository gate FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Repository gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
