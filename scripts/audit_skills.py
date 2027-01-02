#!/usr/bin/env python3
"""Audit all SKILL.md files in skill-master for lean routing hygiene.

Checks:
- Frontmatter name/description present and non-empty
- Description word count (recommended 25..55 words for entries)
- SKILL.md line budget (<= 150 lines)
- Local relative references to references/, scripts/, examples/ exist on disk
- Trigger-term Jaccard overlap across sibling entry descriptions (< 0.25)

Exit codes:
  0: All checks pass
  1: One or more hygiene issues found
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REF_RE = re.compile(r"`((?:references|scripts|examples)/[A-Za-z0-9._/-]+)`")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "not", "of", "on", "or", "the", "to", "use", "via", "when", "with",
    "do", "only", "no", "pure", "up", "true", "false",
}


def parse_frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end == -1:
        return {}
    lines = text[4:end].splitlines()
    meta: dict[str, str] = {}
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        i += 1
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        k, v = k.strip(), v.strip()
        if v in {">", ">-", ">+", "|", "|-", "|+"}:
            parts: list[str] = []
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                p = lines[i].strip()
                if p:
                    parts.append(p)
                i += 1
            meta[k] = " ".join(parts)
        else:
            meta[k] = v.strip('"').strip("'")
    return meta


def tokenize_keywords(desc: str) -> set[str]:
    # Strip "Do not use ..." negative clause before measuring positive overlap!
    pos = re.split(r"do not use\b", desc, maxsplit=1, flags=re.I)[0]
    toks = re.findall(r"[a-z0-9_]+", pos.lower())
    return {t for t in toks if len(t) > 2 and t not in STOPWORDS}


def audit_skill(skill_md: Path, is_template: bool) -> dict[str, Any]:
    text = skill_md.read_text(encoding="utf-8")
    meta = parse_frontmatter(text)
    desc = meta.get("description", "")
    lines = len(text.splitlines())
    byte_len = len(text.encode("utf-8"))
    words = len(text.split())
    desc_words = len(desc.split())
    est_tokens = round(len(text) / 4)

    issues: list[str] = []
    if not meta.get("name"):
        issues.append("missing frontmatter 'name'")
    if not desc:
        issues.append("missing frontmatter 'description'")
    elif not is_template:
        if not (25 <= desc_words <= 55):
            issues.append(f"description words {desc_words} outside 25..55 budget")
        if "do not use" not in desc.lower():
            issues.append("description missing explicit 'Do not use' boundary")
    if lines > 150:
        issues.append(f"SKILL.md line count {lines} exceeds 150")

    missing_refs: list[str] = []
    if not is_template:
        for rel_ref in sorted(set(REF_RE.findall(text))):
            if not (skill_md.parent / rel_ref).is_file():
                missing_refs.append(rel_ref)
                issues.append(f"broken relative ref: {rel_ref}")

    return {
        "path": str(skill_md.relative_to(ROOT)),
        "name": meta.get("name", ""),
        "is_template": is_template,
        "lines": lines,
        "bytes": byte_len,
        "words": words,
        "est_tokens_chars_div_4": est_tokens,
        "desc_words": desc_words,
        "has_negative_boundary": "do not use" in desc.lower(),
        "missing_refs": missing_refs,
        "issues": issues,
        "description": desc,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit SKILL.md budgets, links, and trigger overlap.")
    parser.add_argument("--json", action="store_true", help="Emit compact JSON output.")
    args = parser.parse_args(argv)

    skill_files = sorted(ROOT.rglob("SKILL.md"))
    records: list[dict[str, Any]] = []
    for p in skill_files:
        if any(part in {".git", "node_modules", ".venv"} for part in p.parts):
            continue
        is_tpl = "templates" in p.parts
        records.append(audit_skill(p, is_tpl))

    entries = [r for r in records if not r["is_template"]]
    overlaps: list[dict[str, Any]] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = tokenize_keywords(entries[i]["description"]), tokenize_keywords(entries[j]["description"])
            union = a | b
            jaccard = len(a & b) / len(union) if union else 0.0
            overlaps.append({
                "pair": [entries[i]["name"], entries[j]["name"]],
                "shared_keywords": sorted(a & b),
                "jaccard": round(jaccard, 3),
                "collision": jaccard >= 0.25,
            })

    total_issues = sum(len(r["issues"]) for r in records) + sum(1 for o in overlaps if o["collision"])
    report = {
        "status": "ok" if total_issues == 0 else "error",
        "skills": [{k: v for k, v in r.items() if k != "description"} for r in records],
        "sibling_overlaps": overlaps,
        "total_issues": total_issues,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in records:
            tag = "OK" if not r["issues"] else "FAIL"
            print(f"[{tag}] {r['path']}: lines={r['lines']} bytes={r['bytes']} est_tok={r['est_tokens_chars_div_4']} desc_words={r['desc_words']}")
            for iss in r["issues"]:
                print(f"   - {iss}")
        for o in overlaps:
            print(f"OVERLAP {o['pair'][0]} <-> {o['pair'][1]}: jaccard={o['jaccard']} shared={o['shared_keywords']}")
    return 0 if total_issues == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
