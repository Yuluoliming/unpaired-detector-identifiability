"""Privacy scan for the public release tree (R12).

Scans every tracked file in the release repository for local paths, e-mail
addresses, user names, credentials, CJK text and build junk. Binary files are
skipped for text patterns; forbidden path segments are checked on file names.
Exit code 0 = clean, 1 = findings.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release")

TEXT_PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("windows-user-path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+", re.I)),
    ("unix-home-path", re.compile(r"(?<![\w.])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("workspace-path", re.compile(r"\.dsh[\\/]|/sessions/|Desktop[\\/]+(?:dimuon_anchor|otus)", re.I)),
    ("local-user", re.compile(r"AhrixMarin|otus_rebirth|otus_fastsim", re.I)),
    ("credential", re.compile(r"(?:api[_-]?key|secret|password|passwd|access[_-]?token)\s*[:=]\s*\S+", re.I)),
    ("cjk", re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")),
    ("abs-temp", re.compile(r"[A-Za-z]:[\\/]+[^\s\"']*Temp[\\/]", re.I)),
    ("process-record", re.compile(r"(?i)\bclaude\b|\bdeepseek\b")),
    ("process-round", re.compile(r"(?i:\bround[ _-]?[0-9]+\b)|\bF[0-9]{1,2}(?=[:.])")),
    ("internal-record", re.compile(r"(?i)RESPONSE_NOTES|REVIEW_ROUND|deliverables/")),
]
NAME_PATTERNS = [
    ("junk-dir", re.compile(r"(^|[\\/])(?:__pycache__|\.pytest_cache|\.ipynb_checkpoints|\.dsh[^\\/]*)([\\/]|$)")),
    ("backup", re.compile(r"\.bak(?:_|$|\.)")),
]
BINARY_SUFFIXES = {".npz", ".png", ".pdf", ".pt", ".onnx", ".gz", ".zip", ".root"}


def tracked_files(root: Path = REPO) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=REPO,
                        help="release tree to scan (default: release/dimuon_anchor)")
    args = parser.parse_args()
    root = args.target.resolve()
    findings: list[str] = []
    files = tracked_files(root)
    for path in files:
        rel = path.relative_to(root).as_posix()
        for label, pattern in NAME_PATTERNS:
            if pattern.search(rel):
                findings.append(f"{rel}: forbidden name ({label})")
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        except FileNotFoundError:
            findings.append(f"{rel}: tracked but missing")
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pattern in TEXT_PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{lineno}: {label}: {line.strip()[:160]}")
    print(f"scanned {len(files)} tracked files")
    if findings:
        print(f"FINDINGS {len(findings)}")
        for item in findings:
            print(item)
        return 1
    print("CLEAN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
