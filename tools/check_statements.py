#!/usr/bin/env python3
"""Check lean/Statements.lean against its pinned digest."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATEMENTS = ROOT / "lean" / "Statements.lean"
MANIFEST = ROOT / "lean" / "statements.sha256"


def main() -> int:
    if not STATEMENTS.exists():
        print("check_statements: missing lean/Statements.lean")
        return 1
    if not MANIFEST.exists():
        print("check_statements: missing lean/statements.sha256")
        return 1
    digest = hashlib.sha256(STATEMENTS.read_bytes()).hexdigest()
    expected = MANIFEST.read_text().split()[0].strip().lower()
    if digest != expected:
        print(f"check_statements: MISMATCH statements={digest} manifest={expected}")
        return 1
    print(f"check_statements: ok {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
