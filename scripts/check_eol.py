#!/usr/bin/env python3
"""Fail if any tracked *.py worktree file has CRLF or mixed line endings.

The *.py pin in .gitattributes should make this impossible, but a bulk
`git checkout -- .` has been observed to revert .gitattributes and rewrite
worktrees under stale rules. This check is the backstop.
"""
from __future__ import annotations
import subprocess, sys

def main() -> int:
    out = subprocess.run(
        ["git", "ls-files", "--eol", "--", "*.py"],
        check=True, capture_output=True, text=True,
    ).stdout
    bad = [ln for ln in out.splitlines()
           if len(ln.split()) >= 2 and ln.split()[1] in {"w/crlf", "w/mixed"}]
    if bad:
        print("CRLF/mixed line endings in tracked *.py worktrees:", file=sys.stderr)
        for ln in bad: print("  " + ln, file=sys.stderr)
        print("\nFix per-path: git checkout -- <path>  (NOT `git checkout -- .`)",
              file=sys.stderr)
        return 1
    print("check-eol: ok")
    return 0

if __name__ == "__main__":
    sys.exit(main())
