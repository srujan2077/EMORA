#!/usr/bin/env python3
"""Execute this repository's Makefile recipes without make.

`make` is not installed on the development machine and there is no WSL or
Docker here, so until now every recipe had only ever been run as its literal
shell command copied out by hand. That proves the command works; it does not
prove the Makefile parses or that its recipes are the commands documented.
This runner reads the Makefile and executes the same recipes, so the Makefile
is exercised as a file.

Scope, deliberately small:

- It expands only the two variables this Makefile uses, `$(ROOT)` and
  `$(PYTHON)`. A recipe referencing any other `$(...)` is refused rather than
  guessed at: a runner that invents an expansion runs a *different* command
  from make while reporting success.
- It does not implement pattern rules, prerequisites, or rebuild logic.
  Targets run in the order given, every time.
- It is not a make replacement and does not try to be. Installing make is the
  better long-term answer; this exists so the Makefile is not untested until
  that happens.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"

# A target line: `name:` at column 0, with a name that does not start with a
# dot (so `.PHONY` is not mistaken for a target). The `(?!=)` keeps `NAME :=`
# assignments out.
TARGET_RE = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*):(?!=)\s*(.*)$")
ASSIGNMENT_RE = re.compile(r"^([A-Za-z0-9_]+)\s*[:?+]?=")
VARIABLE_RE = re.compile(r"\$\(([A-Za-z0-9_]+)\)")


def _venv_python() -> str:
    for candidate in (ROOT / ".venv" / "Scripts" / "python.exe",
                      ROOT / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return "python"


VARIABLES = {"ROOT": str(ROOT), "PYTHON": _venv_python()}


def parse_makefile(path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Return (target -> recipe lines, declaration order)."""
    targets: dict[str, list[str]] = {}
    order: list[str] = []
    current: str | None = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("\t"):
            if current is None:
                raise SystemExit(
                    f"{path.name}: recipe line outside any target: {raw!r}"
                )
            targets[current].append(raw[1:])
            continue
        if not raw.strip():
            current = None
            continue
        if raw.lstrip().startswith("#"):
            continue
        if raw.startswith(("ifeq", "ifneq", "else", "endif")):
            current = None
            continue
        if ASSIGNMENT_RE.match(raw):
            # Variables are supplied by this runner (ROOT, PYTHON). The
            # Makefile's own variable definitions, including the OS-conditional
            # VENV_PYTHON, are therefore not parsed.
            current = None
            continue
        match = TARGET_RE.match(raw)
        if match:
            name = match.group(1)
            if name not in targets:
                targets[name] = []
                order.append(name)
            current = name
            continue
        current = None

    return targets, order


def expand(line: str, target: str) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in VARIABLES:
            raise SystemExit(
                f"target {target!r}: recipe references $({name}), which this "
                "runner does not expand. Run that recipe by hand instead of "
                "trusting a guessed expansion."
            )
        return VARIABLES[name]

    expanded = VARIABLE_RE.sub(substitute, line)
    # `@` is make's "do not echo"; there is nothing to echo here.
    return expanded[1:] if expanded.startswith("@") else expanded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a Makefile target's recipes without make installed."
    )
    parser.add_argument("targets", nargs="*", help="Target(s) to run, in order.")
    parser.add_argument("--list", action="store_true", help="List targets and exit.")
    args = parser.parse_args(argv)

    targets, order = parse_makefile(MAKEFILE)

    if args.list or not args.targets:
        for name in order:
            print(f"{name}: {len(targets[name])} recipe line(s)")
        return 0

    unknown = [name for name in args.targets if name not in targets]
    if unknown:
        print(
            f"unknown target(s): {', '.join(unknown)}; known: {', '.join(order)}",
            file=sys.stderr,
        )
        return 2

    for name in args.targets:
        if not targets[name]:
            print(f"{name}: no recipes", file=sys.stderr)
            continue
        for line in targets[name]:
            command = expand(line, name)
            print(f"[{name}] {command}", file=sys.stderr)
            result = subprocess.run(command, shell=True, cwd=ROOT)
            if result.returncode != 0:
                print(
                    f"{name}: command failed with exit {result.returncode}",
                    file=sys.stderr,
                )
                return result.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
