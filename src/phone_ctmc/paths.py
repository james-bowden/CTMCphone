#!/usr/bin/env python3
"""
paths.py — where this project may write, and with what permissions.

Everything that touches the filesystem goes through here. Two concerns:

WHERE. The collector runs with Full Disk Access, so a stray argument must not
be able to clobber something outside the project. `guard_write_path` resolves
symlinks and rejects anything outside the roots it is given.

WHO CAN READ IT. The output is a minute-by-minute record of which apps someone
uses, which is as personal as this project gets. Python's `mkdir` and `open`
respect the process umask, which on macOS is normally 022 -- so directories
land at 0755 and files at 0644, and every local account is in group `staff`.
On a fresh clone that leaves the Screen Time database and the rendered report
readable by any other user on the machine. `secure_dir` and `secure_file`
tighten that to owner-only rather than relying on the umask being strict.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/phone_ctmc/paths.py -> repo root
PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data"
OUT_DIR = PROJECT / "out"

DIR_MODE = 0o700
FILE_MODE = 0o600


def guard_write_path(p: Path, roots: tuple[Path, ...]) -> Path:
    """
    Resolve `p` and refuse it if it falls outside `roots`.

    Resolution happens first, so `..` traversal and symlinks pointing out of
    the project are both caught. Roots are passed explicitly rather than read
    from a module global so callers stay testable.
    """
    rp = Path(p).expanduser().resolve()
    allowed = tuple(Path(r).resolve() for r in roots)
    if not any(rp == root or root in rp.parents for root in allowed):
        raise PermissionError(
            f"refusing to write outside {', '.join(str(r) for r in allowed)}: {rp}\n"
            "This project runs with Full Disk Access and only ever writes to its "
            "own data/ and out/ directories."
        )
    return rp


def secure_dir(p: Path) -> Path:
    """Create a directory owner-only, and tighten it if it already exists."""
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p, DIR_MODE)
    except OSError:
        pass          # a read-only or exotic filesystem is not worth failing on
    return p


def secure_file(p: Path) -> Path:
    """Tighten an existing file to owner-only. Safe to call on a missing path."""
    p = Path(p)
    try:
        if p.exists():
            os.chmod(p, FILE_MODE)
    except OSError:
        pass
    return p


def secure_tree(root: Path) -> int:
    """
    Tighten everything under `root`. Used to repair a store created before
    these permissions existed, or by a run with a looser umask.
    """
    root = Path(root)
    if not root.exists():
        return 0
    n = 0
    secure_dir(root)
    n += 1
    for p in root.rglob("*"):
        if p.is_dir():
            secure_dir(p)
        else:
            secure_file(p)
        n += 1
    return n
