#!/usr/bin/env python3
"""
install.py — install, inspect, or remove the daily collector LaunchAgent.

All paths are derived from this file's location, so the project can live
anywhere and be copied between machines without editing anything.

    python install.py            install or refresh (removes any duplicates)
    python install.py --status   show what is currently scheduled
    python install.py --uninstall

DUPLICATE PROTECTION
--------------------
Every run scans ~/Library/LaunchAgents for *any* agent that invokes a
collect.py -- including ones left behind by an earlier install under a
different label -- unloads them, and deletes their plists. Exactly one agent
survives. `--status` fails loudly if that invariant is ever violated, so a
stale job cannot quietly sit there consuming resources.
"""

from __future__ import annotations

import argparse
import plistlib
import re
import subprocess
import sys
from pathlib import Path

from phone_ctmc.paths import PROJECT
LABEL = "com.phone-ctmc.collect"

AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
PLIST_PATH = AGENTS_DIR / f"{LABEL}.plist"

INTERVAL_SECONDS = 86_400  # daily


def _python() -> Path:
    """This project's private interpreter -- the binary that holds Full Disk Access."""
    venv = PROJECT / ".venv" / "bin" / "python"
    return venv if venv.exists() else Path(sys.executable)


def _domain() -> str:
    import os

    return f"gui/{os.getuid()}"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True)


def build_plist() -> dict:
    return {
        "Label": LABEL,
        # -E ignores PYTHON* env vars, -s skips user site-packages. Both are
        # code-injection paths into an interpreter holding Full Disk Access.
        "ProgramArguments": [
            str(_python()), "-E", "-s", "-m", "phone_ctmc.collect",
            "--quiet", "--report",
        ],
        "WorkingDirectory": str(PROJECT),
        "RunAtLoad": True,          # "when I turn on my Mac"
        "StartInterval": INTERVAL_SECONDS,
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin"},
        "StandardOutPath": str(PROJECT / "data" / "launchd.out.log"),
        "StandardErrorPath": str(PROJECT / "data" / "launchd.err.log"),
        "ProcessType": "Background",
        "LowPriorityIO": True,
    }


PACKAGE = "phone_ctmc"
MODULE = f"{PACKAGE}.collect"


def _looks_like_a_collector_dir(d: Path) -> bool:
    """A repo root holding this project (used to recognise other clones)."""
    pkg = d / "src" / PACKAGE
    return all((pkg / f).exists() for f in ("collect.py", "ctmc.py", "normalize.py"))


def _argv_is_ours(argv: str) -> bool:
    """
    Does this argv invoke THIS project's collector?

    Matches on resolved paths, never on a name substring. An earlier version
    required the literal text "phone-ctmc" in the argv, which is the directory
    name used in the README -- so cloning the repository under its own
    published name (CTMCphone) made this return False, silently disabling
    duplicate detection, `--status` and `--uninstall` for anyone who followed
    the default instructions.
    """
    if MODULE not in argv and "collect.py" not in argv:
        return False

    root = str(PROJECT.resolve())
    if root in argv:
        return True

    # Another clone of this project, wherever it lives. The interpreter path
    # normally sits inside the clone, so walk up from every token looking for a
    # repo root that contains the package.
    for tok in argv.split():
        try:
            here = Path(tok).resolve()
        except OSError:
            continue
        for cand in (here, *here.parents):
            if _looks_like_a_collector_dir(cand):
                return True
    return False


def _invokes_collector(p: Path) -> bool:
    """
    Does this plist run our collector?

    Falls back to a raw-text scan when the plist will not parse. A malformed
    plist can still be loaded in launchd and still burn resources -- an earlier
    hand-written version of this file was rejected by Python's XML parser
    (a `--` inside an XML comment, which `plutil -lint` accepts but XML
    forbids), and treating "unparseable" as "not ours" silently hid two live
    duplicate agents. Never skip on parse failure.
    """
    try:
        raw = p.read_bytes()
    except OSError:
        # Unreadable, not absent. Claiming it is safer than ignoring it: the
        # whole point of this scan is that a job we cannot see is a job we
        # cannot stop.
        return p.stem == LABEL
    try:
        argv = " ".join(str(x) for x in plistlib.loads(raw).get("ProgramArguments", []))
    except Exception:
        # Scan ONLY the ProgramArguments array, never the whole file. Matching
        # the raw bytes would claim any unparseable plist that merely mentions
        # this project anywhere -- including in a comment -- and find_agents()
        # callers delete what they match.
        text = raw.decode("utf-8", "replace")
        # Strip comments FIRST. The very thing that makes a plist unparseable is
        # often malformed comment markup, which leaves comment text inside the
        # scan window -- so a commented-out ProgramArguments block would be read
        # as the real one, and find_agents() callers delete what they match.
        text = re.sub(r"<!--.*?(?:-->|$)", "", text, flags=re.S)
        m = re.search(r"<key>\s*ProgramArguments\s*</key>\s*<array>(.*?)</array>",
                      text, re.S | re.I)
        if not m:
            return False
        argv = " ".join(re.findall(r"<string>(.*?)</string>", m.group(1), re.S))
    # Our own label always counts, so an install whose project directory has
    # since been moved or deleted can still be found and removed.
    return _argv_is_ours(argv) or p.stem == LABEL


def find_agents() -> list[Path]:
    """Every LaunchAgent plist that runs a collect.py, whatever its label."""
    if not AGENTS_DIR.is_dir():
        return []
    return [p for p in sorted(AGENTS_DIR.glob("*.plist")) if _invokes_collector(p)]


def unload(plist: Path) -> None:
    label = plist.stem
    _run("launchctl", "bootout", f"{_domain()}/{label}")
    _run("launchctl", "unload", "-w", str(plist))  # pre-Sequoia fallback


def uninstall(verbose: bool = True) -> int:
    n = 0
    for p in find_agents():
        unload(p)
        p.unlink(missing_ok=True)
        n += 1
        if verbose:
            print(f"  removed {p.name}")
    return n


def install() -> int:
    if sys.platform != "darwin":
        print("error: launchd is macOS-only", file=sys.stderr)
        return 2

    stale = [p for p in find_agents() if p != PLIST_PATH]
    if stale:
        print(f"removing {len(stale)} stale agent(s):")
        for p in stale:
            unload(p)
            p.unlink(missing_ok=True)
            print(f"  removed {p.name}")

    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT / "data").mkdir(exist_ok=True)

    unload(PLIST_PATH)  # refresh in place if already present
    PLIST_PATH.write_bytes(plistlib.dumps(build_plist()))
    PLIST_PATH.chmod(0o644)

    r = _run("launchctl", "bootstrap", _domain(), str(PLIST_PATH))
    if r.returncode != 0:
        print(f"error: bootstrap failed: {r.stderr.strip()}", file=sys.stderr)
        return 1

    print(f"installed {LABEL}")
    print(f"  python  {_python()}")
    print(f"  module  -m {MODULE}")
    print(f"  runs    at login, then every {INTERVAL_SECONDS // 3600}h "
          f"(collect.py throttles to at most once per 20h)")
    return status(quiet_ok=True)


def status(quiet_ok: bool = False) -> int:
    agents = find_agents()
    if not agents:
        print("no collector agent installed")
        return 1

    print(f"{len(agents)} collector agent(s) in {AGENTS_DIR}:")
    for p in agents:
        r = _run("launchctl", "print", f"{_domain()}/{p.stem}")
        state = exit_code = "?"
        for line in r.stdout.splitlines():
            s = line.strip()
            if s.startswith("state = "):
                state = s.split("=", 1)[1].strip()
            elif s.startswith("last exit code = "):
                exit_code = s.split("=", 1)[1].strip()
        loaded = "loaded" if r.returncode == 0 else "NOT LOADED"
        print(f"  {p.name}  [{loaded}] state={state} last_exit={exit_code}")

    if len(agents) > 1:
        print("\nERROR: more than one collector agent is installed.", file=sys.stderr)
        print("Run `python install.py` to collapse them to one.", file=sys.stderr)
        return 1
    if not quiet_ok:
        print("\nOK: exactly one agent installed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    a = ap.parse_args(argv)

    if a.status:
        return status()
    if a.uninstall:
        n = uninstall()
        print(f"removed {n} agent(s)" if n else "nothing to remove")
        return 0
    return install()


if __name__ == "__main__":
    raise SystemExit(main())
