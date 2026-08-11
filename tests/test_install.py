"""Tests for LaunchAgent management -- above all, that duplicates cannot hide."""

import plistlib
from pathlib import Path

import pytest

from phone_ctmc import install


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """
    A real project-shaped directory with a DELIBERATELY UNRELATED NAME.

    The matcher used to require the literal string "phone-ctmc" in the argv,
    which is only the directory name the README happens to suggest. Cloning the
    repo under its own published name (CTMCphone) silently disabled duplicate
    detection, --status and --uninstall. Naming this fixture directory
    something else keeps that regression caught.
    """
    d = tmp_path / "totally-different-name"
    (d / ".venv" / "bin").mkdir(parents=True)
    for f in ("collect.py", "ctmc.py", "normalize.py"):
        (d / f).write_text("# stub\n")
    (d / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")
    monkeypatch.setattr(install, "PROJECT", d)
    return d


def good_plist(project: Path, label: str = "com.phone-ctmc.collect") -> dict:
    return {
        "Label": label,
        "ProgramArguments": [
            str(project / ".venv" / "bin" / "python"), "-E", "-s",
            str(project / "collect.py"), "--quiet", "--report",
        ],
    }

# An XML comment containing `--` is illegal XML. plutil -lint accepts it,
# Python's parser rejects it, and an earlier hand-written plist hit exactly
# this. Such a file still loads in launchd, so it must still be detected.
MALFORMED_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <!-- throttled with --min-interval-hours=20 -->
    <key>Label</key><string>com.old.collect</string>
    <key>ProgramArguments</key>
    <array>
      <string>{proj}/.venv/bin/python</string>
      <string>{proj}/collect.py</string>
    </array>
</dict>
</plist>
"""


@pytest.fixture()
def agents(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "AGENTS_DIR", tmp_path)
    monkeypatch.setattr(install, "PLIST_PATH", tmp_path / f"{install.LABEL}.plist")
    return tmp_path


def test_malformed_plist_is_still_detected(agents, project):
    """Regression: `except Exception: continue` silently hid two live agents."""
    p = agents / "com.old.collect.plist"
    p.write_bytes(MALFORMED_TEMPLATE.format(proj=project).encode())
    with pytest.raises(Exception):
        plistlib.loads(p.read_bytes())          # confirms it really is unparseable
    assert install._invokes_collector(p) is True
    assert install.find_agents() == [p]


def test_well_formed_plist_is_detected(agents, project):
    p = agents / "com.phone-ctmc.collect.plist"
    p.write_bytes(plistlib.dumps(good_plist(project)))
    assert install.find_agents() == [p]


def test_unrelated_agents_are_left_alone(agents):
    other = {"Label": "com.spotify.webhelper",
             "ProgramArguments": ["/Applications/Spotify.app/helper"]}
    (agents / "com.spotify.webhelper.plist").write_bytes(plistlib.dumps(other))
    assert install.find_agents() == []


def test_a_collect_py_from_another_project_is_not_ours(agents):
    other = {"Label": "com.someone.other",
             "ProgramArguments": ["/opt/unrelated/collect.py"]}
    (agents / "com.someone.other.plist").write_bytes(plistlib.dumps(other))
    assert install.find_agents() == []


def test_unreadable_file_does_not_crash_the_scan(agents):
    (agents / "empty.plist").write_bytes(b"")
    (agents / "junk.plist").write_bytes(b"\x00\x01\x02")
    assert install.find_agents() == []


def test_find_agents_reports_every_duplicate(agents, project):
    for lbl in ("a", "b", "c"):
        (agents / f"com.{lbl}.plist").write_bytes(
            plistlib.dumps(good_plist(project, f"com.{lbl}"))
        )
    assert len(install.find_agents()) == 3


def test_status_fails_when_duplicates_exist(agents, project, capsys):
    """
    status() also returns 1 for ZERO agents, so a bare `== 1` passes even when
    find_agents() is broken and returns nothing. Assert the duplicate-specific
    message too.
    """
    for lbl in ("a", "b"):
        (agents / f"com.{lbl}.plist").write_bytes(
            plistlib.dumps(good_plist(project, f"com.{lbl}"))
        )
    assert len(install.find_agents()) == 2, "fixture did not produce duplicates"
    assert install.status() == 1
    out = capsys.readouterr()
    assert "more than one" in (out.err + out.out).lower()


def test_status_reports_missing_agent(agents):
    assert install.status() == 1


def test_uninstall_removes_all_matching(agents, project, monkeypatch):
    monkeypatch.setattr(install, "unload", lambda p: None)
    for lbl in ("a", "b"):
        (agents / f"com.{lbl}.plist").write_bytes(
            plistlib.dumps(good_plist(project, f"com.{lbl}"))
        )
    assert install.uninstall(verbose=False) == 2
    assert install.find_agents() == []


def test_generated_plist_is_parseable_and_hardened():
    """The plist we emit must not repeat the malformed-XML mistake."""
    d = plistlib.loads(plistlib.dumps(install.build_plist()))
    assert d["Label"] == install.LABEL
    assert "-E" in d["ProgramArguments"] and "-s" in d["ProgramArguments"]
    assert d["StartInterval"] == 86_400
    assert d["RunAtLoad"] is True


def test_label_is_user_neutral():
    """
    The label must not embed a username or home directory, so the same plist
    works for anyone who installs the project.
    """
    assert install.LABEL == "com.phone-ctmc.collect"
    assert "/" not in install.LABEL and install.LABEL.count(".") >= 1
    assert Path.home().name not in install.LABEL


# The raw-text fallback must scan ProgramArguments only. Scanning the whole
# file matched any unparseable plist that merely MENTIONED this project --
# including in a comment -- and find_agents() callers delete what they match.
UNRELATED_BUT_MENTIONS_US = b"""<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <!-- unrelated job; migrated away from phone-ctmc/collect.py last year -->
    <key>Label</key><string>com.corp.payroll</string>
    <key>ProgramArguments</key>
    <array><string>/opt/corp/payroll</string></array>
    <key>Broken</key>
</dict>
</plist>
"""


def test_unrelated_unparseable_plist_is_not_claimed(agents):
    """A stranger's broken agent must never be matched, hence never deleted."""
    p = agents / "com.corp.payroll.plist"
    p.write_bytes(UNRELATED_BUT_MENTIONS_US)
    with pytest.raises(Exception):
        plistlib.loads(p.read_bytes())          # genuinely unparseable
    assert install._invokes_collector(p) is False
    assert install.find_agents() == []


def test_unparseable_plist_with_no_program_arguments_is_not_claimed(agents):
    p = agents / "com.corp.other.plist"
    p.write_bytes(b"<plist><dict><key>Label</key><string>phone-ctmc collect.py"
                  b"</string><key>Oops</key></dict>")
    assert install._invokes_collector(p) is False


# --------------------------------------------------------------------------
# the round trip: does install.py recognise what install.py installs?
# --------------------------------------------------------------------------

def test_install_recognises_its_own_generated_plist(agents, project):
    """
    The missing test. build_plist() and _invokes_collector() must agree, or
    duplicate detection, --status and --uninstall all silently no-op. The
    `project` fixture is deliberately NOT named phone-ctmc, so a matcher that
    depends on the directory name fails here.
    """
    p = agents / f"{install.LABEL}.plist"
    p.write_bytes(plistlib.dumps(install.build_plist()))
    assert install._invokes_collector(p) is True
    assert install.find_agents() == [p]


@pytest.mark.parametrize("dirname", ["CTMCphone", "phone-ctmc", "ctmc_phone",
                                     "screentime", "a"])
def test_recognised_whatever_the_clone_is_called(tmp_path, monkeypatch, dirname):
    d = tmp_path / dirname
    (d / ".venv" / "bin").mkdir(parents=True)
    for f in ("collect.py", "ctmc.py", "normalize.py"):
        (d / f).write_text("# stub\n")
    monkeypatch.setattr(install, "PROJECT", d)
    argv = f"{d}/.venv/bin/python -E -s {d}/collect.py --quiet"
    assert install._argv_is_ours(argv) is True, f"inert when cloned as {dirname!r}"


def test_a_collect_py_that_is_not_this_project_is_ignored(tmp_path, monkeypatch):
    """Someone else's collect.py, in a directory that is not this project."""
    mine = tmp_path / "mine"
    (mine).mkdir()
    for f in ("collect.py", "ctmc.py", "normalize.py"):
        (mine / f).write_text("# stub\n")
    monkeypatch.setattr(install, "PROJECT", mine)

    theirs = tmp_path / "theirs"
    theirs.mkdir()
    (theirs / "collect.py").write_text("# unrelated\n")
    assert install._argv_is_ours(f"/usr/bin/python {theirs}/collect.py") is False


# A plist that will not parse AND whose comment contains a full, well-formed
# ProgramArguments block naming this project, while the REAL one is unrelated.
# Matching the comment would unload and delete a stranger's job.
COMMENTED_DECOY = """<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <!-- migrated from:
         <key>ProgramArguments</key>
         <array><string>{proj}/collect.py</string></array>
      -- old setup, kept for reference -->
    <key>Label</key><string>com.corp.backup</string>
    <key>ProgramArguments</key>
    <array><string>/usr/bin/rsync</string><string>/critical</string></array>
    <key>Broken</key>
</dict>
</plist>
"""


def test_commented_out_program_arguments_are_not_claimed(agents, project):
    p = agents / "com.corp.backup.plist"
    p.write_bytes(COMMENTED_DECOY.format(proj=project).encode())
    with pytest.raises(Exception):
        plistlib.loads(p.read_bytes())          # genuinely unparseable
    assert install._invokes_collector(p) is False, (
        "matched a commented-out block; this agent would have been deleted"
    )
    assert install.find_agents() == []


def test_unterminated_comment_does_not_expose_its_contents(agents, project):
    """A `--` inside a comment is what makes these files unparseable."""
    p = agents / "com.corp.other.plist"
    p.write_bytes(
        f"<plist><dict><!-- see {project}/collect.py -- notes\n"
        f"<key>ProgramArguments</key><array><string>{project}/collect.py"
        f"</string></array></dict></plist>".encode()
    )
    assert install._invokes_collector(p) is False
