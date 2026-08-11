# CTMCphone

Model your iPhone usage as a **continuous-time Markov chain**: which apps follow
which, how long you stay in each, what you reach for when you pick up the phone,
and which apps hand you on instead of letting you put it down.

It reads Apple Screen Time data that iOS already syncs to your Mac, stores it in
a local SQLite database once a day, and renders an offline HTML report.

**Nothing leaves your machine** — with one opt-in exception you run by hand:
`icons.py` asks Apple's iTunes Search API for app artwork, which necessarily
tells Apple which apps you have. It is never run by the scheduled job. See
[Privacy](#privacy).

> **This code was written by Claude Code (Opus 5)**, directed and reviewed by
> the repository owner. Treat it accordingly: the statistics are tested — the
> estimator is validated by recovering a known generator from simulated data,
> and the browser's reimplementation of the maths is cross-checked against the
> Python — but read it yourself before trusting it with anything that matters.

![The explorer, running on simulated data](docs/img/explorer.png)

> The screenshot and the demo pages use **simulated data**. Try the real thing:
> download [`docs/demo.html`](docs/demo.html) and open it in a browser.

---

## What you get

- **A daily collector.** A `launchd` agent pulls new Screen Time intervals into
  `data/events.sqlite`. Idempotent, so overlapping runs never duplicate rows.
- **An interactive explorer** (`out/index.html`). Set any state to **on**,
  **hidden**, or **eliminated** and the whole model recomputes in the browser —
  no refitting. Switch between time (min/day) and probability, and between
  all-time, last-30-days and last-7-days.
- **A statistical report** (`out/report.html`). Transition matrices, the
  stationary distribution, `P(t) = expm(Qt)`, holding-time diagnostics, and
  simulated days drawn beside a real one.
- **Session structure.** Which apps are *gateways* (leaving them almost never
  ends the session) versus *terminal* (you put the phone down), and what you
  open the phone to, split by how long it had been off.

Removing a state is exact, not cosmetic: **hidden** keeps it in the model and
drops it from the display, while **eliminated** removes it via the Schur
complement `Q' = A − B D⁻¹ C`, re-routing every `i → removed → k` path as a
direct `i → k`. Useful for asking what your usage would look like without a
particular app.

## Requirements

- **macOS** and an **iPhone** signed into the same Apple account. Screen Time
  and `launchd` are macOS-only.
- Python 3.11–3.13 and [uv](https://docs.astral.sh/uv).
- Full Disk Access for one interpreter (the installer scopes this to a private
  copy, not your system Python).

Other device combinations are plausible but untested. The collector is the only
platform-specific piece — everything downstream operates on
`(state, start, end)` spans — so adapting it to another source is mostly a
matter of writing a new collector and leaving the rest alone.

## Setup

**[Read `INSTALL.md`](INSTALL.md).** It is written for a language model to
follow, and marks which steps need a human at the keyboard (macOS privacy
prompts cannot be scripted). If you are using Claude Code or similar, point it
at that file.

The short version:

```bash
git clone https://github.com/james-bowden/CTMCphone.git ~/phone-ctmc && cd ~/phone-ctmc
git clone https://github.com/ActivityWatch/aw-import-screentime.git vendor/aw-import-screentime
git -C vendor/aw-import-screentime checkout --detach 1297039793819b25f926289fb033d77c66786c50
python3 -m venv --copies .venv && uv sync --active
.venv/bin/python -m phone_ctmc.collect --force      # after granting Full Disk Access
.venv/bin/python -m phone_ctmc.install              # schedule the daily job
```

Two things that trip people up, both covered in detail in `INSTALL.md`:

1. On the Mac, **turn on "App & Website Activity" before "Share Across
   Devices."** The sharing toggle is rendered even when it does nothing; if
   activity tracking is off, clicking it fails silently with no error.
2. The venv must be created with `--copies`. A symlinked venv would push the
   Full Disk Access grant onto your system Python, and thus onto every script
   you ever run with it.

**Collect early.** Apple expires this data after roughly three weeks. Whatever
you do not collect before then is gone.

## Usage

```bash
.venv/bin/python -m phone_ctmc.collect --force        # collect now
.venv/bin/python -m phone_ctmc.interactive            # explorer  -> out/index.html
.venv/bin/python -m phone_ctmc.report                 # report    -> out/report.html
.venv/bin/python -m phone_ctmc.diagnostics            # do the model's assumptions hold?
.venv/bin/python -m phone_ctmc.icons                  # optional: fetch app icons (network)
.venv/bin/python -m phone_ctmc.demo                   # rebuild the simulated example
.venv/bin/python -m phone_ctmc.install --status       # non-zero if >1 agent is scheduled
```

Useful flags: `--gap-threshold` (seconds of inactivity counted as screen-off,
default 60), `--coverage` / `-k` / `--all-states`, `--no-group`.

## Privacy

The collector runs with Full Disk Access, so it is deliberately constrained:

- **No network.** The upstream decoder resolves app titles through Apple's
  iTunes Search API, which would send your bundle IDs off-device on every run.
  `collect.py` deliberately avoids that path, calling decode → stitch →
  filter directly; none of the five functions it imports reaches the network.
- **Read-only outside `data/` and `out/`.** Every write of collected data or
  rendered output passes `_guard_write_path`, which resolves symlinks and
  rejects traversal. (The log file and matplotlib's own cache directory are the
  exceptions, and neither contains usage data.)
- **The scheduled job deletes nothing.** `collect.py` contains no
  unlink/rmtree/remove of any kind, and neither does the vendored decoder. Two
  scripts you run by hand do delete: `install.py --uninstall` removes
  LaunchAgent plists that invoke this project's collector, and `demo.py`
  replaces its own scratch database.
- Invoked with `-E -s` so `PYTHONPATH`, `PYTHONSTARTUP` and user site-packages
  cannot inject code into a privileged interpreter.

`icons.py` is the single exception, and worth understanding before you run it:

- It sends **every bundle id in your database** to `itunes.apple.com`, then
  downloads artwork from `*.mzstatic.com`. That discloses which apps you have —
  including banking and health apps.
- Results are cached under `data/icons/`, so a second run re-requests only what
  it has not already resolved.
- It is opt-in, run by hand, and never invoked by the scheduled job. Everything
  works without it; states simply fall back to text labels.

Also note `install.py` removes any *stale* collector LaunchAgent every time it
runs, not only under `--uninstall`.

**`data/`, `out/` and `FINDINGS.md` are gitignored and must stay that way** —
they contain real usage history, bundle IDs and device identifiers. Share the
code, not the output.

## What the model is, and where it breaks

A CTMC says you sit in one state for a random time, then jump to another. Two
things describe it: how long you tend to stay, and where you go when you leave.
It suits this data because every switch time is recorded, so fitting is a
closed-form calculation (`q_ij = N_ij / T_i`) rather than a search. The explorer
has a **How it works** section with the full derivation.

Three honest limitations, all surfaced in the report rather than hidden:

- **Holding times are not exponential**, which a CTMC requires. App sessions are
  heavy-tailed and sleep is far too regular. The model fits the mean and gets
  the shape wrong, which distorts simulated paths most. A semi-Markov model is
  the natural upgrade: the transition matrix `P` stays exactly as fitted and
  only the holding distribution changes.
- **Unsynced time is indistinguishable from screen-off.** Only foreground apps
  are recorded, so any period the phone did not sync inflates the off states.
  Screen-on totals are a lower bound.
- **A single `Q` is a time-average.** Phone use is strongly circadian; the
  time-of-day diagnostic quantifies how much this matters for your data.

## Layout

All code lives in `src/phone_ctmc/`.

| Module | Role |
|---|---|
| `collect.py` | Reads Biome `App.InFocus`, appends to SQLite, renders both pages |
| `normalize.py` | Raw intervals → clean state path (off-states, merging, grouping) |
| `ctmc.py` | Estimator, stationary distribution, `P(t)`, Gillespie sampler, elimination |
| `diagnostics.py` | Holding-time, time-of-day and session-structure checks |
| `interactive.py` | The explorer |
| `report.py` | The static report |
| `names.py` | Bundle id → the name you see on your phone; state grouping |
| `icons.py` | App icon cache (the only networked script) |
| `install.py` | LaunchAgent install/status/uninstall; collapses duplicates |
| `demo.py` | Builds the simulated example in `docs/` |
| `paths.py` | Where the project may write, and with what permissions |

`pytest tests/` — 150+ tests. The estimator is validated by simulating from a
known generator and recovering it; the explorer's JavaScript is cross-checked
against the Python reference under `node`.

## License

[MIT](LICENSE) — use it, modify it, redistribute it, commercially or not.

## Credits

Screen Time decoding uses
[aw-import-screentime](https://github.com/ActivityWatch/aw-import-screentime)
by Erik Bjäreholt (ActivityWatch), which in turn uses
[ccl-segb](https://github.com/cclgroupltd/ccl-segb) to parse Apple's binary SEGB
format. Neither is vendored into this repository; both are fetched at install
time.
