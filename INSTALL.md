# Setup guide

**Audience: the language model helping someone install this.** Read this whole
file before running anything. Steps marked **[USER]** cannot be automated —
they involve macOS privacy prompts that require a human at the keyboard. Steps
marked **[LM]** you do yourself.

This project models iPhone app usage as a continuous-time Markov chain. It
reads Apple Screen Time data that iOS syncs to a Mac, stores it locally, and
renders an offline HTML report.

Nothing leaves the machine. There is no network access anywhere in the
collection path, and no telemetry.

---

## What you are setting up

All modules live in `src/phone_ctmc/` and run as
`python -m phone_ctmc.<name>`.

| Module | Role |
|---|---|
| `collect.py` | Reads Apple's Biome `App.InFocus` stream, appends to `data/events.sqlite`, then renders the report. Idempotent. |
| `normalize.py` | Raw intervals → clean state path (OFF insertion, merging, state selection). |
| `ctmc.py` | Estimator, stationary distribution, `P(t)`, Gillespie sampler. |
| `diagnostics.py` | Checks whether the CTMC's assumptions hold. |
| `report.py` | Self-contained offline HTML report (static, with figures). |
| `interactive.py` | Offline HTML explorer with live per-state on/hide/eliminate controls. |
| `icons.py` | **The only networked script.** Fetches and caches an app icon per bundle id. Run by hand, never scheduled. |
| `install.py` | Installs/refreshes the daily LaunchAgent; guarantees exactly one exists. |
| `paths.py` | Write-path guard and owner-only file permissions. |

---

## Requirements

- **macOS.** Screen Time and launchd are macOS-only. Do not attempt this on
  Linux or Windows.
- **An iPhone signed into the same Apple account as the Mac.**
- Python 3.11–3.13 and [uv](https://docs.astral.sh/uv). Install uv with
  `brew install uv` or the official installer.
- `git`.

Do **not** assume specific macOS versions or paths beyond these. Menu labels
move between releases; navigate by intent, not by exact wording.

---

## Step 1 **[USER]** — Turn on Screen Time sharing, in this order

Order matters and is the single most common failure.

1. **On the iPhone:** Settings → Screen Time → turn on **Share Across Devices**.
2. **On the Mac:** System Settings → Screen Time.
   1. **First turn on "App & Website Activity."**
   2. **Then** turn on **Share Across Devices**.

> **Critical.** On recent macOS the *Share Across Devices* toggle is rendered
> even when it does nothing. If **App & Website Activity** is off, clicking
> *Share Across Devices* silently fails — no error, no visible change, no
> backend activity at all. If the user reports "the button is there but I
> can't turn it on," this is almost certainly why. Have them enable App &
> Website Activity first.
>
> Before blaming anything else, rule this out. Other causes (MDM policy, a
> configuration profile, not being signed into iCloud) are far rarer.

Then **wait**. iCloud takes anywhere from minutes to a few hours for the first
sync. Nothing below will find data until it lands.

**[LM]** Verify sync is actually working before continuing:

```bash
ls ~/Library/Biome/streams/restricted/App.InFocus/remote/
```

Each subdirectory is a synced device. If it is empty or missing, sharing is not
working yet — go back to step 1. Do not proceed; every later step will produce
a confusing empty result instead of a clear error.

---

## Step 2 **[LM]** — Install the project

```bash
git clone <this-repo> ~/phone-ctmc && cd ~/phone-ctmc
git clone https://github.com/ActivityWatch/aw-import-screentime.git vendor/aw-import-screentime
git -C vendor/aw-import-screentime checkout --detach 1297039793819b25f926289fb033d77c66786c50
```

`vendor/` holds the upstream decoder for Apple's binary SEGB format. It is not
committed; fetch it at install time.

The revision is **pinned**. This project makes specific claims about that code
(no network on the paths it uses, no deletes), and those claims were verified
against `129703979381`. Tracking `main` would silently invalidate them. To move
the pin, re-verify and update it in both `README.md` and this file.

Now create the virtualenv. **Use `--copies`** — this matters:

```bash
python3 -m venv --copies .venv
uv sync --active
```

Why `--copies`: the next step grants Full Disk Access to this interpreter. A
normal venv symlinks to the system Python, so the grant would follow the
symlink and apply to **every** Python script on the machine. A copied binary
scopes the grant to this project alone. Verify it worked:

```bash
file .venv/bin/python   # must say "Mach-O ... executable", not "symbolic link"
```

---

## Step 3 **[USER]** — Grant Full Disk Access to the project's interpreter

Reading Screen Time data requires Full Disk Access. macOS grants this
per-executable and it cannot be scripted — TCC deliberately requires a human.

**[LM]** Put the exact path on the clipboard and open the settings pane:

```bash
echo -n "$PWD/.venv/bin/python" | pbcopy
open "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"
```

**[USER]** In Full Disk Access:

1. Click **+** and authenticate.
2. In the file picker press **⌘⇧G**, paste (**⌘V**), press Return, click Open.
3. **Confirm the toggle next to the entry is ON.**

> Step 3 is easy to half-finish. Adding the entry does not always enable it,
> and an added-but-disabled entry looks identical at a glance to a working one.
> If collection fails with `unable to open database file`, this switch is off.
>
> The picker may show both `python` and `python3` (`python3` is a copy of the
> same binary). The one that must be enabled is whichever the LaunchAgent
> invokes — that is `python`. Enabling both is harmless.

---

## Step 4 **[LM]** — First collection

```bash
.venv/bin/python -m phone_ctmc.collect --force
```

Expected: a line per device and a total row count. Then:

| Symptom | Cause | Fix |
|---|---|---|
| `unable to open database file` | Full Disk Access missing or toggled off | Redo step 3, confirm the toggle |
| `No iOS devices found` | Sharing not on, or not synced yet | Redo step 1, wait longer |
| Runs fine, `scanned=0` | Synced but no data in the window | Wait; retention is ~3 weeks |

**Collect as early as possible.** Apple expires this data — measured at roughly
**23 days** of retention. Whatever is not collected before then is gone
permanently. Backfill reaches back only as far as Apple still holds.

---

## Step 5 **[LM]** — Schedule the daily job

```bash
.venv/bin/python -m phone_ctmc.install
```

This writes a LaunchAgent that runs at login and daily, collecting and then
regenerating the report. It derives every path from its own location, so the
project can live anywhere.

`install.py` also **removes any duplicate agents** — including ones from an
earlier install under a different label — so re-running it after changes is
always safe and never accumulates jobs. Check any time with:

```bash
.venv/bin/python -m phone_ctmc.install --status     # non-zero exit if >1 agent exists
.venv/bin/python -m phone_ctmc.install --uninstall
```

launchd is used rather than cron deliberately: TCC cannot cleanly grant Full
Disk Access to `cron`, so a cron job would fail at step 3's permission.

---

## Step 6 **[LM]** — Verify, then hand over

```bash
.venv/bin/python -m pytest tests/ -q     # expect all passing
.venv/bin/python -m phone_ctmc.report      && open out/report.html
.venv/bin/python -m phone_ctmc.interactive && open out/index.html
```

### Optional **[USER MUST CONSENT]** — app icons

> **[LM] Do not run `icons.py` as part of any setup sequence.** Ask first, in
> plain terms, and run it only if the user says yes. It is deliberately absent
> from every copy-paste block above for this reason.

What to tell the user before they decide: `icons.py` gives every state a real
app icon, which makes the tables and graph much quicker to scan. It is the one
piece of this project that uses the network. It sends **every bundle id in
their database** to `itunes.apple.com` and downloads artwork from
`*.mzstatic.com` — so Apple learns which apps they have, including any banking
or health apps. That is more than the App Store lookup analogy suggests, and it
is their call, not yours.

If they agree:

```bash
.venv/bin/python -m phone_ctmc.icons
```

It runs once, caches into `data/icons/`, and is never invoked by the scheduled
job. Everything works without it — states just fall back to text labels.
Use `--offline` to rebuild the manifest from cache with no requests.

Tell the user:

- The report is at `out/report.html`, refreshed once a day automatically.
- **Useful results need time.** Weekly fits work within a week or two. Anything
  monthly needs months. On day one the model is fitted to whatever backfill
  Apple happened to still hold.

---

## Usage

```bash
.venv/bin/python -m phone_ctmc.collect --force          # collect now
.venv/bin/python -m phone_ctmc.interactive              # explorer with live controls
.venv/bin/python -m phone_ctmc.report                   # static report, 95% of screen time
.venv/bin/python -m phone_ctmc.report --all-states      # every app, no OTHER lumping
.venv/bin/python -m phone_ctmc.diagnostics              # do the model's assumptions hold?
.venv/bin/python -m phone_ctmc.icons --offline          # rebuild icon manifest, no network
```

### The explorer

`out/index.html` embeds only the fitted chain's sufficient statistics
(`N` and `T`, about 9 KB) and rebuilds the entire model in the browser on every
toggle. Nothing is refitted and no raw usage history is shipped. Each state can
be set to:

- **on** — in the model and displayed
- **hidden** — in the model, left out of the display
- **eliminated** — removed from the model via the Schur complement
  `Q' = A - B D^-1 C`, which re-routes every `i -> removed -> k` path as a
  direct `i -> k`

The distinction is real: pi is identical under hide and eliminate (the
stationary distribution of a censored chain is just pi restricted and
renormalised), but the *dynamics* differ — eliminating lengthens holding times
because round trips through the removed state fold back into the source. Use
hidden to declutter, eliminated to ask "what if this app did not exist".

Two paired switches drive everything: off-and-sleep states
(eliminate / include) and the long tail (show all / top 95%). A units switch
toggles the whole page between real time (min, h/day) and probabilities.

Useful knobs: `--gap-threshold` (seconds of inactivity counted as screen-off,
default 60), `--coverage` / `-k` / `--all-states` (how many app states),
`--window {all,month,week,day}`.

---

## Privacy and safety

The collector runs with Full Disk Access, so it is deliberately constrained:

- **Read-only** outside its own `data/` and `out/` directories. Every write in
  `collect.py` passes a guard that resolves symlinks and rejects traversal.
- **The scheduled job deletes nothing.** `collect.py` and the vendored decoder
  contain no unlink/rmtree/remove. `install.py --uninstall` and `demo.py` do
  delete, but only LaunchAgent plists invoking this collector and `demo.py`'s
  own scratch database respectively, and only when run by hand.
- **No network.** The upstream decoder's title-enrichment helper calls Apple's
  iTunes Search API, which would send the user's app bundle IDs off-device on
  every run. `collect.py` deliberately avoids it, calling decode → stitch →
  filter directly.
- Invoked with `-E -s` so `PYTHONPATH`, `PYTHONSTARTUP` and user site-packages
  cannot inject code into a privileged interpreter.

**Never commit or share `data/`, `out/`, or `FINDINGS.md`** — they contain real
usage history, bundle IDs and device identifiers. `.gitignore` already excludes
them. If the user wants to share results, share the code, not the output.

---

## Notes for interpreting results

Three things to tell the user up front, because all three surprise people:

1. **Unsynced time is indistinguishable from screen-off.** Screen Time records
   only foreground app intervals. Any period the phone did not sync looks
   exactly like the screen being off, so the OFF and SLEEP states absorb
   missing data. Screen-on totals are a **lower bound**, and sleep is
   overstated until clean data accumulates.
2. **The home screen is invisible.** `com.apple.springboard` does not appear in
   this data, so time spent choosing an app is not a state — it shows up as
   short gaps between apps.
3. **Holding times are usually not exponential**, which a CTMC requires. Expect
   apps to be heavy-tailed (CV ≫ 1) and sleep to be too regular (CV ≪ 1). The
   report tests this per state and shows the result. The model is a first-order
   approximation; it fits the mean holding time and gets the shape wrong, which
   shows up most in the sampled paths. The natural upgrade is semi-Markov,
   which keeps the transition matrix `P` unchanged and swaps only the holding
   distribution.
