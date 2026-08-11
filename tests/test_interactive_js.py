"""
Cross-validate the explorer's JavaScript against the Python reference.

The interactive page reimplements the generator, the Schur complement and the
stationary solve in JS so it can respond without refitting. That is a second
implementation of the load-bearing maths, so it has to be checked against the
first one rather than trusted. These tests run the real JS under node against
the real payload and compare numbers.

Skipped automatically when node is unavailable.
"""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from phone_ctmc import interactive
from phone_ctmc.ctmc import CTMC

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

HARNESS = """
global.document = {addEventListener(){}, querySelectorAll(){return []},
                   getElementById(){return {innerHTML:'',textContent:''}}};
global.console = {warn(){}, log: console.log};
"""


def run_js(payload: dict, modes: list[str]) -> dict:
    """Run the page's JS with an explicit mode vector; return compute()'s output."""
    src = "\n".join([
        HARNESS,
        f"const DATA_JSON = {json.dumps(payload)};",
        interactive.JS.replace(
            "document.addEventListener('DOMContentLoaded'", "void ((()=>{})"
        ),
        f"mode = {{}}; {json.dumps(modes)}.forEach((m,i)=>mode[i]=m);",
        "const M = compute();",
        "if (!M) { console.log(JSON.stringify({ok:false})); }",
        "else { console.log(JSON.stringify({ok:true,"
        " keep:M.keep, pi:Array.from(M.pi), q:Array.from(M.q),"
        " Q:M.Q.map(r=>Array.from(r)), secPerDay:M.secPerDay})); }",
    ])
    r = subprocess.run([NODE, "-e", src], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"node failed:\n{r.stderr[:3000]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def payload():
    """A small synthetic payload -- no real usage data in tests."""
    rng = np.random.default_rng(0)
    K = 7
    N = rng.integers(0, 40, size=(K, K))
    np.fill_diagonal(N, 0)
    T = rng.uniform(500, 40000, size=K)
    window = {
        "label": "All time",
        "T": [round(float(x), 2) for x in T],
        "visits": [int(x) for x in N.sum(axis=1)],
        "N": [[i, j, int(N[i, j])] for i in range(K) for j in range(K) if N[i, j]],
        "nTrans": int(N.sum()), "days": 20.0,
        "start": "01 Jan 2026", "end": "21 Jan 2026",
        "session": {"exit": [], "unlock": {}, "chi2": None},
    }
    return {
        "states": [f"app{i}" for i in range(K)],
        "labels": [f"app{i}" for i in range(K)],
        "icons": ["" for _ in range(K)],
        "isOff": [i >= K - 2 for i in range(K)],
        "windows": {"all": window},
        "order": ["all"],
        "priorA": 1 / (K - 1), "priorB": 5.0,
        "device": "TEST", "gapThreshold": 60.0,
    }


def python_model(payload) -> CTMC:
    """The same generator the JS builds, computed with numpy."""
    K = len(payload["states"])
    w = payload["windows"]["all"]
    N = np.zeros((K, K))
    for i, j, v in w["N"]:
        N[i, j] = v
    T = np.array(w["T"])
    Q = (N + payload["priorA"]) / (T + payload["priorB"])[:, None]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return CTMC(states=list(payload["states"]), Q=Q)


def test_js_builds_the_same_generator(payload):
    out = run_js(payload, ["on"] * len(payload["states"]))
    assert out["ok"]
    assert np.allclose(np.array(out["Q"]), python_model(payload).Q, atol=1e-12)


def test_js_stationary_matches_python(payload):
    out = run_js(payload, ["on"] * len(payload["states"]))
    assert np.allclose(out["pi"], python_model(payload).stationary(), atol=1e-9)


def test_js_schur_complement_matches_python(payload):
    """The central claim of the explorer: elimination is exact."""
    modes = ["on"] * len(payload["states"])
    modes[2] = modes[5] = "elim"
    out = run_js(payload, modes)
    assert out["ok"]

    ref = python_model(payload).eliminate([2, 5])
    assert out["keep"] == [0, 1, 3, 4, 6]
    assert np.allclose(np.array(out["Q"]), ref.Q, atol=1e-10)
    assert np.allclose(out["pi"], ref.stationary(), atol=1e-9)


def test_js_eliminated_rows_still_sum_to_zero(payload):
    modes = ["on"] * len(payload["states"])
    modes[1] = modes[4] = "elim"
    out = run_js(payload, modes)
    assert np.allclose(np.array(out["Q"]).sum(axis=1), 0, atol=1e-9)


def test_js_hidden_states_do_not_change_the_model(payload):
    """Hiding is display-only: the generator must be untouched."""
    n = len(payload["states"])
    a = run_js(payload, ["on"] * n)
    modes = ["on"] * n
    modes[3] = "hidden"
    b = run_js(payload, modes)
    assert np.allclose(np.array(a["Q"]), np.array(b["Q"]), atol=1e-12)
    assert np.allclose(a["pi"], b["pi"], atol=1e-12)


def test_js_hide_and_eliminate_agree_on_pi(payload):
    """
    pi is identical under hide and eliminate, up to renormalising over the
    kept set. This is the claim the UI makes to the user, so it is tested.
    """
    n = len(payload["states"])
    hidden = ["on"] * n
    hidden[2] = "hidden"
    elim = ["on"] * n
    elim[2] = "elim"

    h, e = run_js(payload, hidden), run_js(payload, elim)
    keep = [i for i in range(n) if i != 2]
    pi_h = np.array(h["pi"])[keep]
    pi_h = pi_h / pi_h.sum()
    assert np.allclose(pi_h, e["pi"], atol=1e-9)


def test_js_eliminate_lengthens_holding_times(payload):
    n = len(payload["states"])
    a = run_js(payload, ["on"] * n)
    modes = ["on"] * n
    modes[0] = "elim"
    b = run_js(payload, modes)
    keep = list(range(1, n))
    assert np.all(np.array(b["q"]) <= np.array(a["q"])[keep] + 1e-12)


def test_js_handles_everything_eliminated(payload):
    out = run_js(payload, ["elim"] * len(payload["states"]))
    assert out["ok"] is False, "must fail cleanly, not emit NaN"


def test_js_survives_a_single_remaining_state(payload):
    n = len(payload["states"])
    modes = ["elim"] * n
    modes[0] = "on"
    out = run_js(payload, modes)
    assert out["ok"] and out["pi"] == [1]


# --------------------------------------------------------------------------
# multiple timeframes
# --------------------------------------------------------------------------

def run_js_window(payload, modes, window):
    src = "\n".join([
        HARNESS,
        f"const DATA_JSON = {json.dumps(payload)};",
        interactive.JS.replace(
            "document.addEventListener('DOMContentLoaded'", "void ((()=>{})"
        ),
        f"win = {json.dumps(window)}; Q0 = fullQ(W());",
        f"mode = {{}}; {json.dumps(modes)}.forEach((m,i)=>mode[i]=m);",
        "const M = compute();",
        "console.log(JSON.stringify(M ? {ok:true, keep:M.keep, absent:M.absent,"
        " pi:Array.from(M.pi), secPerDay:M.secPerDay} : {ok:false}));",
    ])
    r = subprocess.run([NODE, "-e", src], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"node failed:\n{r.stderr[:3000]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.fixture()
def two_windows(payload):
    """A second window in which two states were never visited."""
    import copy

    p = copy.deepcopy(payload)
    K = len(p["states"])
    w = copy.deepcopy(p["windows"]["all"])
    w["label"] = "Last 7 days"
    w["days"] = 7.0
    w["T"] = [0.0 if i in (2, 5) else t / 3 for i, t in enumerate(w["T"])]
    w["N"] = [[i, j, v] for i, j, v in w["N"] if i not in (2, 5) and j not in (2, 5)]
    p["windows"]["week"] = w
    p["order"] = ["all", "week"]
    return p


def test_states_absent_from_a_window_are_excluded(two_windows):
    out = run_js_window(two_windows, ["on"] * 7, "week")
    assert out["ok"]
    assert sorted(out["absent"]) == [2, 5]
    assert 2 not in out["keep"] and 5 not in out["keep"]
    assert abs(sum(out["pi"]) - 1) < 1e-9


def test_absent_states_do_not_appear_in_the_full_window(two_windows):
    out = run_js_window(two_windows, ["on"] * 7, "all")
    assert out["absent"] == [] and len(out["keep"]) == 7


def test_switching_window_changes_the_fit(two_windows):
    a = run_js_window(two_windows, ["on"] * 7, "all")
    b = run_js_window(two_windows, ["on"] * 7, "week")
    assert a["pi"] != b["pi"]
    assert b["secPerDay"] != a["secPerDay"]


def test_per_day_figures_use_the_window_length(two_windows):
    """secPerDay must divide by that window's days, not the whole span."""
    out = run_js_window(two_windows, ["on"] * 7, "week")
    w = two_windows["windows"]["week"]
    expected = sum(w["T"]) / w["days"]
    assert out["secPerDay"] == pytest.approx(expected, rel=1e-9)


# --------------------------------------------------------------------------
# full render pass
# --------------------------------------------------------------------------
# The tests above only exercised compute(). A stale `D.days` reference in
# renderPi's time branch therefore went unnoticed: it threw on load, aborting
# render() before the matrix, graph and session sections were ever drawn, while
# the probability branch kept working. These tests run the whole render path.

DOM_STUB = """
const els = {};
function el(id){
  return els[id] || (els[id] = {id, innerHTML:'', textContent:'', value:'5',
    onclick:null, oninput:null, dataset:{}, setAttribute(){},
    querySelectorAll(){ return []; }, appendChild(){}, });
}
const fired = [];
global.document = {
  addEventListener(ev, fn){ if (ev === 'DOMContentLoaded') fired.push(fn); },
  getElementById: el,
  querySelectorAll(){ return []; },
};
global.window = {print(){}};
global.console = {warn(){}, log: console.log, error: console.error};
"""


def run_render(payload, *, window=None, units="time", off="elim", tail="all"):
    """Boot the page exactly as a browser would, then report what was drawn."""
    setup = [f"win = {json.dumps(window)}; Q0 = fullQ(W());"] if window else []
    src = "\n".join([
        DOM_STUB,
        f"const DATA_JSON = {json.dumps(payload)};",
        interactive.JS,
        "fired.forEach(f=>f());",                    # DOMContentLoaded
        *setup,
        f"units = {json.dumps(units)}; offMode = {json.dumps(off)};",
        f"tailMode = {json.dumps(tail)}; applyPresets(); render();",
        "const sizes = {};",
        "for (const [k,v] of Object.entries(els))"
        "  sizes[k] = String(v.innerHTML || v.textContent || '').length;",
        "console.log(JSON.stringify(sizes));",
    ])
    # Written to a file rather than passed via `node -e`: the page's JS is full
    # of template literals, and argv quoting mangles them.
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(src)
        tmp = fh.name
    try:
        r = subprocess.run([NODE, tmp], capture_output=True, text=True, timeout=120)
    finally:
        os.unlink(tmp)
    assert r.returncode == 0, f"render threw:\n{r.stderr[:3000]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("units", ["time", "prob"])
def test_render_fills_every_section_in_both_unit_modes(payload, units):
    """The default is units='time', so a bug there breaks the page on load."""
    out = run_render(payload, units=units)
    for section in ("pi", "piNote", "mat", "matNote", "graph", "kv", "range"):
        assert out.get(section, 0) > 0, f"{section} was never drawn ({units})"


def test_render_draws_the_graph_svg(payload):
    assert run_render(payload)["graph"] > 200, "graph should contain real SVG"


@pytest.mark.parametrize("off", ["elim", "on"])
@pytest.mark.parametrize("tail", ["all", "top95"])
def test_render_survives_every_switch_combination(payload, off, tail):
    out = run_render(payload, off=off, tail=tail)
    assert out.get("pi", 0) > 0 and out.get("graph", 0) > 0


def test_render_works_in_every_window(two_windows):
    for w in two_windows["order"]:
        out = run_render(two_windows, window=w)
        assert out.get("pi", 0) > 0, f"window {w} drew nothing"
        assert out.get("range", 0) > 0


def test_render_reports_absent_states_in_a_short_window(two_windows):
    assert run_render(two_windows, window="week")["absent"] > 0


# --------------------------------------------------------------------------
# the JS preset must agree with the Python selector
# --------------------------------------------------------------------------
# They implement the same concept twice. The JS accumulated before testing, so
# it hid the app that CROSSES 95% while Python keeps it -- and with a single
# dominant app it hid every app and blanked the view. This shipped in the
# published demo page.

def run_js_preset(payload, tail="top95"):
    src = "\n".join([
        DOM_STUB,
        f"const DATA_JSON = {json.dumps(payload)};",
        interactive.JS,
        "fired.forEach(f=>f());",
        f"tailMode = {json.dumps(tail)}; offMode = 'on'; applyPresets();",
        "const shown = [];",
        "for (let i=0;i<K;i++) if (mode[i] === 'on') shown.push(D.states[i]);",
        "console.log(JSON.stringify(shown));",
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(src)
        tmp = fh.name
    try:
        r = subprocess.run([NODE, tmp], capture_output=True, text=True, timeout=120)
    finally:
        os.unlink(tmp)
    assert r.returncode == 0, r.stderr[:2000]
    return set(json.loads(r.stdout.strip().splitlines()[-1]))


def _payload_with_times(times):
    K = len(times)
    return {
        "states": [f"app{i}" for i in range(K)],
        "labels": [f"app{i}" for i in range(K)],
        "icons": ["" for _ in range(K)],
        "isOff": [False] * K,
        "windows": {"all": {
            "label": "All time", "T": [float(t) for t in times],
            "N": [[0, 1, 5], [1, 0, 5]], "nTrans": 10, "days": 10.0,
            "start": "a", "end": "b",
            "session": {"exit": [], "unlock": {}, "chi2": None},
        }},
        "order": ["all"], "priorA": 1 / max(1, K - 1), "priorB": 5.0,
        "device": "TEST", "gapThreshold": 60.0,
    }


@pytest.mark.parametrize("times", [
    [80, 15, 5],            # one crosses at the second app
    [96, 4],                # one dominant app: JS used to hide everything
    [50, 30, 15, 4, 1],
    [25, 25, 25, 25],
])
def test_js_top95_matches_python_apps_covering(times):
    from phone_ctmc.normalize import Span, apps_covering

    payload = _payload_with_times(times)
    js_shown = run_js_preset(payload)

    t = 0.0
    spans = []
    for name, dur in zip(payload["states"], times):
        spans.append(Span(name, t, t + dur))
        t += dur
    py_shown = set(apps_covering(spans, 0.95))

    assert js_shown == py_shown, (
        f"JS shows {sorted(js_shown)}, Python keeps {sorted(py_shown)}"
    )


def test_top95_never_hides_every_app(two_windows):
    assert run_js_preset(_payload_with_times([96, 4])), "view would be blank"
