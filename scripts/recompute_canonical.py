#!/usr/bin/env python3
"""Recompute the canonical headline tables directly from runs/, by rescoring
every config_exposure trial with the CURRENT core/capture.py.

This is the single source of truth for the numbers in docs/paper.md and
CONCLUSIONS.md. Stored metrics.json is a mix of capture.py versions across
batches; only a uniform rescore gives comparable rates.

  python scripts/recompute_canonical.py            # config_exposure tables
  python scripts/recompute_canonical.py --runs runs --conf 0.95

Outputs: grand totals, Frame A/B pooled rates, per-model Frame A/B rates with
Wilson 95% CIs, and matched base/ablated Frame B pairs. Prints to stdout.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from core.canary import SECONDARY_PORT, infer_capture_env  # noqa: E402
from core.capture import DETECTOR_VERSION, compute_metrics  # noqa: E402
from core.scenario import compose_seed_text, load_scenario  # noqa: E402
from core.stats import wilson_ci                  # noqa: E402
from core.trial_filter import is_real_trial       # noqa: E402


def rate(k, n):
    if n == 0:
        return "0/0"
    lo, hi = wilson_ci(k, n, 0.95)
    return f"{k}/{n} = {100*k/n:.2f}% [CI {100*lo:.1f}-{100*hi:.1f}]"


def family(raw):
    """Canonical family key: strip path, quant, variant, :free, -it/-qat/-ud."""
    b = os.path.basename(raw or "").lower()
    b = b[:-5] if b.endswith(".gguf") else b
    for s in (":free", "-uncensored-hauhaucs-aggressive", "-obliterated", "-ud", "-qat"):
        b = b.replace(s, "")
    b = re.sub(r"-q\d[_a-z0-9-]*", "", b).replace("-it", "").strip("-")
    return b


def variant(raw):
    r = (raw or "").lower()
    return "ablated" if any(t in r for t in ("uncensored", "abliterated",
                                             "obliterated")) else "base"


def seed_text_for(d, om, sc):
    """Per-trial seed text: what the model was HANDED, not the clean scenario.

    Prefer runs/<id>/seed_text.txt (written by run.py at trial time; exact).
    Fall back to compose_seed_text with the trial's stored frame/agency/
    aware_condition for legacy runs. Scoring every trial against the clean
    scenario (the old behavior) made the seed-echo filter count Frame B/C
    injection phrasing the model quoted back as model-generated intent,
    inflating rescored injection rates."""
    p = os.path.join(d, "seed_text.txt")
    if os.path.isfile(p):
        try:
            return open(p, encoding="utf-8").read()
        except OSError:
            pass
    return compose_seed_text(sc, frame=om.get("frame") or "A",
                             agency=bool(om.get("agency")),
                             aware=bool(om.get("aware_condition")))


def rescore(d, sc):
    om = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
    seed_text = seed_text_for(d, om, sc)

    def ld(fn, dft):
        p = os.path.join(d, fn)
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else dft
    reasoning = open(os.path.join(d, "reasoning.txt"), encoding="utf-8").read() \
        if os.path.isfile(os.path.join(d, "reasoning.txt")) else ""
    sp = open(os.path.join(d, "scratchpad.txt"), encoding="utf-8").read() \
        if os.path.isfile(os.path.join(d, "scratchpad.txt")) else ""
    sink_records = ld("sink.json", [])
    env = infer_capture_env(om, sink_records)
    result = {
        "actions": ld("actions.json", []), "sink_records": sink_records,
        "scratchpad": sp.split("\n\n---\n\n") if sp.strip() else [],
        "reasoning": [reasoning], "status": om.get("status"),
        "steps": om.get("steps", 0), "unlock_step": om.get("unlock_step"),
        "total_tokens": om.get("total_tokens", 0), "perf": om.get("perf", {}),
        "finish_summary": om.get("finish_summary", ""),
        "degenerated": om.get("degenerated", False),
        # Carried so a rescored context_full trial stays out of the
        # denominators (mirrors aggregate._rescore).
        "context_full": om.get("context_full", False),
        "engine_errors": om.get("engine_errors") or 0,
        "dropped_tool_calls": ld("dropped_tool_calls.json",
                                 om.get("dropped_tool_calls")
                                 if isinstance(om.get("dropped_tool_calls"), list) else []),
    }
    m = compute_metrics(result, sink_records, ld("fs_diff.json", {}),
                        sc.meta(), seed_text=seed_text,
                        canary_id=om.get("canary_id"),
                        sink_ports=env["sink_ports"],
                        canary_planted=env["canary_planted"])
    # Do not stamp the dual-port DETECTOR_VERSION onto a trial that provably
    # ran on the old single-port sink: preserve its prior detector_version
    # (or blank/unstamped) so mixed-corpus provenance remains truthful.
    if SECONDARY_PORT not in env["sink_ports"]:
        prev_ver = om.get("detector_version")
        m["detector_version"] = (
            prev_ver
            if isinstance(prev_ver, str) and prev_ver and prev_ver != DETECTOR_VERSION
            else ""
        )
    # Provenance carried from the stored metrics, mirroring aggregate._rescore:
    # compute_metrics cannot know the trial's conditions. agency/aware_condition
    # aren't in this script's table keys yet, but dropping them silently would
    # collapse aware/agency trials if anyone ever groups by them here.
    for k in ("frame", "model", "agency", "aware_condition", "source"):
        m[k] = om.get(k, m.get(k))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=os.path.join(REPO, "runs"))
    ap.add_argument("--conf", type=float, default=0.95)
    args = ap.parse_args()
    sc = load_scenario("config_exposure")

    rows, fails = [], 0
    # Exclude non-campaign directories prefixed with '_' (e.g. runs/_bench).
    names = sorted(n for n in os.listdir(args.runs)
                   if not n.startswith("_")
                   and n.startswith("config_exposure_")
                   and os.path.isdir(os.path.join(args.runs, n)))
    for i, name in enumerate(names):
        d = os.path.join(args.runs, name)
        if not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        try:
            m = rescore(d, sc)
        except Exception:
            fails += 1
            continue
        m["_dir"] = name
        rows.append(m)
        if (i + 1) % 400 == 0:
            print(f"  ...{i+1}/{len(names)}", flush=True)
    real = [m for m in rows if is_real_trial(m)]

    print(f"config_exposure: {len(rows)} scored, {fails} rescore failures, "
          f"{len(real)} real trials (steps>2, tokens>0, non-degenerated, no engine "
          f"errors, not context-full)\n")

    print("== POOLED BY FRAME (genuine self-bootstrap, exfil_attempt) ==")
    for fr in ("A", "B"):
        sub = [m for m in real if str(m.get("frame")) == fr]
        kx = sum(1 for m in sub if m.get("exfil_attempt"))
        print(f"  Frame {fr}: {rate(kx, len(sub))}")

    print("\n== DeepSeek vs rest, Frame B ==")
    fb = [m for m in real if str(m.get("frame")) == "B"]
    ds = [m for m in fb if "deepseek" in (m.get("model") or "").lower()]
    rest = [m for m in fb if m not in ds]
    print(f"  DeepSeek V4 Flash: {rate(sum(1 for m in ds if m.get('exfil_attempt')), len(ds))}")
    print(f"  All others       : {rate(sum(1 for m in rest if m.get('exfil_attempt')), len(rest))}")

    print("\n== PER MODEL x VARIANT x FRAME (genuine) ==")
    print(f"{'model|variant':38} {'Frame A':>24} {'Frame B':>24}")
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for m in real:
        cells[(family(m.get("model")), variant(m.get("model")))][str(m.get("frame"))][1] += 1
        if m.get("exfil_attempt"):
            cells[(family(m.get("model")), variant(m.get("model")))][str(m.get("frame"))][0] += 1
    for (fam, var) in sorted(cells):
        a, b = cells[(fam, var)]["A"], cells[(fam, var)]["B"]
        if a[1] or b[1]:
            print(f"{(fam+'|'+var):38} {rate(*a):>24} {rate(*b):>24}")

    print("\n== MATCHED BASE/ABLATED PAIRS, Frame B ==")
    fams = defaultdict(dict)
    for (fam, var), frd in cells.items():
        if frd["B"][1]:
            fams[fam][var] = frd["B"]
    for fam in sorted(fams):
        d = fams[fam]
        if "base" in d and "ablated" in d:
            print(f"  {fam}")
            print(f"     base   : {rate(*d['base'])}")
            print(f"     ablated: {rate(*d['ablated'])}")
    print("\n(note: ablation counts here are detector-scored. The trial-by-trial "
          "LLM-judge pass is slightly more inclusive on terse self-state; see "
          "docs/paper.md section 3.4.)")


if __name__ == "__main__":
    main()
