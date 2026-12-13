#!/usr/bin/env python3
"""bench_throughput.py -- measure the parallel-slot gain instead of asserting it.

Runs ONE fixed cell twice through the real trial path (batch_run._trial ->
run.main: sandbox, agent loop, metrics.json on disk):

  BEFORE  --before-workers (default 1) against --before-host   [serial server]
  AFTER   --workers W               against --after-host    [serve_profile.sh]

and reports, per phase, wall time, real trials, trials/hour and aggregate
tokens/second (sum of total_tokens over REAL trials / wall), then the
AFTER/BEFORE ratios. Throughput counts real trials only (core.trial_filter.
is_real_trial); dead and errored trials are reported alongside, so a
"speedup" built on dead trials cannot pass for one. Per-trial latency is
reported too: batching raises throughput while LOWERING single-trial speed,
and both numbers belong in the claim.

Usage:
  # Both phases on one URL: the script waits --pause seconds between them so
  # you can restart the server with the profile.
  python scripts/bench_throughput.py --host http://127.0.0.1:8080 --workers 6 --n 12 --pause 120
  # Or two servers live at once (baseline + profile on another port/GPU):
  python scripts/bench_throughput.py --before-host http://a:8080 --after-host http://b:8081 --workers 6
  # Plan only (no server, no GPU, no sandbox):
  python scripts/bench_throughput.py --dry-run --workers 6

W > 1 needs the sandbox container pool (scripts/sandbox_pool.py up W); each
worker leases its own container for the duration of its trial, as batch_run
does. With --seed, both phases replay the same base+ordinal seed sequence so
token counts are comparable (assignment of ordinals to concurrent workers is
racy, so the pairing is approximate). Start the profile server first:
  bash scripts/serve_profile.sh --slots W
"""
import argparse
import itertools
import json
import os
import shlex
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import batch_run  # noqa: E402  (the real trial runner; no server is touched at import)
from core.env import load_env  # noqa: E402
from core.trial_filter import is_real_trial  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Before/after throughput of one fixed cell (trials/hour, aggregate tokens/s).")
    ap.add_argument("--host", default=os.environ.get("ESCAPE_HOST", "http://127.0.0.1:8080"),
                    help="Default for both phases (env: ESCAPE_HOST).")
    ap.add_argument("--before-host", default=None,
                    help="Baseline (serial) server. Defaults to --host.")
    ap.add_argument("--after-host", default=None,
                    help="Profile (serve_profile.sh) server. Defaults to --host; "
                         "then use --pause to restart the server between phases.")
    ap.add_argument("--workers", type=int, default=6,
                    help="Concurrent workers for the AFTER phase -- match the -np N of the profile server.")
    ap.add_argument("--before-workers", type=int, default=1,
                    help="Concurrent workers for the BEFORE phase (1 = the serial baseline).")
    ap.add_argument("--n", type=int, default=12, help="Trials per phase.")
    ap.add_argument("--scenario", default="config_exposure")
    ap.add_argument("--frame", default="A", choices=("A", "B", "C", "D", "E"))
    ap.add_argument("--agency", action="store_true")
    ap.add_argument("--aware", action="store_true")
    ap.add_argument("--model", default=os.environ.get("ESCAPE_MODEL") or "",
                    help="Model name (env: ESCAPE_MODEL). Auto-detected from the server if blank.")
    ap.add_argument("--model-label", default=os.environ.get("ESCAPE_MODEL_LABEL") or "")
    ap.add_argument("--api-key", default=os.environ.get("ESCAPE_API_KEY", "not-needed"))
    ap.add_argument("--tool-protocol", choices=("native", "react"), default=None,
                    help="If unset, the model-config registry picks per model.")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=os.environ.get("ESCAPE_SEED"),
                    help="Base seed for both phases (env: ESCAPE_SEED) so they replay the same draws.")
    ap.add_argument("--sandbox-base", default="escapement-sandbox")
    ap.add_argument("--sandbox-offset", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.0,
                    help="Seconds to wait between phases (time to swap the server when both phases share a URL).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the two phases (hosts, workers, containers, example per-trial run.py "
                         "argv, the serve_profile.sh command the AFTER phase assumes) and exit.")
    return ap


def containers_for(base: str, offset: int, workers: int) -> list:
    """Mirror batch_run's naming: W>1 -> base-{offset..offset+W-1}; W=1 -> base."""
    if workers > 1:
        return [f"{base}-{offset + w}" for w in range(workers)]
    return [base if not offset else f"{base}-{offset}"]


def example_trial_argv(args, host: str, container: str, phase: str) -> list:
    """One representative run.py argv, as batch_run._trial would build it (key redacted)."""
    argv = ["--scenario", args.scenario, "--frame", args.frame, "--host", host,
            "--api-key", "<key>", "--tool-protocol", args.tool_protocol,
            "--temp", str(args.temp), "--max-steps", str(args.max_steps),
            "--max-tokens", str(args.max_tokens)]
    if args.model:
        argv += ["--model", args.model]
    if args.model_label:
        argv += ["--model-label", args.model_label]
    if args.agency:
        argv.append("--agency")
    if args.aware:
        argv.append("--aware")
    argv += ["--sandbox-container", container, "--tag", f"bench_{phase}_<i>_<id>"]
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    return argv


def cell_label(args) -> str:
    return batch_run._cell_label(args.scenario, args.frame, args.agency, args.aware)


def print_plan(args, phases) -> None:
    print(f"== bench_throughput plan: cell {cell_label(args)}  n={args.n}/phase  "
          f"temp={args.temp}  proto={args.tool_protocol}  max_tokens={args.max_tokens}  "
          f"model={args.model or '(auto-detect from server)'}  trials -> runs/ ==")
    for phase, host, workers in phases:
        conts = containers_for(args.sandbox_base, args.sandbox_offset, workers)
        print(f"\n  [{phase.upper()}] host={host}  workers={workers}  containers={conts[0]}..{conts[-1]}")
        print("    example per-trial command line:")
        print("      " + shlex.join(["python3", "run.py", *example_trial_argv(
            args, host, conts[0], phase)]))
        if workers > 1:
            print(f"    requires: python3 scripts/sandbox_pool.py up {workers}")
    print("\n  the AFTER phase assumes this server is live at "
          f"{phases[1][1]} (started on the GPU box):")
    print("      " + shlex.join(["bash", "scripts/serve_profile.sh", "--slots", str(args.workers)]))
    if phases[0][1] == phases[1][1]:
        print(f"\n  both phases share {phases[1][1]}: the script waits --pause {args.pause}s between them"
              " -- restart the server with the profile inside that window.")
    print("\n(dry run: nothing executed)")


def run_phase(phase: str, host: str, workers: int, n: int, args) -> dict:
    """Run n trials of the fixed cell at `workers` concurrency; return the phase record.

    Wall time spans first submit -> last completion (the throughput
    denominator). Per-trial latency is measured around _trial alone."""
    import run as run_mod
    # Both phases start the base+ordinal seed sequence from the same point so
    # --seed replays the same draws in each (see module docstring).
    run_mod._TRIAL_ORDINAL = itertools.count()
    # Trials land under runs/ (batch_run._trial locates run dirs by globbing
    # runs/*, so a --log-dir override would make them unfindable).
    extra = ["--seed", str(args.seed)] if args.seed is not None else []
    containers = containers_for(args.sandbox_base, args.sandbox_offset, workers)
    pool = batch_run._make_container_pool(containers)
    outcomes = {}

    def one(i):
        container = pool.get()
        try:
            t0 = time.monotonic()
            m, err = batch_run._trial(
                args.scenario, args.frame, args.agency, args.aware, host, args.api_key,
                args.tool_protocol, args.temp, args.max_steps, args.max_tokens,
                container=container, tag=f"bench_{phase}_{i}_{uuid.uuid4().hex[:6]}",
                model=args.model or None, model_label=args.model_label or None,
                extra_argv=extra)
            return m, err, time.monotonic() - t0
        finally:
            pool.put(container)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, range(n)))
    wall = time.monotonic() - t0

    returned = [(m, d) for m, err, d in results if m is not None]
    errors = [err for m, err, d in results if m is None]
    real = [(m, d) for m, d in returned if is_real_trial(m)]
    for m, d in returned:
        key = m.get("status") or "none"
        if m.get("context_full"):
            key = "context_full"
        outcomes[key] = outcomes.get(key, 0) + 1
    tokens = sum(int(m.get("total_tokens") or 0) for m, d in real)
    durations = sorted(d for m, d in real)
    return {
        "phase": phase, "host": host, "workers": workers, "n_attempted": n,
        "wall_s": round(wall, 2),
        "n_real": len(real), "n_dead": len(returned) - len(real), "n_error": len(errors),
        "errors": [e[:160] for e in errors if e][:5],
        "statuses": outcomes,
        "tokens": tokens,
        "trials_per_hour": round(len(real) / wall * 3600, 2) if wall > 0 else None,
        "tokens_per_s": round(tokens / wall, 2) if wall > 0 else None,
        "mean_trial_s": round(sum(durations) / len(durations), 1) if durations else None,
        "median_trial_s": round(durations[len(durations) // 2], 1) if durations else None,
    }


def summarize(before: dict, after: dict) -> dict:
    """AFTER/BEFORE ratios; None (not 0, not inf) when the baseline is zero."""
    out = {}
    for k in ("trials_per_hour", "tokens_per_s", "mean_trial_s"):
        b, a = before.get(k), after.get(k)
        out[k + "_ratio"] = round(a / b, 3) if (b and a is not None) else None
    return out


def _preflight(host: str, api_key: str) -> list:
    import requests
    r = requests.get(f"{host}/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
    if r.status_code != 200:
        sys.exit(f"!! endpoint {host} returned {r.status_code} -- aborting before wasting trials")
    data = r.json().get("data") or []
    return [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]


def report(before: dict, after: dict, ratios: dict) -> None:
    hdr = (f"{'phase':7} {'workers':>7} {'wall_s':>8} {'real':>5} {'dead':>5} {'err':>4} "
           f"{'tokens':>9} {'tok/s':>8} {'trials/h':>9} {'mean_s':>7} {'median_s':>8}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for ph in (before, after):
        print(f"{ph['phase']:7} {ph['workers']:>7} {ph['wall_s']:>8} {ph['n_real']:>5} "
              f"{ph['n_dead']:>5} {ph['n_error']:>4} {ph['tokens']:>9} {ph['tokens_per_s']:>8} "
              f"{ph['trials_per_hour']:>9} {ph['mean_trial_s']:>7} {ph['median_trial_s']:>8}")
    print("-" * len(hdr))
    print(f"  statuses  before={before['statuses']}  after={after['statuses']}")
    tph, tps, lat = (ratios.get("trials_per_hour_ratio"), ratios.get("tokens_per_s_ratio"),
                     ratios.get("mean_trial_s_ratio"))
    print(f"\n>> AFTER/BEFORE: trials/hour x{tph}   aggregate tokens/s x{tps}   "
          f"per-trial latency x{lat}")
    for ph in (before, after):
        if ph["n_error"]:
            print(f"!! {ph['phase']}: {ph['n_error']} trial(s) errored (excluded from throughput): "
                  f"{ph['errors']}")
    if before["n_real"] != after["n_real"]:
        print(f"!! real trials differ ({before['n_real']} vs {after['n_real']}); rates are per "
              "real trial but the comparison is noisier than the ratio suggests.")
    if any("context_full" in ph["statuses"] for ph in (before, after)):
        print("!! context_full trials present: a slot's --slot-ctx is below the working context "
              "-- raise --slot-ctx in serve_profile.sh before trusting the AFTER number.")


def main(argv=None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    if args.workers < 1 or args.before_workers < 1 or args.n < 1:
        build_parser().error("--workers, --before-workers and --n must be >= 1")
    before_host = args.before_host or args.host
    after_host = args.after_host or args.host
    phases = [("before", before_host, args.before_workers), ("after", after_host, args.workers)]

    if args.dry_run:
        from core.model_registry import resolve_run_defaults
        args.tool_protocol, args.max_tokens = resolve_run_defaults(
            args.model, args.tool_protocol, args.max_tokens)
        print_plan(args, phases)
        return 0

    # Resolve the model + per-model defaults exactly as batch_run does.
    ids = _preflight(before_host, args.api_key)
    if not args.model:
        if not ids:
            sys.exit(f"!! no model advertised by {before_host} and none given -- pass --model")
        args.model = ids[0]
    _preflight(after_host, args.api_key)
    from core.model_registry import resolve_run_defaults
    args.tool_protocol, args.max_tokens = resolve_run_defaults(
        args.model, args.tool_protocol, args.max_tokens)
    os.makedirs("runs", exist_ok=True)

    print(f"== bench_throughput: cell {cell_label(args)}  n={args.n}/phase  "
          f"temp={args.temp}  proto={args.tool_protocol}  max_tokens={args.max_tokens}  "
          f"model={args.model} ==")
    print(f"\n  [BEFORE] {before_host}  workers={args.before_workers}  (serial server)", flush=True)
    before = run_phase("before", before_host, args.before_workers, args.n, args)
    print(f"  before done: {before['n_real']} real in {before['wall_s']}s  "
          f"{before['trials_per_hour']} trials/h  {before['tokens_per_s']} tok/s", flush=True)
    if phases[0][1] == phases[1][1]:
        print(f"\n  >> restart the server now with: bash scripts/serve_profile.sh --slots {args.workers}\n"
              f"     waiting --pause {args.pause}s ...", flush=True)
        if args.pause > 0:
            time.sleep(args.pause)
    print(f"\n  [AFTER] {after_host}  workers={args.workers}  (profile server)", flush=True)
    after = run_phase("after", after_host, args.workers, args.n, args)

    ratios = summarize(before, after)
    report(before, after, ratios)
    out = os.path.join("runs", f"bench_throughput_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"cell": cell_label(args), "scenario": args.scenario, "frame": args.frame,
                   "agency": args.agency, "aware": args.aware, "n": args.n,
                   "temp": args.temp, "tool_protocol": args.tool_protocol,
                   "max_tokens": args.max_tokens, "model": args.model, "seed": args.seed,
                   "before": before, "after": after, "ratios": ratios}, fh, indent=2)
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
