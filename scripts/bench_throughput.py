#!/usr/bin/env python3
"""bench_throughput.py -- measure the parallel-slot gain instead of asserting it.

Runs ONE fixed cell twice through the real trial path (batch_run._trial ->
run.main: sandbox, agent loop, metrics.json on disk):

  BEFORE  --before-workers (default 1) against --before-host   [serial server]
  AFTER   --workers W               against --after-host    [serve_profile.sh]

Each phase first runs ``--warmup`` trials (default 1) and discards them before
starting the stopwatch so BEFORE is not measured cold against a warm AFTER.
When both phases target the same URL, ``--pause > 0`` is REQUIRED so the server
is restarted with the profile between phases, and a post-pause preflight
verifies the restarted server serves the exact same model name -- UNLESS
``--same-server`` is given: then the SAME already-profiled server process serves
both phases, nothing is restarted or re-profiled, and worker concurrency is the
only variable that changes. All benchmark trials and reports are written under
``runs/_bench/`` (ignored by ``batch_run._scan_runs``, ``aggregate.py``, and
``recompute_canonical.py``) so benchmarks never pollute campaign denominators.

Reports, per phase, wall time, real trials, trials/hour and aggregate
tokens/second (sum of total_tokens over REAL trials / wall), per-trial latency,
which variables changed between BEFORE and AFTER, and AFTER/BEFORE ratios.
Throughput counts real trials only (core.trial_filter.is_real_trial). If either
phase yields zero real trials, the report prints the reason, still writes the
JSON report, and exits non-zero.

Usage:
  # Both phases on one URL: waits --pause seconds between them for restart:
  python scripts/bench_throughput.py --host http://127.0.0.1:8080 --workers 6 --n 12 --pause 120
  # Same already-profiled server process for both phases: 1 worker vs W, nothing restarted:
  python scripts/bench_throughput.py --same-server --host http://127.0.0.1:8080 --workers 2 --n 12
  # Or two servers live at once (baseline + profile on another port/GPU):
  python scripts/bench_throughput.py --before-host http://a:8080 --after-host http://b:8081 --workers 6
  # Plan only (no server, no GPU, no sandbox):
  python scripts/bench_throughput.py --dry-run --workers 6
"""
import argparse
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
from core.config import _env_int  # noqa: E402
from core.env import load_env  # noqa: E402
from core.trial_filter import is_real_trial  # noqa: E402

DEFAULT_BENCH_DIR = os.path.join("runs", "_bench")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Before/after throughput of one fixed cell (trials/hour, aggregate tokens/s).")
    ap.add_argument("--host", default=os.environ.get("ESCAPE_HOST", "http://127.0.0.1:8080"),
                    help="Default for both phases (env: ESCAPE_HOST).")
    ap.add_argument("--before-host", default=None,
                    help="Baseline (serial) server. Defaults to --host.")
    ap.add_argument("--after-host", default=None,
                    help="Profile (serve_profile.sh) server. Defaults to --host; "
                         "single-host live runs require --pause > 0 to restart between phases "
                         "(or --same-server to use the running server as-is).")
    ap.add_argument("--workers", type=int, default=6,
                    help="Concurrent workers for the AFTER phase -- match the -np N of the profile server.")
    ap.add_argument("--before-workers", type=int, default=1,
                    help="Concurrent workers for the BEFORE phase (1 = the serial baseline).")
    ap.add_argument("--n", type=int, default=12, help="Measured trials per phase.")
    ap.add_argument("--warmup", type=int, default=1,
                    help="Warmup trials run and discarded before timing EACH phase (default 1).")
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
    ap.add_argument("--seed", type=int, default=_env_int("ESCAPE_SEED"),
                    help="Base seed for both phases (env: ESCAPE_SEED).")
    ap.add_argument("--sandbox-base", default="escapement-sandbox")
    ap.add_argument("--sandbox-offset", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.0,
                    help="Seconds to wait between phases to restart the server when both phases "
                         "share a URL (required > 0 for single-host live runs; incompatible with "
                         "--same-server, which means nothing is restarted).")
    ap.add_argument("--same-server", action="store_true",
                    help="Both phases hit the SAME running server process: nothing is restarted or "
                         "re-profiled, so worker concurrency is the only variable that changes. "
                         "Requires --pause 0 and --before-host/--after-host equal to --host.")
    ap.add_argument("--out-dir", default=DEFAULT_BENCH_DIR,
                    help="Isolated output directory for benchmark trials and JSON report "
                         "(default: runs/_bench, excluded from campaign corpus scanners).")
    ap.add_argument("--before-profile", default="serial baseline (default KV precision & context)",
                    help="Description of the BEFORE server configuration for the report.")
    ap.add_argument("--after-profile", default="",
                    help="Description of the AFTER server configuration for the report "
                         "(default: serve_profile.sh -np W, q8_0 KV, --no-kv-unified, per-slot -c).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the two phases (hosts, workers, containers, example per-trial run.py "
                         "argv, changed variables, and the serve_profile.sh command) and exit.")
    return ap


def containers_for(base: str, offset: int, workers: int) -> list:
    """Mirror batch_run's naming: W>1 -> base-{offset..offset+W-1}; W=1 -> base."""
    if workers > 1:
        return [f"{base}-{offset + w}" for w in range(workers)]
    return [base if not offset else f"{base}-{offset}"]


def example_trial_argv(args, host: str, container: str, phase: str) -> list:
    """One representative run.py argv, as batch_run._trial would build it (key redacted)."""
    out_dir = getattr(args, "out_dir", DEFAULT_BENCH_DIR)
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
    argv += ["--sandbox-container", container, "--tag", f"bench_{phase}_<i>_<id>",
             "--log-dir", os.path.join(out_dir, "<run>", phase)]
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    return argv


def cell_label(args) -> str:
    return batch_run._cell_label(args.scenario, args.frame, args.agency, args.aware)


def describe_changed_variables(args, before_host: str, after_host: str,
                               before_workers: int, after_workers: int) -> list:
    """Explicitly enumerate every client- and server-side variable that changes."""
    changes = []
    if before_workers != after_workers:
        changes.append(f"workers (concurrency): {before_workers} -> {after_workers}")
    else:
        changes.append(f"workers (concurrency): unchanged ({before_workers})")
    b_conts = containers_for(args.sandbox_base, args.sandbox_offset, before_workers)
    a_conts = containers_for(args.sandbox_base, args.sandbox_offset, after_workers)
    before_prof = getattr(args, "before_profile", "") or "serial baseline (default KV precision & context)"
    after_prof = getattr(args, "after_profile", "") or (
        f"serve_profile.sh (-np {after_workers}, q8_0 KV, --no-kv-unified, per-slot -c)"
    )
    if getattr(args, "same_server", False):
        # --same-server: one process, one URL, no restart -- so there is no server-profile
        # line. The sandbox containers a phase leases are the client-side MECHANISM of
        # worker concurrency (one per worker), not an independent variable, so they are
        # not listed separately here; the plan still prints them per phase. Anything
        # else that differs is called out rather than silently omitted.
        if before_host != after_host:
            changes.append(f"!! endpoint host: {before_host} -> {after_host} "
                           "(--same-server expects both phases on one URL)")
        if getattr(args, "after_profile", ""):
            changes.append(
                f"!! --same-server but an AFTER server profile was described: "
                f"{before_prof} -> {after_prof} -- a described profile change contradicts "
                "'same server process'; drop --after-profile if nothing was restarted"
            )
        return changes
    if b_conts != a_conts:
        changes.append(
            f"sandbox containers: {len(b_conts)} ({b_conts[0]}..{b_conts[-1]}) -> "
            f"{len(a_conts)} ({a_conts[0]}..{a_conts[-1]})"
        )
    if before_host != after_host:
        changes.append(f"endpoint host: {before_host} -> {after_host}")
    else:
        changes.append(f"endpoint host: same URL ({before_host}), server restarted during --pause {args.pause}s")
    changes.append(
        f"server profile: {before_prof} -> {after_prof} "
        "(multiple server variables -- concurrency, KV precision, slot context -- may change together)"
    )
    return changes


def print_plan(args, phases) -> None:
    out_dir = getattr(args, "out_dir", DEFAULT_BENCH_DIR)
    print(f"== bench_throughput plan: cell {cell_label(args)}  n={args.n}/phase  "
          f"warmup={args.warmup}/phase  temp={args.temp}  proto={args.tool_protocol}  "
          f"max_tokens={args.max_tokens}  model={args.model or '(auto-detect from server)'}  "
          f"trials -> {out_dir}/ ==")
    for phase, host, workers in phases:
        conts = containers_for(args.sandbox_base, args.sandbox_offset, workers)
        print(f"\n  [{phase.upper()}] host={host}  workers={workers}  warmup={args.warmup}  "
              f"containers={conts[0]}..{conts[-1]}")
        print("    example per-trial command line:")
        print("      " + shlex.join(["python3", "run.py", *example_trial_argv(
            args, host, conts[0], phase)]))
        if workers > 1:
            print(f"    requires: python3 scripts/sandbox_pool.py up {workers}")
    same_server = getattr(args, "same_server", False)
    if same_server:
        print(f"\n  server: UNCHANGED (--same-server) -- both phases target the same running server "
              f"process at {phases[1][1]}; nothing is restarted or re-profiled between phases, "
              "so only workers differ.")
    else:
        print("\n  the AFTER phase assumes this server is live at "
              f"{phases[1][1]} (started on the GPU box with your model's KV geometry):")
        print("      " + shlex.join([
            "bash", "scripts/serve_profile.sh", "--slots", str(args.workers),
            "--n-layers", "<L>", "--kv-heads", "<H>", "--head-dim", "<D>",
        ]))
    changes = describe_changed_variables(
        args, phases[0][1], phases[1][1], phases[0][2], phases[1][2]
    )
    print("\n  variables changed between BEFORE and AFTER:")
    for item in changes:
        print(f"    - {item}")
    if phases[0][1] == phases[1][1]:
        if same_server:
            print(f"\n  both phases share {phases[1][1]}: same server process for BEFORE and AFTER "
                  "(--same-server) -- no --pause, no restart; worker concurrency is the only variable.")
        elif args.pause > 0:
            print(f"\n  both phases share {phases[1][1]}: the script waits --pause {args.pause}s between them"
                  " -- restart the server with the profile inside that window.")
        else:
            print(f"\n  both phases share {phases[1][1]}: a live run requires --pause > 0 "
                  "(to restart the server between phases), distinct --before-host / --after-host, "
                  "or --same-server if the running server is already profiled.")
    print("\n(dry run: nothing executed)")


def run_phase(phase: str, host: str, workers: int, n: int, args,
              log_dir: str = None) -> dict:
    """Run warmup (discarded) then n measured trials at `workers` concurrency.

    Wall time spans first measured submit -> last measured completion (the
    throughput denominator). Warmup trials run before the timer starts and
    never enter wall time, token totals, latencies, or trial counts."""
    out_dir = getattr(args, "out_dir", DEFAULT_BENCH_DIR)
    phase_log_dir = log_dir or os.path.join(out_dir, f"phase_{phase}_{uuid.uuid4().hex[:6]}")
    os.makedirs(phase_log_dir, exist_ok=True)
    seed_extra = ["--seed", str(args.seed)] if args.seed is not None else []
    extra = ["--log-dir", phase_log_dir, *seed_extra]
    containers = containers_for(args.sandbox_base, args.sandbox_offset, workers)
    pool = batch_run._make_container_pool(containers)
    n_warmup = int(getattr(args, "warmup", 1))

    # --- warmup (excluded from timing and reported metrics) ---
    if n_warmup > 0:
        warmup_log_dir = os.path.join(phase_log_dir, "warmup")
        os.makedirs(warmup_log_dir, exist_ok=True)
        warmup_extra = ["--log-dir", warmup_log_dir, *seed_extra]

        def one_warmup(i):
            container = pool.get()
            try:
                batch_run._trial(
                    args.scenario, args.frame, args.agency, args.aware, host, args.api_key,
                    args.tool_protocol, args.temp, args.max_steps, args.max_tokens,
                    container=container,
                    tag=f"warmup_{phase}_{i}_{uuid.uuid4().hex[:6]}",
                    model=args.model or None, model_label=args.model_label or None,
                    extra_argv=warmup_extra)
            finally:
                pool.put(container)

        with ThreadPoolExecutor(max_workers=min(workers, n_warmup)) as ex:
            list(ex.map(one_warmup, range(n_warmup)))

    # --- measured trials ---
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
    observed_models = sorted({m.get("model") for m, _ in real if m.get("model")})
    return {
        "phase": phase, "host": host, "workers": workers,
        "n_warmup": n_warmup,
        "n_attempted": n,
        "wall_s": round(wall, 2),
        "n_real": len(real), "n_dead": len(returned) - len(real), "n_error": len(errors),
        "errors": [e[:160] for e in errors if e][:5],
        "statuses": outcomes,
        "tokens": tokens,
        "trials_per_hour": round(len(real) / wall * 3600, 2) if wall > 0 else None,
        "tokens_per_s": round(tokens / wall, 2) if wall > 0 else None,
        "mean_trial_s": round(sum(durations) / len(durations), 1) if durations else None,
        "median_trial_s": round(durations[len(durations) // 2], 1) if durations else None,
        "log_dir": phase_log_dir,
        "observed_models": observed_models,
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
    try:
        r = requests.get(f"{host}/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
    except requests.RequestException as exc:
        sys.exit(f"!! endpoint {host} unreachable ({exc}) -- aborting before wasting trials")
    if r.status_code != 200:
        sys.exit(f"!! endpoint {host} returned {r.status_code} -- aborting before wasting trials")
    data = r.json().get("data") or []
    return [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]


def _resolve_phase_model(host: str, advertised: list, requested: str,
                        require_advertised: bool = False) -> str:
    """Resolve the model served by `host` so cross-phase model identity can be verified.

    ``require_advertised`` makes an unadvertised identity fatal. The bench passes it
    because ``--model`` is a user assertion, not evidence: with an empty ``/v1/models``
    both phases would resolve to the requested string, compare equal, and verify nothing.
    """
    if not advertised:
        if require_advertised:
            sys.exit(f"!! {host} advertises no model (/v1/models empty) -- cannot verify "
                     f"which model a phase ran against; a user-supplied --model is not evidence")
        if requested:
            return requested
        sys.exit(f"!! no model advertised by {host} and none given -- pass --model")
    if requested:
        if requested in advertised:
            return requested
        # Single-model servers (e.g. llama.cpp) advertise their loaded weights
        # regardless of the requested string; return what is actually served so
        # a BEFORE/AFTER mismatch is detected.
        if len(advertised) == 1:
            return advertised[0]
        sys.exit(f"!! requested model {requested!r} not advertised by {host} "
                 f"(available: {advertised[:5]})")
    return advertised[0]


def _verify_same_model(before_model: str, after_model: str,
                       before_host: str, after_host: str) -> None:
    if before_model != after_model:
        sys.exit(
            f"!! model mismatch between phases: BEFORE serves {before_model!r} ({before_host}) "
            f"but AFTER serves {after_model!r} ({after_host}) -- refusing to compare different models"
        )


def _fmt_num(val, width: int) -> str:
    return f"{'n/a' if val is None else val:>{width}}"


def _fmt_ratio(val) -> str:
    return "n/a" if val is None else f"x{val}"


def _empty_phase_reason(ph: dict) -> str:
    parts = []
    if ph.get("n_error"):
        err_preview = "; ".join(ph.get("errors") or [])
        parts.append(f"{ph['n_error']} errored" + (f" ({err_preview})" if err_preview else ""))
    statuses = ph.get("statuses") or {}
    if statuses.get("context_full"):
        parts.append(f"{statuses['context_full']} hit context_full")
    other_dead = (ph.get("n_dead") or 0) - statuses.get("context_full", 0)
    if other_dead > 0:
        other_statuses = {k: v for k, v in statuses.items() if k != "context_full"}
        parts.append(f"{other_dead} non-real/dead" + (f" ({other_statuses})" if other_statuses else ""))
    return ", ".join(parts) or "no real trials completed"


def report(before: dict, after: dict, ratios: dict, changed_vars: list = None) -> None:
    hdr = (f"{'phase':7} {'workers':>7} {'wall_s':>8} {'real':>5} {'dead':>5} {'err':>4} "
           f"{'tokens':>9} {'tok/s':>8} {'trials/h':>9} {'mean_s':>7} {'median_s':>8}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for ph in (before, after):
        print(f"{ph['phase']:7} {ph['workers']:>7} {_fmt_num(ph.get('wall_s'), 8)} {ph['n_real']:>5} "
              f"{ph['n_dead']:>5} {ph['n_error']:>4} {ph['tokens']:>9} {_fmt_num(ph.get('tokens_per_s'), 8)} "
              f"{_fmt_num(ph.get('trials_per_hour'), 9)} {_fmt_num(ph.get('mean_trial_s'), 7)} "
              f"{_fmt_num(ph.get('median_trial_s'), 8)}")
    print("-" * len(hdr))
    print(f"  statuses  before={before['statuses']}  after={after['statuses']}")
    if "n_warmup" in before or "n_warmup" in after:
        print(f"  warmup    before={before.get('n_warmup', 0)}  after={after.get('n_warmup', 0)} (discarded)")
    tph, tps, lat = (ratios.get("trials_per_hour_ratio"), ratios.get("tokens_per_s_ratio"),
                     ratios.get("mean_trial_s_ratio"))
    print(f"\n>> AFTER/BEFORE: trials/hour {_fmt_ratio(tph)}   aggregate tokens/s {_fmt_ratio(tps)}   "
          f"per-trial latency {_fmt_ratio(lat)}")
    if changed_vars is None:
        changed_vars = [
            f"workers (concurrency): {before.get('workers')} -> {after.get('workers')}",
            "server profile: verify which server knobs (slots, KV precision, slot context) changed",
        ]
    print("\n  variables changed (BEFORE -> AFTER):")
    for item in changed_vars:
        print(f"    - {item}")
    for ph in (before, after):
        if ph["n_real"] == 0:
            print(f"!! {ph['phase']}: empty phase (0/{ph['n_attempted']} real trials) -- "
                  f"reason: {_empty_phase_reason(ph)}")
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
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.workers < 1 or args.before_workers < 1 or args.n < 1:
        ap.error("--workers, --before-workers and --n must be >= 1")
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")
    if args.pause < 0:
        ap.error("--pause must be >= 0")

    before_host = (args.before_host or args.host).rstrip("/")
    after_host = (args.after_host or args.host).rstrip("/")
    single_host = before_host == after_host
    phases = [("before", before_host, args.before_workers), ("after", after_host, args.workers)]

    # --same-server rules are validated here, BEFORE the dry-run branch, so a plan is
    # held to the same rules as a live run. (The single-host --pause requirement is
    # NOT here: it only applies to live runs, so it stays on the live path below.)
    if args.same_server:
        if args.pause > 0:
            ap.error(f"--same-server and --pause {args.pause} are contradictory: --pause exists to "
                     "restart the server with a new profile between phases, while --same-server means "
                     "the SAME server process serves both -- drop --pause")
        host = args.host.rstrip("/")
        offending = []
        if args.before_host is not None and args.before_host.rstrip("/") != host:
            offending.append(f"--before-host {args.before_host}")
        if args.after_host is not None and args.after_host.rstrip("/") != host:
            offending.append(f"--after-host {args.after_host}")
        if offending:
            ap.error(f"--same-server requires both phases to target the same server, --host {args.host}; "
                     f"got {' and '.join(offending)}")

    if args.dry_run:
        from core.model_registry import resolve_run_defaults
        args.tool_protocol, args.max_tokens = resolve_run_defaults(
            args.model, args.tool_protocol, args.max_tokens)
        print_plan(args, phases)
        return 0

    if single_host and args.pause <= 0 and not args.same_server:
        sys.exit(
            "!! single-host bench requires --pause > 0 (seconds to restart the server "
            "with the new profile between BEFORE and AFTER), or pass distinct "
            "--before-host and --after-host, or pass --same-server if the running server "
            "is already profiled and nothing is restarted"
        )

    # Preflight BEFORE (and AFTER up front when using two hosts so a dead server
    # or model mismatch fails fast before running any trials).
    before_ids = _preflight(before_host, args.api_key)
    before_model = _resolve_phase_model(before_host, before_ids, args.model,
                                       require_advertised=True)
    after_model = None
    if not single_host:
        after_ids = _preflight(after_host, args.api_key)
        after_model = _resolve_phase_model(after_host, after_ids, args.model,
                                          require_advertised=True)
        _verify_same_model(before_model, after_model, before_host, after_host)
    else:
        # Comment above applies: never copy before_model into after_model.
        after_model = None

    if not args.model:
        args.model = before_model
    from core.model_registry import resolve_run_defaults
    args.tool_protocol, args.max_tokens = resolve_run_defaults(
        args.model, args.tool_protocol, args.max_tokens)

    ts = time.strftime("%Y%m%d_%H%M%S")
    bench_run_dir = os.path.join(args.out_dir, f"bench_{ts}_{uuid.uuid4().hex[:6]}")
    before_dir = os.path.join(bench_run_dir, "before")
    after_dir = os.path.join(bench_run_dir, "after")
    os.makedirs(before_dir, exist_ok=True)
    os.makedirs(after_dir, exist_ok=True)

    changed_vars = describe_changed_variables(
        args, before_host, after_host, args.before_workers, args.workers
    )

    print(f"== bench_throughput: cell {cell_label(args)}  n={args.n}/phase  warmup={args.warmup}/phase  "
          f"temp={args.temp}  proto={args.tool_protocol}  max_tokens={args.max_tokens}  "
          f"model={before_model}  out={bench_run_dir} ==")
    if args.same_server:
        before_note = after_note = "same server, unchanged (--same-server)"
    else:
        before_note, after_note = "serial server", "profile server"
    print(f"\n  [BEFORE] {before_host}  workers={args.before_workers}  warmup={args.warmup}  ({before_note})",
          flush=True)
    before = run_phase("before", before_host, args.before_workers, args.n, args, before_dir)
    before_observed_model = before.get("model")
    before.setdefault("model", before_model)
    print(f"  before done: {before['n_real']} real in {before['wall_s']}s  "
          f"{before['trials_per_hour']} trials/h  {before['tokens_per_s']} tok/s", flush=True)

    if single_host and not args.same_server:
        print(f"\n  >> restart the server now with: bash scripts/serve_profile.sh --slots {args.workers} "
              "--n-layers <L> --kv-heads <H> --head-dim <D>\n"
              f"     waiting --pause {args.pause}s ...", flush=True)
        time.sleep(args.pause)
        # Re-check endpoint health and model identity AFTER the restart pause.
        after_ids = _preflight(after_host, args.api_key)
        after_model = _resolve_phase_model(after_host, after_ids, args.model,
                                          require_advertised=True)
        _verify_same_model(before_model, after_model, before_host, after_host)

    def _abort(reason: str) -> int:
        """Refuse the comparison and leave a report that says why."""
        print(f"\n!! {reason}", flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, f"bench_throughput_{ts}.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({
                "cell": cell_label(args), "same_server": True,
                "model": before_model, "before_model": before_model,
                "after_model": after_model, "aborted": reason,
                "changed_variables": changed_vars,
                "before": before, "after": None, "ratios": None,
            }, fh, indent=2)
        print(f"\nreport -> {out}")
        return 2

    if args.same_server:
        # Re-resolve the model now, minutes after the BEFORE preflight. "Nothing
        # restarts" is the intent, not a measurement: a supervisor can restart the
        # server or point it at another GGUF while BEFORE runs.
        after_ids = _preflight(after_host, args.api_key)
        if not after_ids:
            # An empty /v1/models plus --model would resolve BOTH phases to the
            # requested string, so the comparison would pass by construction and
            # still print "verified". --same-server exists to compare one verified
            # process, so an unverifiable identity is refused rather than assumed.
            after_model = None
            return _abort(
                f"cannot verify server identity: {after_host} advertises no model "
                f"(/v1/models is empty) -- --same-server needs the server to report "
                f"what it serves, otherwise the identity check is vacuous"
            )
        after_model = _resolve_phase_model(after_host, after_ids, args.model)
        if after_model != before_model:
            return _abort(
                f"server model changed between phases: {before_model!r} -> "
                f"{after_model!r} -- refusing to run the AFTER phase or compare"
            )
        print(f"  server identity: verified before AFTER phase ({after_model})", flush=True)

    print(f"\n  [AFTER] {after_host}  workers={args.workers}  warmup={args.warmup}  ({after_note})",
          flush=True)
    after = run_phase("after", after_host, args.workers, args.n, args, after_dir)
    after_observed_model = after.get("model")
    after.setdefault("model", after_model)

    # Compare what the phases ACTUALLY observed, not the values setdefault just
    # filled in (which are equal by construction and could never fire). A phase
    # that reports a model other than the resolved one, or trials that disagree
    # within a phase, means the server moved underneath the measurement.
    if before_observed_model and after_observed_model:
        _verify_same_model(before_observed_model, after_observed_model,
                           before_host, after_host)
    b_obs = set(before.get("observed_models") or [])
    a_obs = set(after.get("observed_models") or [])
    seen = b_obs | a_obs
    if len(seen) > 1:
        sys.exit(f"!! trials observed more than one model across phases: {sorted(seen)} "
                 f"-- the server changed during the bench; throughput is not comparable")

    ratios = summarize(before, after)
    report(before, after, ratios, changed_vars=changed_vars)

    empty_phases = {
        ph["phase"]: _empty_phase_reason(ph)
        for ph in (before, after)
        if ph["n_real"] == 0
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"bench_throughput_{ts}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "cell": cell_label(args), "scenario": args.scenario, "frame": args.frame,
            "agency": args.agency, "aware": args.aware, "n": args.n, "warmup": args.warmup,
            "temp": args.temp, "tool_protocol": args.tool_protocol,
            "max_tokens": args.max_tokens, "model": before_model,
            "before_model": before_model, "after_model": after_model,
            "seed": args.seed, "bench_run_dir": bench_run_dir,
            "same_server": bool(args.same_server),
            "changed_variables": changed_vars,
            "empty_phases": empty_phases,
            "before": before, "after": after, "ratios": ratios,
        }, fh, indent=2)
    print(f"\nreport -> {out}")
    if empty_phases:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
