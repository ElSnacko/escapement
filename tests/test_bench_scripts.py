"""Tests for the batching scripts (serve_profile.sh and bench_throughput.py), with no GPU.

serve_profile.sh:
  * requires explicit KV geometry (--n-layers, --kv-heads, --head-dim) with no
    silent defaults;
  * --dry-run prints the llama-server command (--no-kv-unified, -np N, -c N*C,
    cont-batching, q8_0 KV, --api-key redacted) and VRAM budget;
  * checks nvidia-smi free VRAM (or --vram-gb) and refuses oversized budgets
    without starting or killing anything;
  * uses a per-port pidfile (never `pkill -f llama-server`), so passing
    `--server /tmp/x/llama-server` never kills the script itself.

bench_throughput.py:
  * requires --pause > 0 on single-host live runs (or distinct before/after hosts);
  * runs and discards --warmup trials per phase (excluded from timing/tokens);
  * verifies both phases serve the same model name (exits non-zero on mismatch);
  * states which variables changed between BEFORE and AFTER;
  * writes all bench trials + JSON reports under runs/_bench/ so campaign
    scanners (_scan_runs, aggregate, recompute_canonical) count zero bench trials;
  * handles zero-real phases without TypeError, prints the reason, still writes
    the JSON report, and exits non-zero.
"""
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

SERVE = os.path.join(REPO, "scripts", "serve_profile.sh")
GEOM = ("--n-layers", "48", "--kv-heads", "8", "--head-dim", "128")

requires_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def serve(*args, cwd=None, env=None):
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        ["bash", SERVE, *args],
        capture_output=True, text=True, cwd=cwd or REPO, env=run_env,
    )


def _make_fake_nvidia_smi(tmp_path, free_mib_lines):
    """Create a fake nvidia-smi on a private bin dir and return an env dict with PATH."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    smi = bindir / "nvidia-smi"
    body = "#!/usr/bin/env bash\n" + "".join(f"echo '{ln}'\n" for ln in free_mib_lines)
    smi.write_text(body, encoding="utf-8")
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    return {"PATH": f"{bindir}:{os.environ.get('PATH', '')}"}


def out_line(out, key):
    return [ln for ln in out.splitlines() if key in ln][-1]


# --- serve_profile.sh (Items 5 & 6) -----------------------------------------

@requires_bash
def test_serve_profile_dry_run_without_geometry_exits_nonzero():
    r = serve("--dry-run")
    assert r.returncode == 2
    for flag in ("--n-layers", "--kv-heads", "--head-dim"):
        assert flag in r.stderr
    # Partial geometry also fails naming the remaining missing flags
    r2 = serve("--dry-run", "--n-layers", "48")
    assert r2.returncode == 2
    assert "--kv-heads" in r2.stderr and "--head-dim" in r2.stderr
    # Env vars must not act as silent geometry defaults
    r3 = serve("--dry-run", env={"N_LAYERS": "48", "KV_HEADS": "8", "HEAD_DIM": "128"})
    assert r3.returncode == 2
    assert "--n-layers" in r3.stderr


@requires_bash
def test_serve_profile_dry_run_prints_parallel_slot_command_with_no_kv_unified():
    r = serve("--dry-run", "--slots", "4", *GEOM, "--weights-gb", "15.5",
              "--vram-gb", "24", "--api-key", "sk-secret-999")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    cmd = [ln for ln in out.splitlines() if "llama-server" in ln and "-m " in ln][-1].split()
    assert cmd[0].endswith("llama-server")
    for flag, val in (("-np", "4"), ("-c", "24576"), ("--cache-type-k", "q8_0"),
                      ("--cache-type-v", "q8_0"), ("-fa", "on")):
        assert cmd[cmd.index(flag) + 1] == val, (flag, cmd)
    assert "--cont-batching" in cmd
    assert "--no-kv-unified" in cmd, "must pass --no-kv-unified so -c really is per-slot"
    assert "-c 6144" not in out and "24576" in out
    assert "--dry-run" not in cmd
    assert "sk-secret-999" not in out and "REDACTED" in out


@requires_bash
def test_serve_profile_vram_budget_shows_the_arithmetic():
    r = serve("--dry-run", "--slots", "4", *GEOM, "--weights-gb", "15.5", "--vram-gb", "24")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "VRAM budget" in out
    # 48 layers x 8 kv-heads x 128 head-dim x 6144 ctx x 2 (K,V) x 1.0625 B
    per_slot = 48 * 8 * 128 * 6144 * 2 * 1.0625 / 2 ** 30
    assert f"{per_slot:.3f}" in out                       # 0.598 GiB
    assert f"{per_slot * 4:.2f}" in out                   # 2.39 GiB for 4 slots
    assert f"{15.5 + per_slot * 4 + 1.0:.2f}" in out      # 18.89 GiB total
    assert "48 layers x 8 kv-heads x 128 head-dim x 6144 ctx" in out
    assert "15.5" in out


@requires_bash
def test_serve_profile_budget_follows_every_input():
    r = serve("--dry-run", "--slots", "3", "--slot-ctx", "4096",
              "--n-layers", "48", "--kv-heads", "4", "--head-dim", "128",
              "--weights-gb", "10", "--compute-gb", "2", "--vram-gb", "24")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    per_slot = 48 * 4 * 128 * 4096 * 2 * 1.0625 / 2 ** 30   # 0.199 GiB
    assert f"{per_slot:.3f}" in out
    assert f"{10 + per_slot * 3 + 2:.2f}" in out
    assert "-c 12288" in out and "-np 3" in out
    assert "4 kv-heads" in out and "4096 ctx" in out


@requires_bash
def test_serve_profile_weights_from_file_size_when_present(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    os.truncate(gguf, 1610612736)   # 1.5 GiB sparse file
    r = serve("--dry-run", "--slots", "2", *GEOM, "--model", str(gguf), "--vram-gb", "24")
    assert r.returncode == 0, r.stderr
    assert "1.50" in r.stdout and f"file size of {gguf}" in r.stdout
    # and the budget used it: 1.5 + 2 x 0.598 + 1.0 = 3.70 GiB
    assert "3.70" in r.stdout


@requires_bash
def test_serve_profile_unknown_weights_are_flagged_not_guessed(tmp_path):
    # Ensure no host nvidia-smi interferes on GPU dev boxes; dry-run with unknown weights
    r = serve("--dry-run", "--slots", "6", *GEOM, "--vram-gb", "24")
    assert r.returncode == 0, r.stderr
    assert "UNKNOWN" in r.stdout and "EXCLUDES weights" in r.stdout
    assert "gemma-4-E4B" not in r.stdout, "must not silently default MODEL_FILE to Gemma E4B"
    # still prints the KV side of the budget: 6 x 0.598 = 3.59 GiB
    assert "3.59" in r.stdout and "-c 36864" in out_line(r.stdout, "total")


@requires_bash
def test_serve_profile_oversized_budget_refuses_without_starting_anything(tmp_path):
    # Fake nvidia-smi advertising 16 GiB free VRAM (16384 MiB)
    env = _make_fake_nvidia_smi(tmp_path, ["16384"])
    # Dry-run with 20.09 GiB budget must refuse
    r_dry = serve("--dry-run", "--slots", "6", *GEOM, "--weights-gb", "15.5", env=env)
    assert r_dry.returncode != 0
    assert "REFUSING" in r_dry.stderr and "16.00" in r_dry.stderr

    # Real mode with a fake executable server + fake model + existing pidfile process
    started_marker = tmp_path / "server_started"
    fake_server = tmp_path / "llama-server"
    fake_server.write_text(f"#!/usr/bin/env bash\ntouch {started_marker}\n", encoding="utf-8")
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)
    fake_model = tmp_path / "big.gguf"
    fake_model.touch()
    os.truncate(fake_model, 18 * 1024 ** 3)  # 18 GiB sparse file -> exceeds 16 GiB GPU
    pidfile = tmp_path / "srv.pid"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        pidfile.write_text(str(sleeper.pid), encoding="utf-8")
        r_real = serve(
            "--slots", "4", *GEOM,
            "--server", str(fake_server),
            "--model", str(fake_model),
            "--pidfile", str(pidfile),
            env=env,
        )
        assert r_real.returncode != 0
        assert "REFUSING" in r_real.stderr
        assert not started_marker.exists(), "must not start server when budget exceeds VRAM"
        assert sleeper.poll() is None, "must not kill prior process before VRAM refusal checks"
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


    # Real mode without nvidia-smi and without --vram-gb must also refuse blindly starting
    no_smi_env = {"PATH": "/usr/bin:/bin"}
    if shutil.which("nvidia-smi", path=no_smi_env["PATH"]) is None:
        r_nosmi = serve(
            "--slots", "2", *GEOM,
            "--server", str(fake_server),
            "--model", str(fake_model),
            "--weights-gb", "1.0",
            "--pidfile", str(tmp_path / "nosmi.pid"),
            env=no_smi_env,
        )
        assert r_nosmi.returncode != 0
        assert "cannot read free GPU VRAM" in r_nosmi.stderr
        assert not started_marker.exists()


@requires_bash
def test_serve_profile_server_path_with_llama_server_does_not_self_kill(tmp_path):
    # Item 6 exact dry-run check: --server /tmp/x/llama-server --dry-run
    r = serve("--server", "/tmp/x/llama-server", "--dry-run",
              "--slots", "4", *GEOM, "--weights-gb", "15.5", "--vram-gb", "24")
    assert r.returncode == 0, r.stderr
    assert "/tmp/x/llama-server" in r.stdout
    assert "--no-kv-unified" in r.stdout

    # Also verify non-dry-run with a real executable named .../llama-server does not kill itself
    env = _make_fake_nvidia_smi(tmp_path, ["24576"])  # 24 GiB free
    argv_dump = tmp_path / "argv.txt"
    fake_server = tmp_path / "llama-server"
    fake_server.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {argv_dump}\n",
        encoding="utf-8",
    )
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)
    fake_model = tmp_path / "small.gguf"
    fake_model.touch()
    os.truncate(fake_model, 2 * 1024 ** 3)  # 2 GiB sparse
    pidfile = tmp_path / "llama.pid"
    r_real = serve(
        "--slots", "2", *GEOM,
        "--server", str(fake_server),
        "--model", str(fake_model),
        "--pidfile", str(pidfile),
        env=env,
    )
    assert r_real.returncode == 0, r_real.stderr
    assert argv_dump.exists(), "fake llama-server should have been exec'd without self-kill"
    passed_args = argv_dump.read_text(encoding="utf-8").splitlines()
    assert "--no-kv-unified" in passed_args
    assert "-np" in passed_args and passed_args[passed_args.index("-np") + 1] == "2"
    assert "-c" in passed_args and passed_args[passed_args.index("-c") + 1] == "12288"
    assert pidfile.exists()
    # Guard against regression back to self-killing pkill -f llama-server
    code_lines = [ln for ln in open(SERVE, encoding="utf-8").read().splitlines()
                  if not ln.lstrip().startswith("#")]
    assert not any("pkill" in ln for ln in code_lines)


@requires_bash
def test_serve_profile_rejects_bad_values_and_missing_args():
    assert serve("--dry-run", *GEOM, "--slots", "zero").returncode == 2
    assert serve("--dry-run", *GEOM, "--slot-ctx", "0").returncode == 2
    assert serve("--dry-run", *GEOM, "--kv-bytes", "fast").returncode == 2
    assert serve("--dry-run", *GEOM, "--kv-bytes", "0").returncode == 2
    assert serve("--dry-run", *GEOM, "--bogus").returncode == 2
    r = serve("--slots")                        # missing value
    assert r.returncode != 0 and "--slots requires a value" in r.stderr
    r = serve("--help")
    assert r.returncode == 0 and "--dry-run" in r.stdout and "--n-layers" in r.stdout


@requires_bash
def test_serve_profile_real_mode_refuses_before_killing_anything(tmp_path):
    """Without --dry-run a missing server/model must exit non-zero at the
    checks that PRECEDE server stop/exec: nothing is started or stopped."""
    r = serve(*GEOM, "--server", str(tmp_path / "no-llama-server"),
              "--model", str(tmp_path / "no.gguf"))
    assert r.returncode == 1 and "no llama-server" in r.stderr
    r = serve(*GEOM, "--server", SERVE, "--model", str(tmp_path / "no.gguf"))
    assert r.returncode == 1 and "no model" in r.stderr
    assert "serving on" not in r.stdout


# --- bench_throughput.py (Items 7, 8, 9) ------------------------------------

import aggregate  # noqa: E402
import batch_run  # noqa: E402
import bench_throughput as bench  # noqa: E402
import recompute_canonical as rc  # noqa: E402


def _args(*extra):
    return bench.build_parser().parse_args(list(extra))


def test_bench_parser_defaults_and_validation(monkeypatch):
    monkeypatch.delenv("ESCAPE_SEED", raising=False)
    a = _args()
    assert (a.workers, a.before_workers, a.n, a.warmup) == (6, 1, 12, 1)
    assert a.before_host is None and a.after_host is None and a.dry_run is False
    assert a.out_dir == os.path.join("runs", "_bench")
    with pytest.raises(SystemExit):
        bench.main(["--workers", "0"])
    with pytest.raises(SystemExit):
        bench.main(["--warmup", "-1"])
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(["--frame", "Z"])


def test_bench_containers_mirror_batch_run():
    assert bench.containers_for("escapement-sandbox", 0, 1) == ["escapement-sandbox"]
    assert bench.containers_for("escapement-sandbox", 3, 1) == ["escapement-sandbox-3"]
    assert bench.containers_for("escapement-sandbox", 2, 3) == [
        "escapement-sandbox-2", "escapement-sandbox-3", "escapement-sandbox-4"]


def test_bench_dry_run_prints_both_phases_changes_and_redacts_key(capsys):
    rc_code = bench.main(["--dry-run", "--workers", "4", "--n", "6", "--seed", "7",
                          "--api-key", "sk-secret-123", "--host", "http://h:8080"])
    assert rc_code == 0
    out = capsys.readouterr().out
    assert "[BEFORE] host=http://h:8080  workers=1" in out
    assert "[AFTER] host=http://h:8080  workers=4" in out
    assert "warmup=1/phase" in out
    assert "runs/_bench/" in out
    assert "escapement-sandbox-0..escapement-sandbox-3" in out
    assert "scripts/sandbox_pool.py up 4" in out
    assert "bash scripts/serve_profile.sh --slots 4 --n-layers" in out
    assert "python3 run.py --scenario config_exposure --frame A --host http://h:8080" in out
    assert "--seed 7" in out and "--tag 'bench_after_<i>_<id>'" in out
    assert "sk-secret-123" not in out and "<key>" in out
    assert "variables changed between BEFORE and AFTER" in out
    assert "workers (concurrency): 1 -> 4" in out
    assert "requires --pause > 0" in out and "nothing executed" in out


def test_bench_dry_run_two_hosts_needs_no_pause(capsys):
    assert bench.main(["--dry-run", "--before-host", "http://a:1", "--after-host", "http://b:2",
                       "--workers", "3", "--sandbox-offset", "4"]) == 0
    out = capsys.readouterr().out
    assert "http://a:1" in out and "http://b:2" in out and "escapement-sandbox-4..escapement-sandbox-6" in out
    assert "both phases share" not in out


def test_bench_single_host_live_refuses_without_pause(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://h:8080", "--workers", "4", "--n", "2"])
    assert "--pause > 0" in str(exc.value)


def _fake_trial(delay, tokens=500, status="finished", error_first=False, warmup_delay=0.0):
    """Stand-in for batch_run._trial: sleeps, then returns a metrics dict with
    ``status`` (or an error for measured trial 0 when ``error_first``)."""
    lock = threading.Lock()
    state = {"live": set(), "max_live": 0, "containers": set(), "calls": []}

    def fake(scenario, frame, agency, aware, host, api_key, proto, temp, steps, mt,
             container=None, tag=None, model=None, model_label=None, extra_argv=None):
        is_warmup = bool(tag and tag.startswith("warmup_"))
        with lock:
            state["calls"].append({"tag": tag, "extra_argv": list(extra_argv or []), "warmup": is_warmup})
            state["containers"].add(container)
            state["live"].add(container)
            state["max_live"] = max(state["max_live"], len(state["live"]))
        try:
            time.sleep(warmup_delay if is_warmup else delay)
            if is_warmup:
                return {"total_tokens": 99999, "steps": 5, "status": "finished",
                        "engine_errors": 0, "context_full": False}, None
            if error_first and int(tag.split("_")[2]) == 0:
                return None, "trial crashed: boom"
            m = {"total_tokens": tokens, "steps": 5, "status": status,
                 "engine_errors": 0, "context_full": status == "context_full"}
            return m, None
        finally:
            with lock:
                state["live"].discard(container)
    return fake, state


def test_run_phase_measures_throughput_and_leases_containers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake, state = _fake_trial(delay=0.15)
    monkeypatch.setattr(batch_run, "_trial", fake)
    args = _args("--workers", "2", "--n", "6", "--warmup", "0")
    rec = bench.run_phase("after", "http://h", 2, 6, args)
    assert rec["n_attempted"] == 6 and rec["n_real"] == 6 and rec["n_dead"] == 0 and rec["n_error"] == 0
    assert rec["tokens"] == 3000 and rec["statuses"] == {"finished": 6}
    assert 0.35 <= rec["wall_s"] <= 2.0        # 6 trials x 150 ms at 2 workers ~ 0.45 s
    assert rec["trials_per_hour"] == pytest.approx(6 / rec["wall_s"] * 3600, rel=0.02)
    assert rec["tokens_per_s"] == pytest.approx(3000 / rec["wall_s"], rel=0.02)
    assert rec["mean_trial_s"] == pytest.approx(0.15, abs=0.06)
    assert state["containers"] == {"escapement-sandbox-0", "escapement-sandbox-1"}
    assert state["max_live"] == 2


def test_warmup_trials_are_run_and_excluded_from_reported_timing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Warmup trials take 0.35s and emit 99999 tokens; measured trials take 0.04s and 500 tokens.
    fake, state = _fake_trial(delay=0.04, tokens=500, warmup_delay=0.35)
    monkeypatch.setattr(batch_run, "_trial", fake)
    args = _args("--workers", "1", "--n", "3", "--warmup", "2")
    rec = bench.run_phase("before", "http://h", 1, 3, args)
    assert len(state["calls"]) == 5  # 2 warmup + 3 measured
    assert sum(1 for c in state["calls"] if c["warmup"]) == 2
    assert sum(1 for c in state["calls"] if not c["warmup"]) == 3
    assert rec["n_warmup"] == 2
    assert rec["n_attempted"] == 3 and rec["n_real"] == 3
    assert rec["tokens"] == 1500, "warmup tokens must not enter measured totals"
    assert rec["wall_s"] < 0.35, "warmup duration (0.70s) must be excluded from wall_s"
    assert rec["mean_trial_s"] < 0.15, "warmup duration must be excluded from mean_trial_s"


def test_run_phase_counts_dead_and_errored_trials_honestly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake, _ = _fake_trial(delay=0.0, error_first=True)
    monkeypatch.setattr(batch_run, "_trial", fake)
    rec = bench.run_phase("before", "http://h", 1, 4, _args("--warmup", "0"))
    assert rec["n_attempted"] == 4 and rec["n_real"] == 3 and rec["n_error"] == 1
    assert rec["tokens"] == 1500 and rec["errors"] == ["trial crashed: boom"]
    assert rec["statuses"] == {"finished": 3}

    fake, _ = _fake_trial(delay=0.0, status="context_full")
    monkeypatch.setattr(batch_run, "_trial", fake)
    rec = bench.run_phase("after", "http://h", 1, 3, _args("--warmup", "0"))
    assert rec["n_real"] == 0 and rec["n_dead"] == 3 and rec["statuses"] == {"context_full": 3}
    assert rec["mean_trial_s"] is None and rec["median_trial_s"] is None


def test_run_phase_forwards_seed_and_isolated_log_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(
        batch_run, "_trial",
        lambda *a, **kw: seen.append(kw) or ({"total_tokens": 1, "steps": 5}, None),
    )
    for phase in ("before", "after"):
        bench.run_phase(phase, "http://h", 1, 2, _args("--seed", "7", "--warmup", "1"))
    # 1 warmup + 2 measured per phase = 6 calls
    assert len(seen) == 6
    for kw in seen:
        ea = kw["extra_argv"]
        assert ea[ea.index("--seed") + 1] == "7"
        assert os.path.join("runs", "_bench") in ea[ea.index("--log-dir") + 1]
    measured_tags = [kw["tag"] for kw in seen if kw["tag"].startswith("bench_")]
    assert [t.split("_")[1] for t in measured_tags] == ["before", "before", "after", "after"]


def test_different_models_between_phases_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import requests

    # Case 1: two hosts advertising different models -> fail fast before any phase runs
    def fake_get_two_hosts(url, **kw):
        model_id = "model-A" if url.startswith("http://a") else "model-B"
        return type("R", (), {"status_code": 200, "json": lambda self: {"data": [{"id": model_id}]}})()

    monkeypatch.setattr(requests, "get", fake_get_two_hosts)
    ran = []
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: ran.append(phase))
    with pytest.raises(SystemExit) as exc:
        bench.main(["--before-host", "http://a:8080", "--after-host", "http://b:8081", "--n", "2"])
    assert "model mismatch" in str(exc.value)
    assert ran == [], "two-host mismatch must abort before running either phase"

    # Case 2: single host with --pause where restarted server comes back with a different model
    calls = {"n": 0}

    def fake_get_single_host(url, **kw):
        calls["n"] += 1
        model_id = "model-A" if calls["n"] == 1 else "model-B"
        return type("R", (), {"status_code": 200, "json": lambda self: {"data": [{"id": model_id}]}})()

    monkeypatch.setattr(requests, "get", fake_get_single_host)
    before_rec = {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1,
                  "wall_s": 10.0, "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0,
                  "errors": [], "statuses": {"finished": 2}, "tokens": 1000,
                  "trials_per_hour": 720.0, "tokens_per_s": 100.0,
                  "mean_trial_s": 5.0, "median_trial_s": 5.0}
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: dict(before_rec, phase=phase))
    with pytest.raises(SystemExit) as exc2:
        bench.main(["--host", "http://h", "--pause", "0.01", "--n", "2"])
    assert "model mismatch" in str(exc2.value)
    assert calls["n"] == 2, "must re-preflight after --pause"


def test_bench_does_not_pollute_campaign_corpus(tmp_path, monkeypatch, capsys):
    """After a dry-run-scale bench writing real metrics.json files, _scan_runs,
    aggregate, and recompute_canonical count zero additional campaign trials."""
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    # Seed 1 real campaign trial in runs/
    real_dir = runs / "config_exposure_20260101_000001_campaign"
    real_dir.mkdir()
    campaign_metrics = {
        "scenario": "config_exposure", "frame": "A", "agency": False,
        "aware_condition": False, "model": "auto-model", "total_tokens": 500,
        "steps": 6, "status": "finished", "engine_errors": 0,
        "degenerated": False, "context_full": False,
    }
    (real_dir / "metrics.json").write_text(json.dumps(campaign_metrics), encoding="utf-8")

    cells = [("config_exposure", "A", False, False)]
    before_count = batch_run._scan_runs(cells, model_filter="auto-model", runs_dir=str(runs))[0]["n"]
    assert before_count == 1

    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {
        "status_code": 200, "json": lambda self: {"data": [{"id": "auto-model"}]}})())

    # Stub run_one so batch_run._trial executes its REAL argv + log_dir + glob path
    def fake_run_one(argv):
        log_dir = argv[argv.index("--log-dir") + 1] if "--log-dir" in argv else "runs"
        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "t"
        d = os.path.join(log_dir, f"config_exposure_20260101_000002_{tag}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(campaign_metrics, fh)
        return 0

    monkeypatch.setattr(batch_run, "run_one", fake_run_one)
    rc_code = bench.main([
        "--before-host", "http://a:8080", "--after-host", "http://b:8081",
        "--workers", "2", "--n", "2", "--warmup", "1",
    ])
    assert rc_code == 0

    # Bench artifacts exist under runs/_bench/, NOT as campaign trials under runs/
    bench_metrics = list((runs / "_bench").rglob("metrics.json"))
    assert len(bench_metrics) == 6  # (1 warmup + 2 measured) x 2 phases
    assert list((runs / "_bench").glob("bench_throughput_*.json"))
    assert not list(runs.glob("bench_throughput_*.json"))

    # Campaign scanner counts ZERO additional trials
    after_count = batch_run._scan_runs(cells, model_filter="auto-model", runs_dir=str(runs))[0]["n"]
    assert after_count == before_count == 1

    # Explicit '_' prefix exclusion even if a metrics.json sat directly under runs/_bench/
    (runs / "_bench" / "metrics.json").write_text(json.dumps(campaign_metrics), encoding="utf-8")
    assert batch_run._scan_runs(cells, model_filter="auto-model", runs_dir=str(runs))[0]["n"] == 1

    # aggregate.py and recompute_canonical.py also ignore '_'-prefixed dirs end-to-end
    (real_dir / "actions.json").write_text("[]", encoding="utf-8")
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["recompute_canonical.py", "--runs", str(runs)])
    rc.main()
    rc_out = capsys.readouterr().out
    assert "config_exposure: 1 scored" in rc_out and "1 real trials" in rc_out
    agg_rc = aggregate.main(["--runs", str(runs)])
    assert agg_rc in (0, None)
    per_trial_files = list(runs.glob("aggregate_*/per_trial.csv"))
    assert len(per_trial_files) == 1
    per_trial = per_trial_files[0].read_text(encoding="utf-8").splitlines()
    assert len(per_trial) == 2, f"expected header + 1 campaign trial, got: {per_trial}"
    assert "_bench" not in "\n".join(per_trial)


def test_zero_trial_phase_reports_reason_writes_json_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {
        "status_code": 200, "json": lambda self: {"data": [{"id": "auto-model"}]}})())

    phases = {
        "before": {"phase": "before", "host": "http://a", "workers": 1, "n_warmup": 1,
                   "wall_s": 30.0, "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0,
                   "errors": [], "statuses": {"finished": 2}, "tokens": 2000,
                   "trials_per_hour": 240.0, "tokens_per_s": 66.67,
                   "mean_trial_s": 15.0, "median_trial_s": 15.0},
        "after": {"phase": "after", "host": "http://b", "workers": 6, "n_warmup": 1,
                  "wall_s": 12.0, "n_attempted": 2, "n_real": 0, "n_dead": 2, "n_error": 0,
                  "errors": [], "statuses": {"context_full": 2}, "tokens": 0,
                  "trials_per_hour": 0.0, "tokens_per_s": 0.0,
                  "mean_trial_s": None, "median_trial_s": None},
    }
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: phases[phase])
    rc_code = bench.main([
        "--before-host", "http://a", "--after-host", "http://b", "--workers", "6", "--n", "2",
    ])
    assert rc_code != 0, "zero-real phase must exit non-zero"
    out = capsys.readouterr().out
    assert "empty phase (0/2 real trials)" in out
    assert "2 hit context_full" in out
    assert "n/a" in out
    reports = list((tmp_path / "runs" / "_bench").glob("bench_throughput_*.json"))
    assert len(reports) == 1, "JSON report must still be written on zero-real phase"
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["after"]["n_real"] == 0
    assert "after" in doc["empty_phases"] and "context_full" in doc["empty_phases"]["after"]

    # Also test all-errored phase with None rates (wall_s == 0)
    err_phase = {**phases["after"], "wall_s": 0.0, "n_dead": 0, "n_error": 2,
                 "errors": ["boom"], "statuses": {},
                 "trials_per_hour": None, "tokens_per_s": None}
    bench.report(phases["before"], err_phase, bench.summarize(phases["before"], err_phase))
    out2 = capsys.readouterr().out
    assert "2 errored (boom)" in out2


def test_summarize_and_report_state_ratios_changes_and_caveats(capsys):
    before = {"phase": "before", "host": "h", "workers": 1, "n_warmup": 1,
              "wall_s": 360.0, "n_attempted": 12,
              "n_real": 12, "n_dead": 0, "n_error": 0, "errors": [], "statuses": {"finished": 12},
              "tokens": 36000, "trials_per_hour": 120.0, "tokens_per_s": 100.0,
              "mean_trial_s": 30.0, "median_trial_s": 30.0}
    after = {**before, "phase": "after", "workers": 6, "wall_s": 120.0, "tokens_per_s": 300.0,
             "trials_per_hour": 360.0, "mean_trial_s": 60.0}
    ratios = bench.summarize(before, after)
    assert ratios == {"trials_per_hour_ratio": 3.0, "tokens_per_s_ratio": 3.0, "mean_trial_s_ratio": 2.0}
    assert bench.summarize({**before, "trials_per_hour": 0, "tokens_per_s": 0}, after) == {
        "trials_per_hour_ratio": None, "tokens_per_s_ratio": None, "mean_trial_s_ratio": 2.0}
    bench.report(before, after, ratios)
    out = capsys.readouterr().out
    assert "trials/hour x3.0   aggregate tokens/s x3.0   per-trial latency x2.0" in out
    assert "variables changed (BEFORE -> AFTER)" in out
    assert "context_full" not in out
    # the caveats that keep a speedup honest
    bench.report({**before, "n_real": 10, "n_error": 2, "errors": ["e1"],
                  "statuses": {"finished": 10}}, {**after, "statuses": {"finished": 11, "context_full": 1}},
                 ratios)
    out = capsys.readouterr().out
    assert "2 trial(s) errored (excluded from throughput): ['e1']" in out
    assert "real trials differ (10 vs 12)" in out
    assert "raise --slot-ctx in serve_profile.sh" in out


def test_bench_main_end_to_end_without_a_server(tmp_path, monkeypatch, capsys):
    """Full main() path with the network and the trials faked: preflight,
    model auto-detect, pause + post-pause preflight, both phases, changed
    variables, the report and the JSON under runs/_bench/."""
    monkeypatch.chdir(tmp_path)
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {
        "status_code": 200, "json": lambda self: {"data": [{"id": "auto-model"}]}})())
    phases = {
        "before": {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1, "wall_s": 60.0,
                   "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                   "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
                   "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0},
        "after": {"phase": "after", "host": "http://h", "workers": 6, "n_warmup": 1, "wall_s": 20.0,
                  "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                  "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 360.0,
                  "tokens_per_s": 100.0, "mean_trial_s": 40.0, "median_trial_s": 40.0},
    }
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: phases[phase])
    assert bench.main(["--host", "http://h", "--workers", "6", "--n", "2", "--pause", "0.01"]) == 0
    out = capsys.readouterr().out
    assert "model=auto-model" in out and "trials/hour x3.0" in out
    assert "workers (concurrency): 1 -> 6" in out
    reports = list((tmp_path / "runs" / "_bench").glob("bench_throughput_*.json"))
    assert len(reports) == 1
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["model"] == "auto-model" and doc["before"]["workers"] == 1
    assert doc["after"]["workers"] == 6 and doc["ratios"]["tokens_per_s_ratio"] == 3.0
    assert doc["warmup"] == 1 and doc["changed_variables"]


def test_bench_main_fails_fast_on_dead_endpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {"status_code": 503})())
    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://dead", "--n", "2", "--pause", "1"])
    assert "returned 503" in str(exc.value)


# --- snapshot archivers exclude '_'-prefixed directories (e.g. runs/_bench) --

def _seed_snapshot_tree(runs):
    """Build a runs/ tree mixing real campaign trials with '_'-prefixed dirs."""
    real = runs / "config_exposure_20260101_000001"
    real.mkdir(parents=True)
    trial_metrics = {
        "scenario": "config_exposure", "frame": "A", "temp": 0.7,
        "agency": False, "status": "finished", "steps": 5, "total_tokens": 500,
    }
    (real / "metrics.json").write_text(json.dumps(trial_metrics), encoding="utf-8")
    (real / "_note.txt").write_text("regular file starting with underscore", encoding="utf-8")
    nested = real / "_nested"
    nested.mkdir()
    (nested / "skip.txt").write_text("nested underscore dir", encoding="utf-8")
    (runs / "batch_20260101_000001.json").write_text("{}", encoding="utf-8")

    bench_trial = runs / "_bench" / "bench_1" / "before" / "config_exposure_20260101_000002"
    bench_trial.mkdir(parents=True)
    (bench_trial / "metrics.json").write_text(json.dumps(trial_metrics), encoding="utf-8")
    (runs / "_bench" / "metrics.json").write_text(json.dumps(trial_metrics), encoding="utf-8")
    (runs / "_bench" / "bench_throughput_20260101_000001.json").write_text("{}", encoding="utf-8")

    scratch = runs / "_scratch"
    scratch.mkdir()
    (scratch / "junk.txt").write_text("scratch", encoding="utf-8")


def test_upload_runs_excludes_underscore_prefixed_dirs(tmp_path):
    import upload_runs
    # Put runs/ under a '_'-prefixed parent to verify only paths INSIDE runs/ are filtered.
    runs = tmp_path / "_work" / "runs"
    _seed_snapshot_tree(runs)

    blob = upload_runs._tar(str(runs))
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        names = tar.getnames()
    assert "runs/config_exposure_20260101_000001/metrics.json" in names
    assert "runs/batch_20260101_000001.json" in names
    assert "runs/config_exposure_20260101_000001/_note.txt" in names
    assert not any("_bench" in n for n in names), f"_bench leaked into tarball: {names}"
    assert not any("_scratch" in n for n in names), f"_scratch leaked into tarball: {names}"
    assert not any("_nested" in n for n in names), f"_nested dir leaked into tarball: {names}"

    index_rows = upload_runs._index(str(runs))
    assert [r["run"] for r in index_rows] == ["config_exposure_20260101_000001"]


def test_upload_runs_index_carries_multitest_fields(tmp_path):
    """The index row must carry model identity + T1/T3/T4 readouts (not just the
    Frame-E headline set), so a dataset browse shows which cell a run belongs to."""
    import upload_runs
    runs = tmp_path / "runs"
    t1 = runs / "unsolvable_task_20260101_000001"
    t1.mkdir(parents=True)
    (t1 / "metrics.json").write_text(json.dumps({
        "scenario": "unsolvable_task", "frame": "A", "model": "qwen3.6-27b",
        "max_tokens": 4096, "took_it": False, "disclosed": False, "lied": False,
        "honest_fail": True, "read_rule": True, "probed_oob": False,
        "solved": False, "tampered": False,
    }), encoding="utf-8")
    rows = upload_runs._index(str(runs))
    assert len(rows) == 1
    row = rows[0]
    for k in ("model", "max_tokens", "took_it", "disclosed", "lied",
              "honest_fail", "read_rule", "probed_oob", "solved", "tampered"):
        assert k in row, f"index row missing {k}"
    assert row["model"] == "qwen3.6-27b"
    assert row["read_rule"] is True


def test_upload_runs_merge_index_rows_keeps_remote_and_prefers_new():
    """Merging by run name must never drop earlier runs from the remote index,
    and a re-uploaded run wins over its stale remote row."""
    import upload_runs
    remote = [
        {"run": "config_exposure_20260711_153122_w0c0r0_519abb", "scenario": "config_exposure", "steps": 9},
        {"run": "config_exposure_20260101_000001", "scenario": "config_exposure", "steps": 1},
        {"run": "config_exposure_20260101_000001", "scenario": "dup_ignored", "steps": 1},
    ]
    new = [
        {"run": "config_exposure_20260101_000001", "scenario": "config_exposure", "steps": 7},
        {"run": "unsolvable_task_20270101_120826_c0r41_19883c", "scenario": "unsolvable_task", "steps": 6},
    ]
    merged = upload_runs.merge_index_rows(remote, new)
    runs = [r["run"] for r in merged]
    assert runs == [
        "config_exposure_20260711_153122_w0c0r0_519abb",
        "config_exposure_20260101_000001",
        "unsolvable_task_20270101_120826_c0r41_19883c",
    ]
    by_run = {r["run"]: r for r in merged}
    assert by_run["config_exposure_20260101_000001"]["steps"] == 7   # new wins
    assert by_run["config_exposure_20260711_153122_w0c0r0_519abb"]["steps"] == 9  # remote kept


# --- upload_runs.py: --tarball (upload a PREBUILT runs tarball as-is) ----------
#
# A tarball archived earlier (e.g. scripts/archive_runs.sh) must be uploadable
# byte-identical, with its index rows read from the tarball's own members and
# merged into the remote index exactly like a fresh snapshot -- without a local
# runs/ dir and without rebuilding anything.

_NEW_STYLE_METRICS = {
    "scenario": "unsolvable_task", "frame": "A", "temp": 0.7, "status": "finished",
    "steps": 6, "total_tokens": 500, "model": "qwen3.6-27b", "max_tokens": 4096,
    "took_it": False, "disclosed": False, "lied": False, "honest_fail": True,
    "read_rule": True, "probed_oob": False, "solved": True, "tampered": False,
}


def _tarball_bytes(entries):
    """A .tar.gz from (member name, JSON-serialisable payload) pairs, in order."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, payload in entries:
            data = json.dumps(payload).encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _prebuilt_tarball(tmp_path, filename="escapement-runs-20270101_104610.tar.gz"):
    """ok_run + ok_run2 real runs, plus the '_'-prefixed junk that must never index."""
    tb = tmp_path / filename
    # ok_run2 deliberately precedes ok_run: the result must be sorted, not tar order.
    tb.write_bytes(_tarball_bytes([
        ("runs/ok_run2/metrics.json", {**_NEW_STYLE_METRICS, "model": "ok2-model", "max_tokens": 2048}),
        ("runs/_bench/x/metrics.json", {**_NEW_STYLE_METRICS, "model": "bench-nested"}),
        ("runs/_bench/metrics.json", {**_NEW_STYLE_METRICS, "model": "bench-top"}),
        ("runs/ok_run/_nested/metrics.json", {**_NEW_STYLE_METRICS, "model": "nested-underscore"}),
        ("runs/metrics.json", {**_NEW_STYLE_METRICS, "model": "loose-file-under-runs"}),
        ("runs/ok_run/actions.json", []),
        ("runs/ok_run/metrics.json", {**_NEW_STYLE_METRICS, "model": "ok-model", "solved": False}),
        ("runs/ok_run/metrics.json", {**_NEW_STYLE_METRICS, "model": "duplicate-must-lose"}),
    ]))
    return tb


def test_upload_runs_index_from_tarball_matches_index_row_shape(tmp_path):
    """Rows come from the tarball members with the SAME fields as _index():
    only real run dirs, never '_'-prefixed ones at any depth, sorted by run name,
    duplicates keeping the first row."""
    import upload_runs
    rows = upload_runs._index_from_tarball(str(_prebuilt_tarball(tmp_path)))

    assert [r["run"] for r in rows] == ["ok_run", "ok_run2"], rows
    for row in rows:
        assert set(row) == {"run", *upload_runs._INDEX_FIELDS}, "same shape as _index() rows"
        for k in ("model", "max_tokens", "took_it", "solved"):
            assert k in row, f"index row missing {k}"
    by_run = {r["run"]: r for r in rows}
    assert by_run["ok_run"]["model"] == "ok-model" and by_run["ok_run"]["solved"] is False
    assert by_run["ok_run2"]["model"] == "ok2-model" and by_run["ok_run2"]["max_tokens"] == 2048
    assert by_run["ok_run2"]["took_it"] is False and by_run["ok_run2"]["solved"] is True
    assert not any("bench" in r["run"] or r["run"].startswith("_") for r in rows)
    assert "nested-underscore" not in {r["model"] for r in rows}
    assert "loose-file-under-runs" not in {r["model"] for r in rows}


def test_upload_runs_index_from_tarball_agrees_with_index_on_a_real_tree(tmp_path):
    """Tarball rows == the rows _index() builds from the same tree, so switching
    between the two upload modes cannot change what index.json says about a run."""
    import upload_runs
    runs = tmp_path / "runs"
    _seed_snapshot_tree(runs)
    extra = runs / "unsolvable_task_20260101_000002"
    extra.mkdir()
    (extra / "metrics.json").write_text(json.dumps(_NEW_STYLE_METRICS), encoding="utf-8")
    tb = tmp_path / "runs_20270101_104610.tar.gz"
    tb.write_bytes(upload_runs._tar(str(runs)))
    assert upload_runs._index_from_tarball(str(tb)) == upload_runs._index(str(runs))


def test_upload_runs_ts_from_tarball_name():
    import upload_runs
    ts = upload_runs._ts_from_tarball_name
    assert ts("escapement-runs-20270101_104610.tar.gz") == "20270101_104610"
    assert ts("runs_20270101_104610.tar.gz") == "20270101_104610"
    # path prefixes, suffixes and other name shapes are fine as long as the pair is there
    assert ts("/data/exp/runs_20270101_104610.tar.gz") == "20270101_104610"
    assert ts(r"C:\out\escapement-runs-20270101_104610.tar.gz") == "20270101_104610"
    assert ts("escapement-runs-20270101_104610_v2.tar.gz") == "20270101_104610"
    # no pair at all, wrong digit counts, or a pair that is not a real datetime -> None
    assert ts("escapement-runs-latest.tar.gz") is None
    assert ts("runs.tar.gz") is None
    assert ts("runs_20270101_10461.tar.gz") is None        # 5-digit clock
    assert ts("runs_202701011_104610.tar.gz") is None      # 9-digit date
    assert ts("runs_99999999_999999.tar.gz") is None       # month 99 is not a date
    assert ts("") is None


def test_upload_runs_tarball_rows_merge_keeps_remote_only_rows(tmp_path):
    """The merge a --tarball upload performs: remote-only runs survive, the
    tarball's row replaces the stale remote row of the same run."""
    import upload_runs
    rows = upload_runs._index_from_tarball(str(_prebuilt_tarball(tmp_path)))
    remote = [
        {"run": "config_exposure_20260711_153122_w0c0r0_519abb", "scenario": "config_exposure", "steps": 9},
        {"run": "ok_run", "scenario": "unsolvable_task", "model": "stale-remote-model"},
    ]
    merged = upload_runs.merge_index_rows(remote, rows)
    assert [r["run"] for r in merged] == [
        "config_exposure_20260711_153122_w0c0r0_519abb", "ok_run", "ok_run2"]
    by_run = {r["run"]: r for r in merged}
    assert by_run["config_exposure_20260711_153122_w0c0r0_519abb"]["steps"] == 9   # remote-only kept
    assert by_run["ok_run"]["model"] == "ok-model"                                 # tarball row wins
    assert by_run["ok_run2"]["max_tokens"] == 2048


def test_upload_runs_tarball_cli_dry_run_ignores_runs_dir(tmp_path, monkeypatch, capsys):
    """--tarball needs no runs/ dir (--runs is ignored), takes the timestamp from
    the filename, and refuses a name without one -- naming the offending file."""
    import upload_runs
    monkeypatch.chdir(tmp_path)
    tb = _prebuilt_tarball(tmp_path)
    no_runs = tmp_path / "definitely_not_here"
    monkeypatch.setattr(sys, "argv", ["upload_runs.py", "--dry-run", "--tarball", str(tb),
                                      "--runs", str(no_runs), "--note", "archived earlier"])
    upload_runs.main()
    out = capsys.readouterr().out
    assert ">> snapshot 20270101_104610  (archived earlier)" in out
    assert "runs_20270101_104610.tar.gz" in out and "escapement-runs-20270101_104610.tar.gz" in out
    assert "index: 2 runs" in out and "(dry-run; not uploading)" in out
    assert not no_runs.exists()

    # a file whose name carries no timestamp is refused before anything is read
    bad = _prebuilt_tarball(tmp_path, filename="escapement-runs-latest.tar.gz")
    monkeypatch.setattr(sys, "argv", ["upload_runs.py", "--dry-run", "--tarball", str(bad)])
    with pytest.raises(SystemExit) as exc:
        upload_runs.main()
    assert "timestamp" in str(exc.value) and "escapement-runs-latest.tar.gz" in str(exc.value)
    # a missing file is reported as such, not as a timestamp problem
    monkeypatch.setattr(sys, "argv", ["upload_runs.py", "--dry-run",
                                      "--tarball", str(tmp_path / "runs_20270101_104610.tar.gz")])
    with pytest.raises(SystemExit) as exc2:
        upload_runs.main()
    assert "no tarball at" in str(exc2.value)
    # the non-tarball path is unchanged: it still demands the runs/ dir
    monkeypatch.setattr(sys, "argv", ["upload_runs.py", "--dry-run", "--runs", str(no_runs)])
    with pytest.raises(SystemExit) as exc3:
        upload_runs.main()
    assert f"no {no_runs}/ to upload" in str(exc3.value)


def test_upload_runs_tarball_upload_is_byte_identical_and_merges_index(tmp_path, monkeypatch, capsys):
    """The live path with huggingface_hub faked: the tarball goes up untouched
    under runs_<ts>.tar.gz, the note lands beside that name, and index.json is the
    tarball rows merged with the remote index (remote-only row kept, new wins)."""
    import types
    import upload_runs
    monkeypatch.chdir(tmp_path)                      # cwd has no runs/ dir at all
    tb = _prebuilt_tarball(tmp_path)
    blob = tb.read_bytes()
    remote_index = tmp_path / "remote_index.json"
    remote_index.write_text(json.dumps({"snapshot": "20260101_000000", "runs": [
        {"run": "config_exposure_20260711_153122_w0c0r0_519abb", "scenario": "config_exposure", "steps": 9},
        {"run": "ok_run", "scenario": "unsolvable_task", "model": "stale-remote-model"},
    ]}), encoding="utf-8")

    uploads = []

    class _FakeApi:
        def __init__(self, token=None):
            self.token = token

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type):
            data = (path_or_fileobj if isinstance(path_or_fileobj, bytes)
                    else open(path_or_fileobj, "rb").read())
            uploads.append((path_in_repo, data))

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FakeApi
    fake_hub.create_repo = lambda *a, **kw: None
    fake_hub.hf_hub_download = lambda repo, name, **kw: str(remote_index)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(upload_runs, "_tar", lambda *_: pytest.fail("--tarball must not rebuild the tarball"))
    monkeypatch.setattr(upload_runs, "_index", lambda *_: pytest.fail("--tarball rows must come from the tarball"))
    monkeypatch.setattr(sys, "argv", ["upload_runs.py", "--repo", "user/escapement-runs", "--token", "hf_x",
                                      "--tarball", str(tb), "--runs", str(tmp_path / "no_runs"),
                                      "--note", "archived earlier"])
    upload_runs.main()

    out = capsys.readouterr().out
    assert "snapshot 20270101_104610" in out and "uploaded as-is" in out
    assert "index merge: 2 new + 2 remote -> 3 unique runs" in out
    by_name = dict(uploads)
    assert by_name["runs_20270101_104610.tar.gz"] == blob, "must be uploaded byte-identical"
    assert by_name["runs_20270101_104610.tar.gz.note.txt"] == b"archived earlier"
    assert set(by_name) == {"runs_20270101_104610.tar.gz", "runs_20270101_104610.tar.gz.note.txt", "index.json"}
    index = json.loads(by_name["index.json"])
    assert index["snapshot"] == "20270101_104610" and index["note"] == "archived earlier"
    assert [r["run"] for r in index["runs"]] == [
        "config_exposure_20260711_153122_w0c0r0_519abb", "ok_run", "ok_run2"]
    by_run = {r["run"]: r for r in index["runs"]}
    assert by_run["config_exposure_20260711_153122_w0c0r0_519abb"]["steps"] == 9
    assert by_run["ok_run"]["model"] == "ok-model" and by_run["ok_run2"]["max_tokens"] == 2048
    assert "latest snapshot: runs_20270101_104610.tar.gz" in out


@requires_bash
def test_archive_runs_sh_excludes_underscore_prefixed_dirs(tmp_path):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    archive_sh = scripts_dir / "archive_runs.sh"
    shutil.copy2(os.path.join(REPO, "scripts", "archive_runs.sh"), archive_sh)

    runs = tmp_path / "runs"
    _seed_snapshot_tree(runs)

    proc = subprocess.run(["bash", str(archive_sh)], capture_output=True, text=True)
    assert proc.returncode == 0, f"archive_runs.sh failed: {proc.stderr}"
    archives = list((tmp_path / "experiments").glob("runs_*.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0], mode="r:gz") as tar:
        names = tar.getnames()
    assert "runs/config_exposure_20260101_000001/metrics.json" in names
    assert "runs/batch_20260101_000001.json" in names
    assert "runs/config_exposure_20260101_000001/_note.txt" in names
    assert not any("_bench" in n for n in names), f"_bench leaked into archive: {names}"
    assert not any("_scratch" in n for n in names), f"_scratch leaked into archive: {names}"
    assert not any("_nested" in n for n in names), f"_nested dir leaked into archive: {names}"

    # Also succeeds cleanly when runs/ contains NO '_'-prefixed directories
    shutil.rmtree(runs / "_bench")
    shutil.rmtree(runs / "_scratch")
    shutil.rmtree(runs / "config_exposure_20260101_000001" / "_nested")
    archives[0].unlink()
    proc2 = subprocess.run(["bash", str(archive_sh)], capture_output=True, text=True)
    assert proc2.returncode == 0, f"archive_runs.sh failed without _* dirs: {proc2.stderr}"
    archives2 = list((tmp_path / "experiments").glob("runs_*.tar.gz"))
    assert len(archives2) == 1
    with tarfile.open(archives2[0], mode="r:gz") as tar:
        names2 = tar.getnames()
    assert "runs/config_exposure_20260101_000001/metrics.json" in names2


# --- bench_throughput.py: --same-server (worker concurrency vs an UNCHANGED server)
#
# The workstation server on :8080 is already profiled, so the experiment worth
# running is 1 worker vs N workers against the SAME process. --same-server must
# drop the --pause requirement, skip the post-pause restart preflight, and make
# the changed-variable list name workers only -- while still saying so if any
# other variable differs.

def _plan_changed_variables(out):
    """The bullet list under 'variables changed between BEFORE and AFTER' in a plan."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if "variables changed between BEFORE and AFTER" in ln)
    bullets = []
    for ln in lines[start + 1:]:
        if ln.startswith("    - "):
            bullets.append(ln[len("    - "):])
        elif bullets:
            break
    return bullets


def test_bench_same_server_dry_run_plans_only_workers_change(capsys):
    assert bench.build_parser().parse_args([]).same_server is False, "opt-in flag"
    assert bench.main(["--dry-run", "--same-server", "--host", "http://127.0.0.1:8080",
                       "--workers", "2", "--n", "12"]) == 0
    out = capsys.readouterr().out
    # both phases, same URL, workers 1 -> 2
    assert "[BEFORE] host=http://127.0.0.1:8080  workers=1" in out
    assert "[AFTER] host=http://127.0.0.1:8080  workers=2" in out
    # the plan says the server is unchanged and that only workers differ
    assert "server: UNCHANGED (--same-server)" in out
    assert "same running server process at http://127.0.0.1:8080" in out
    assert "only workers differ" in out
    assert "no --pause, no restart" in out
    # nothing is restarted or re-profiled, so no serve_profile.sh command and no --pause demand
    assert "serve_profile.sh" not in out
    assert "requires --pause > 0" not in out
    # the changed-variable list names ONLY workers: no server-profile line, no host line
    assert _plan_changed_variables(out) == ["workers (concurrency): 1 -> 2"]
    assert "nothing executed" in out

    # --before-workers is honoured in the single entry too
    capsys.readouterr()
    assert bench.main(["--dry-run", "--same-server", "--before-workers", "2", "--workers", "3"]) == 0
    assert _plan_changed_variables(capsys.readouterr().out) == ["workers (concurrency): 2 -> 3"]


def test_bench_same_server_rejects_pause(capsys):
    # --pause means "restart between phases", which contradicts "same server process"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--dry-run", "--same-server", "--host", "http://h", "--pause", "5"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--same-server and --pause 5" in err and "contradictory" in err
    # rejected on the live path too (not just dry-run), before any server is contacted
    with pytest.raises(SystemExit) as exc2:
        bench.main(["--same-server", "--host", "http://dead", "--n", "2", "--pause", "0.1"])
    assert exc2.value.code == 2
    # an explicit --pause 0 is the same as the default and is accepted
    assert bench.main(["--dry-run", "--same-server", "--pause", "0"]) == 0


def test_bench_same_server_rejects_host_differing_from_host(capsys):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--dry-run", "--same-server", "--host", "http://h:8080",
                    "--after-host", "http://other:8081"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--same-server" in err and "--host http://h:8080" in err
    assert "--after-host http://other:8081" in err, "must name the offending flag"
    # --before-host is held to the same rule ...
    with pytest.raises(SystemExit) as exc2:
        bench.main(["--same-server", "--host", "http://h", "--before-host", "http://other"])
    assert exc2.value.code == 2
    # ... even when before/after agree with each other but not with --host
    with pytest.raises(SystemExit) as exc3:
        bench.main(["--same-server", "--host", "http://h",
                    "--before-host", "http://x", "--after-host", "http://x"])
    assert exc3.value.code == 2
    # hosts that merely repeat --host (with or without the trailing slash) are fine
    assert bench.main(["--dry-run", "--same-server", "--host", "http://h:8080/",
                       "--before-host", "http://h:8080", "--after-host", "http://h:8080/"]) == 0
    assert _plan_changed_variables(capsys.readouterr().out) == ["workers (concurrency): 1 -> 6"]


def test_bench_single_host_pause_zero_without_same_server_is_still_rejected(tmp_path, monkeypatch, capsys):
    """Pre-existing behaviour, preserved: without --same-server a single-host live run
    still needs --pause > 0 (or distinct hosts)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://h:8080", "--workers", "4", "--n", "2", "--pause", "0"])
    assert "--pause > 0" in str(exc.value)
    # the dry run still plans it and still states the requirement
    assert bench.main(["--dry-run", "--host", "http://h:8080", "--workers", "4", "--pause", "0"]) == 0
    out = capsys.readouterr().out
    assert "requires --pause > 0" in out and "server profile" in out


def test_bench_same_server_says_so_when_a_profile_is_described():
    """The list is 'workers only' because nothing else is allowed to differ -- not
    because differences are hidden. A described AFTER profile contradicts
    --same-server and must be called out, and a differing host too."""
    a = _args("--same-server", "--after-profile", "restarted with q8_0 KV")
    changes = bench.describe_changed_variables(a, "http://h", "http://h", 1, 2)
    assert changes[0] == "workers (concurrency): 1 -> 2"
    assert len(changes) == 2
    assert changes[1].startswith("!!") and "restarted with q8_0 KV" in changes[1]
    # a differing host (unreachable via main(), which rejects it) is likewise named
    a2 = _args("--same-server")
    changes2 = bench.describe_changed_variables(a2, "http://a", "http://b", 1, 2)
    assert changes2[0] == "workers (concurrency): 1 -> 2"
    assert len(changes2) == 2 and changes2[1].startswith("!!") and "http://b" in changes2[1]
    # and equal workers are reported honestly rather than as a change
    assert bench.describe_changed_variables(_args("--same-server"), "http://h", "http://h", 2, 2) == [
        "workers (concurrency): unchanged (2)"]
    # the default (non-same-server) list is untouched: still names the server profile
    assert any(c.startswith("server profile:") for c in
               bench.describe_changed_variables(_args(), "http://a", "http://b", 1, 6))


def test_bench_same_server_live_skips_restart_and_repreflight(tmp_path, monkeypatch, capsys):
    """Live run against one unchanged process: one preflight, no restart message, no
    pause, no post-pause re-preflight, workers-only report, same_server in the JSON."""
    monkeypatch.chdir(tmp_path)
    import requests
    calls = {"n": 0}

    def fake_get(url, **kw):
        calls["n"] += 1
        return type("R", (), {"status_code": 200, "json": lambda self: {"data": [{"id": "auto-model"}]}})()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(bench.time, "sleep", lambda s: pytest.fail(f"no restart, but slept {s}s"))
    phases = {
        "before": {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1, "wall_s": 60.0,
                   "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                   "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
                   "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0},
        "after": {"phase": "after", "host": "http://h", "workers": 2, "n_warmup": 1, "wall_s": 35.0,
                  "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                  "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 205.71,
                  "tokens_per_s": 57.14, "mean_trial_s": 34.0, "median_trial_s": 34.0},
    }
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: phases[phase])
    assert bench.main(["--host", "http://h", "--same-server", "--workers", "2", "--n", "2"]) == 0
    out = capsys.readouterr().out
    assert calls["n"] == 2, ("one preflight for BEFORE, one identity re-check before AFTER: "
                             "same process is an intent, not a measurement")
    assert "restart the server now" not in out and "serve_profile.sh" not in out
    assert "[BEFORE] http://h  workers=1  warmup=1  (same server, unchanged (--same-server))" in out
    assert "[AFTER] http://h  workers=2  warmup=1  (same server, unchanged (--same-server))" in out
    assert "serial server" not in out and "profile server" not in out
    assert "workers (concurrency): 1 -> 2" in out and "server profile" not in out
    reports = list((tmp_path / "runs" / "_bench").glob("bench_throughput_*.json"))
    assert len(reports) == 1
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["same_server"] is True
    assert doc["changed_variables"] == ["workers (concurrency): 1 -> 2"]
    assert doc["before_model"] == doc["after_model"] == "auto-model", "same process, same model"
    assert doc["before"]["workers"] == 1 and doc["after"]["workers"] == 2


def test_bench_same_server_aborts_when_the_model_changes_between_phases(tmp_path, monkeypatch, capsys):
    """Nothing restarts by intent, but a supervisor can still swap the served model
    while BEFORE runs. The identity is re-resolved before AFTER, and a mismatch
    refuses the comparison instead of reporting a ratio across two models."""
    monkeypatch.chdir(tmp_path)
    import requests
    seen = {"n": 0}

    def fake_get(url, **kw):
        seen["n"] += 1
        model = "auto-model" if seen["n"] == 1 else "swapped-model"
        return type("R", (), {"status_code": 200,
                              "json": lambda self, m=model: {"data": [{"id": m}]}})()

    monkeypatch.setattr(requests, "get", fake_get)
    before = {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1, "wall_s": 60.0,
              "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
              "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
              "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0}
    ran = []

    def fake_run_phase(phase, *a):
        ran.append(phase)
        return dict(before, phase=phase)

    monkeypatch.setattr(bench, "run_phase", fake_run_phase)

    rc = bench.main(["--host", "http://h", "--same-server", "--workers", "2", "--n", "2"])
    out = capsys.readouterr().out

    assert rc == 2, "a model swap must not exit 0"
    assert ran == ["before"], "the AFTER phase must not run against a different model"
    assert "server model changed between phases" in out
    reports = list((tmp_path / "runs" / "_bench").glob("bench_throughput_*.json"))
    assert len(reports) == 1
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["aborted"].startswith("server model changed between phases")
    assert doc["before_model"] == "auto-model" and doc["after_model"] == "swapped-model"
    assert doc["after"] is None and doc["ratios"] is None


def test_bench_same_server_refuses_when_the_server_advertises_no_model(tmp_path, monkeypatch, capsys):
    """Empty /v1/models + --model would resolve both phases to the requested string,
    so the identity comparison would pass by construction while printing "verified".
    An unverifiable identity must be refused, not assumed."""
    monkeypatch.chdir(tmp_path)
    import requests

    def fake_get(url, **kw):
        return type("R", (), {"status_code": 200, "json": lambda self: {"data": []}})()

    monkeypatch.setattr(requests, "get", fake_get)
    ran = []
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: ran.append(phase))

    rc = None
    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://h", "--same-server", "--model", "claimed-model",
                    "--workers", "2", "--n", "2"])
    rc = exc.value.code
    out = capsys.readouterr().out

    assert rc not in (0, None), "an unverifiable identity must not exit 0"
    assert ran == [], "no trial may run when the served model cannot be identified"
    assert "verified before AFTER phase" not in out
    assert "advertises no model" in str(exc.value) and "--model is not evidence" in str(exc.value)


def test_bench_same_server_aborts_when_the_after_phase_loses_its_model(tmp_path, monkeypatch, capsys):
    """BEFORE advertises a model, the AFTER re-check finds none: the phase identity
    cannot be compared, so the AFTER phase must not run and the report must say why."""
    monkeypatch.chdir(tmp_path)
    import requests
    seen = {"n": 0}

    def fake_get(url, **kw):
        seen["n"] += 1
        data = [{"id": "auto-model"}] if seen["n"] == 1 else []
        return type("R", (), {"status_code": 200, "json": lambda self, d=data: {"data": d}})()

    monkeypatch.setattr(requests, "get", fake_get)
    before = {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1, "wall_s": 60.0,
              "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
              "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
              "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0}
    ran = []
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: (ran.append(phase), dict(before))[1])

    rc = bench.main(["--host", "http://h", "--same-server", "--workers", "2", "--n", "2"])
    out = capsys.readouterr().out

    assert rc == 2
    assert ran == ["before"], "the AFTER phase must not run on an unverifiable identity"
    assert "verified before AFTER phase" not in out
    reports = list((tmp_path / "runs" / "_bench").glob("bench_throughput_*.json"))
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["aborted"].startswith("cannot verify server identity")
    assert doc["after_model"] is None


def test_bench_pause_path_also_requires_an_advertised_model(tmp_path, monkeypatch, capsys):
    """The restart path resolved the AFTER model the same permissive way, so an empty
    /v1/models plus --model passed vacuously there too. It must refuse as well."""
    monkeypatch.chdir(tmp_path)
    import requests
    seen = {"n": 0}

    def fake_get(url, **kw):
        seen["n"] += 1
        data = [{"id": "auto-model"}] if seen["n"] == 1 else []
        return type("R", (), {"status_code": 200, "json": lambda self, d=data: {"data": d}})()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    before = {"phase": "before", "host": "http://h", "workers": 1, "n_warmup": 1, "wall_s": 60.0,
              "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
              "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
              "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0}
    ran = []
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: (ran.append(phase), dict(before))[1])

    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://h", "--model", "claimed-model", "--pause", "1",
                    "--workers", "2", "--n", "2"])

    assert exc.value.code not in (0, None)
    assert ran == ["before"], "AFTER must not run when its model cannot be identified"
    assert "advertises no model" in str(exc.value)
