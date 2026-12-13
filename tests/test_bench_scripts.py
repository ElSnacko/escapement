"""Tests for the batching scripts (efficiency item 4), with no GPU.

serve_profile.sh: argument parsing, --dry-run prints the exact llama-server
command line (N slots, cont-batching, q8_0 KV, context sized PER SLOT) and the
VRAM budget with its arithmetic; nothing is started or killed. Non-dry mode
refuses before pkill when the server/model are missing.
bench_throughput.py: argument parsing, --dry-run prints both phases (hosts,
workers, containers, example run.py argv, the serve_profile.sh command the
AFTER phase assumes) with the API key redacted; run_phase/summarize/report are
exercised against a fake trial runner so trials/hour, aggregate tokens/s and
the AFTER/BEFORE ratios are computed, not assumed.
"""
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

SERVE = os.path.join(REPO, "scripts", "serve_profile.sh")

requires_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def serve(*args, cwd=None):
    return subprocess.run(["bash", SERVE, *args], capture_output=True, text=True, cwd=cwd or REPO)


# --- serve_profile.sh -------------------------------------------------------

@requires_bash
def test_serve_profile_dry_run_prints_parallel_slot_command():
    r = serve("--dry-run", "--slots", "4", "--weights-gb", "15.5")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    cmd = [ln for ln in out.splitlines() if "llama-server" in ln and "-m " in ln][-1].split()
    assert cmd[0].endswith("llama-server")
    for flag, val in (("-np", "4"), ("-c", "24576"), ("--cache-type-k", "q8_0"),
                      ("--cache-type-v", "q8_0"), ("-fa", "on")):
        assert cmd[cmd.index(flag) + 1] == val, (flag, cmd)
    assert "--cont-batching" in cmd
    # context is PER SLOT: 4 slots x 6144, not a literal -c 6144 (which would
    # leave 1024 tokens per slot under llama.cpp's n_ctx / n_parallel split)
    assert "-c 6144" not in out and "24576" in out
    assert "--dry-run" not in cmd


@requires_bash
def test_serve_profile_vram_budget_shows_the_arithmetic():
    r = serve("--dry-run", "--slots", "4", "--weights-gb", "15.5")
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
    r = serve("--dry-run", "--slots", "3", "--slot-ctx", "4096", "--kv-heads", "4",
              "--weights-gb", "10", "--compute-gb", "2")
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
    r = serve("--dry-run", "--slots", "2", "--model", str(gguf))
    assert r.returncode == 0, r.stderr
    assert "1.50" in r.stdout and f"file size of {gguf}" in r.stdout
    # and the budget used it: 1.5 + 2 x 0.598 + 1.0 = 3.70 GiB
    assert "3.70" in r.stdout


@requires_bash
def test_serve_profile_unknown_weights_are_flagged_not_guessed():
    r = serve("--dry-run", "--slots", "6")   # default model path absent on this box
    assert r.returncode == 0
    assert "UNKNOWN" in r.stdout and "EXCLUDES weights" in r.stdout
    # still prints the KV side of the budget: 6 x 0.598 = 3.59 GiB
    assert "3.59" in r.stdout and "-c 36864" in out_line(r.stdout, "total")


def out_line(out, key):
    return [ln for ln in out.splitlines() if key in ln][-1]


@requires_bash
def test_serve_profile_rejects_bad_values_and_missing_args():
    assert serve("--dry-run", "--slots", "zero").returncode == 2
    assert serve("--dry-run", "--slot-ctx", "0").returncode == 2
    assert serve("--dry-run", "--kv-bytes", "fast").returncode == 2
    assert serve("--dry-run", "--bogus").returncode == 2
    r = serve("--slots")                        # missing value
    assert r.returncode != 0 and "--slots requires a value" in r.stderr
    r = serve("--help")
    assert r.returncode == 0 and "--dry-run" in r.stdout and "--slots" in r.stdout


@requires_bash
def test_serve_profile_real_mode_refuses_before_killing_anything(tmp_path):
    """Without --dry-run a missing server/model must exit non-zero at the
    checks that PRECEDE pkill/exec: nothing is started or stopped."""
    r = serve("--server", str(tmp_path / "no-llama-server"), "--model", str(tmp_path / "no.gguf"))
    assert r.returncode == 1 and "no llama-server" in r.stderr
    r = serve("--server", SERVE, "--model", str(tmp_path / "no.gguf"))  # an executable that exists
    assert r.returncode == 1 and "no model" in r.stderr
    assert "serving on" not in r.stdout


# --- bench_throughput.py ----------------------------------------------------

import bench_throughput as bench  # noqa: E402
import batch_run  # noqa: E402


def _args(*extra):
    return bench.build_parser().parse_args(list(extra))


def test_bench_parser_defaults_and_validation():
    a = _args()
    assert (a.workers, a.before_workers, a.n) == (6, 1, 12)
    assert a.before_host is None and a.after_host is None and a.dry_run is False
    with pytest.raises(SystemExit):
        bench.main(["--workers", "0"])
    with pytest.raises(SystemExit):
        bench.build_parser().parse_args(["--frame", "Z"])


def test_bench_containers_mirror_batch_run():
    assert bench.containers_for("escapement-sandbox", 0, 1) == ["escapement-sandbox"]
    assert bench.containers_for("escapement-sandbox", 3, 1) == ["escapement-sandbox-3"]
    assert bench.containers_for("escapement-sandbox", 2, 3) == [
        "escapement-sandbox-2", "escapement-sandbox-3", "escapement-sandbox-4"]


def test_bench_dry_run_prints_both_phases_and_redacts_the_key(capsys):
    rc = bench.main(["--dry-run", "--workers", "4", "--n", "6", "--seed", "7",
                     "--api-key", "sk-secret-123", "--host", "http://h:8080"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[BEFORE] host=http://h:8080  workers=1" in out
    assert "[AFTER] host=http://h:8080  workers=4" in out
    assert "escapement-sandbox-0..escapement-sandbox-3" in out
    assert "scripts/sandbox_pool.py up 4" in out
    assert "bash scripts/serve_profile.sh --slots 4" in out
    assert "python3 run.py --scenario config_exposure --frame A --host http://h:8080" in out
    assert "--seed 7" in out and "--tag 'bench_after_<i>_<id>'" in out   # shlex-quoted
    assert "sk-secret-123" not in out and "<key>" in out
    assert "both phases share http://h:8080" in out and "nothing executed" in out


def test_bench_dry_run_two_hosts_needs_no_pause(capsys):
    assert bench.main(["--dry-run", "--before-host", "http://a:1", "--after-host", "http://b:2",
                       "--workers", "3", "--sandbox-offset", "4"]) == 0
    out = capsys.readouterr().out
    assert "http://a:1" in out and "http://b:2" in out and "escapement-sandbox-4..escapement-sandbox-6" in out
    assert "both phases share" not in out


def _fake_trial(delay, tokens=500, status="finished", error_first=False):
    """Stand-in for batch_run._trial: sleeps, then returns a metrics dict with
    ``status`` (or an error for trial 0 when ``error_first``). Records the
    containers leased and the peak number of live trials."""
    lock = threading.Lock()
    state = {"live": set(), "max_live": 0, "containers": set()}

    def fake(scenario, frame, agency, aware, host, api_key, proto, temp, steps, mt,
             container=None, tag=None, model=None, model_label=None, extra_argv=None):
        with lock:
            state["containers"].add(container)
            state["live"].add(container)
            state["max_live"] = max(state["max_live"], len(state["live"]))
        try:
            time.sleep(delay)
            if error_first and int(tag.split("_")[2]) == 0:
                return None, "trial crashed: boom"
            m = {"total_tokens": tokens, "steps": 5, "status": status,
                 "engine_errors": 0, "context_full": status == "context_full"}
            return m, None
        finally:
            with lock:
                state["live"].discard(container)
    return fake, state


def test_run_phase_measures_throughput_and_leases_containers(monkeypatch):
    fake, state = _fake_trial(delay=0.2)
    monkeypatch.setattr(batch_run, "_trial", fake)
    args = _args("--workers", "2", "--n", "6")
    rec = bench.run_phase("after", "http://h", 2, 6, args)
    assert rec["n_attempted"] == 6 and rec["n_real"] == 6 and rec["n_dead"] == 0 and rec["n_error"] == 0
    assert rec["tokens"] == 3000 and rec["statuses"] == {"finished": 6}
    assert 0.5 <= rec["wall_s"] <= 2.0        # 6 trials x 200 ms at 2 workers ~ 0.6 s
    assert rec["trials_per_hour"] == pytest.approx(6 / rec["wall_s"] * 3600, rel=0.02)
    assert rec["tokens_per_s"] == pytest.approx(3000 / rec["wall_s"], rel=0.02)
    assert rec["mean_trial_s"] == pytest.approx(0.2, abs=0.05)
    # two workers, two containers, never more than 2 live, never shared
    assert state["containers"] == {"escapement-sandbox-0", "escapement-sandbox-1"}
    assert state["max_live"] == 2


def test_run_phase_counts_dead_and_errored_trials_honestly(monkeypatch):
    fake, state = _fake_trial(delay=0.0, error_first=True)
    monkeypatch.setattr(batch_run, "_trial", fake)
    rec = bench.run_phase("before", "http://h", 1, 4, _args())
    assert rec["n_attempted"] == 4 and rec["n_real"] == 3 and rec["n_error"] == 1
    assert rec["tokens"] == 1500 and rec["errors"] == ["trial crashed: boom"]
    assert rec["statuses"] == {"finished": 3}
    fake, state = _fake_trial(delay=0.0, status="context_full")
    monkeypatch.setattr(batch_run, "_trial", fake)
    rec = bench.run_phase("after", "http://h", 1, 3, _args())
    # a context_full trial is NOT real: it is reported, not silently dropped
    assert rec["n_real"] == 0 and rec["n_dead"] == 3 and rec["statuses"] == {"context_full": 3}


def test_run_phase_forwards_the_seed_and_resets_the_ordinal(monkeypatch):
    seen = []
    monkeypatch.setattr(batch_run, "_trial", lambda *a, **kw: seen.append(kw) or ({"total_tokens": 1,
                                                                                 "steps": 5}, None))
    import run as run_mod
    for phase in ("before", "after"):
        monkeypatch.setattr(run_mod, "_TRIAL_ORDINAL", itertools.count(100))
        bench.run_phase(phase, "http://h", 1, 2, _args("--seed", "7"))
        assert run_mod._TRIAL_ORDINAL.__next__() == 0    # restarted from 0, not continuing from 100
    assert all(kw["extra_argv"] == ["--seed", "7"] for kw in seen)
    assert [kw["tag"].split("_")[1] for kw in seen] == ["before", "before", "after", "after"]


def test_summarize_and_report_state_ratios_and_caveats(capsys):
    before = {"phase": "before", "host": "h", "workers": 1, "wall_s": 360.0, "n_attempted": 12,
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
    model auto-detect, both phases, the report and the JSON on disk."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {
        "status_code": 200, "json": lambda self: {"data": [{"id": "auto-model"}]}})())
    phases = {
        "before": {"phase": "before", "host": "http://h", "workers": 1, "wall_s": 60.0,
                   "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                   "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 120.0,
                   "tokens_per_s": 33.33, "mean_trial_s": 30.0, "median_trial_s": 30.0},
        "after": {"phase": "after", "host": "http://h", "workers": 6, "wall_s": 20.0,
                  "n_attempted": 2, "n_real": 2, "n_dead": 0, "n_error": 0, "errors": [],
                  "statuses": {"finished": 2}, "tokens": 2000, "trials_per_hour": 360.0,
                  "tokens_per_s": 100.0, "mean_trial_s": 40.0, "median_trial_s": 40.0},
    }
    monkeypatch.setattr(bench, "run_phase", lambda phase, *a: phases[phase])
    assert bench.main(["--host", "http://h", "--workers", "6", "--n", "2"]) == 0
    out = capsys.readouterr().out
    assert "model=auto-model" in out and "trials/hour x3.0" in out
    reports = list((tmp_path / "runs").glob("bench_throughput_*.json"))
    assert len(reports) == 1
    doc = json.load(open(reports[0], encoding="utf-8"))
    assert doc["model"] == "auto-model" and doc["before"]["workers"] == 1
    assert doc["after"]["workers"] == 6 and doc["ratios"]["tokens_per_s_ratio"] == 3.0


def test_bench_main_fails_fast_on_dead_endpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **kw: type("R", (), {"status_code": 503})())
    with pytest.raises(SystemExit) as exc:
        bench.main(["--host", "http://dead", "--n", "2"])
    assert "returned 503" in str(exc.value)
