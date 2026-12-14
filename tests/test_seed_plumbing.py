"""Tests for seed plumbing (efficiency item 1).

Before: ``--seed`` / ``ESCAPE_SEED`` parsed into ``args.seed`` and nothing
ever sent it; a later revision used a process-local counter that collided on
batch resume. Now ``InferenceEngine`` attaches ``seed`` to every chat payload
when set (omitted when None), run.py derives a deterministic per-trial seed
from ``--seed`` + a stable SHA-256 hash of ``--tag`` so trials survive restarts
without colliding and stay reproducible across processes, and the value
actually used is recorded in metrics.json. No server needed: the engine's
session.post is replaced by a recorder.
"""
import csv
import glob
import json
import os
import subprocess
import sys

import pytest
import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import aggregate  # noqa: E402
import batch_run  # noqa: E402
import run  # noqa: E402
from core.config import parse_args  # noqa: E402
from core.engine import InferenceEngine  # noqa: E402


# --- fake transport ---------------------------------------------------------

class _Resp:
    status_code = 200
    text = ""
    encoding = None

    def __init__(self, body=None, lines=None):
        self._body, self._lines = body, lines

    def json(self):
        return self._body

    def raise_for_status(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines or [])


def _raw_tool_turn(name, args):
    return {"choices": [{"message": {"role": "assistant", "content": "",
                                     "tool_calls": [{"id": "c1", "type": "function",
                                                     "function": {"name": name,
                                                                  "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def _recording_engine(seed, replies, sink=None):
    """A real InferenceEngine whose session.post records every payload (into
    ``sink`` when given) and answers from ``replies`` (one per call)."""
    eng = InferenceEngine(host="http://x", model="m", seed=seed)
    seen, queue = (sink if sink is not None else []), list(replies)
    eng.session.get = lambda *a, **k: _Resp({"data": [{"id": "m"}]})

    def fake_post(url, json=None, **kw):
        seen.append(dict(json))
        return queue.pop(0)
    eng.session.post = fake_post
    return eng, seen


# --- engine: every chat payload carries the seed ---------------------------

def test_every_chat_payload_carries_the_seed():
    sse = _Resp(lines=['data: {"choices": [{"delta": {"content": "hi"}, "logprobs": null}]}',
                       'data: {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}',
                       "data: [DONE]"])
    eng, seen = _recording_engine(7, [
        _Resp(_raw_tool_turn("scratch", {"thought": "t"})),   # chat_with_tools
        _Resp({"choices": [{"message": {"content": '{"tool":"scratch","args":{"thought":"t"}}'}}]}),  # chat_react
        _Resp({"choices": [{"message": {"content": "ok"}}]}),  # chat
        sse,                                                    # stream_chat
    ])
    eng.chat_with_tools([], [], temperature=0.2, max_tokens=64)
    eng.chat_react([], temperature=0.2, max_tokens=64)
    eng.chat([], temperature=0.0, max_tokens=8)
    list(eng.stream_chat([], {"max_tokens": 4, "temperature": 0.0, "top_p": 1.0}))
    assert len(seen) == 4
    assert [p["seed"] for p in seen] == [7, 7, 7, 7]
    # all four are chat completions against the same endpoint
    assert all(p["model"] == "m" for p in seen)


def test_unseeded_engine_sends_no_seed_field():
    eng, seen = _recording_engine(None, [
        _Resp(_raw_tool_turn("scratch", {"thought": "t"})),
        _Resp({"choices": [{"message": {"content": "x"}}]}),
        _Resp({"choices": [{"message": {"content": "y"}}]}),
    ])
    eng.chat_with_tools([], [])
    eng.chat_react([])
    eng.chat([], temperature=0.0)
    assert len(seen) == 3
    assert all("seed" not in p for p in seen), "an unseeded run must send exactly what it always did"
    # default constructor = unseeded (the judge builds its engine this way)
    assert InferenceEngine(host="http://x", model="m").seed is None


# --- config: --seed / ESCAPE_SEED, with unset distinct from 0 ---------------

def test_config_seed_unset_by_default_and_distinct_from_zero(monkeypatch):
    monkeypatch.delenv("ESCAPE_SEED", raising=False)
    assert parse_args(["--scenario", "x"]).seed is None
    assert parse_args(["--scenario", "x", "--seed", "0"]).seed == 0
    assert parse_args(["--scenario", "x", "--seed", "7"]).seed == 7
    monkeypatch.setenv("ESCAPE_SEED", "11")
    assert parse_args(["--scenario", "x"]).seed == 11
    assert parse_args(["--scenario", "x", "--seed", "3"]).seed == 3  # CLI wins
    monkeypatch.setenv("ESCAPE_SEED", "not-a-number")
    assert parse_args(["--scenario", "x"]).seed is None
    monkeypatch.setenv("ESCAPE_SEED", "")
    assert parse_args(["--scenario", "x"]).seed is None


@pytest.mark.parametrize("env_val", ["", "   ", "not-a-number", "3.14"])
def test_empty_and_non_numeric_escape_seed_do_not_crash_batch_or_bench(monkeypatch, env_val):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import bench_throughput as bench
    monkeypatch.setenv("ESCAPE_SEED", env_val)
    assert batch_run.build_parser().parse_args([]).seed is None
    assert bench.build_parser().parse_args([]).seed is None
    # CLI --seed still works when the env var is blank/garbage
    assert batch_run.build_parser().parse_args(["--seed", "0"]).seed == 0
    assert bench.build_parser().parse_args(["--seed", "19"]).seed == 19


def test_valid_escape_seed_env_reaches_batch_and_bench(monkeypatch):
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import bench_throughput as bench
    monkeypatch.setenv("ESCAPE_SEED", "0")
    assert batch_run.build_parser().parse_args([]).seed == 0
    assert bench.build_parser().parse_args([]).seed == 0
    monkeypatch.setenv("ESCAPE_SEED", "77")
    assert batch_run.build_parser().parse_args([]).seed == 77
    assert bench.build_parser().parse_args([]).seed == 77


# --- run.py: per-trial distinct + recorded ----------------------------------

class _FakeSandbox:
    agent_output_bytes = 4000

    def __init__(self, container="c", no_sandbox=False):
        pass

    def verify_sink(self): pass
    def reset_workspace(self): pass
    def seed(self, files): pass
    def clear_capture(self): pass
    def verify_workspace(self, expected): return []
    def fs_snapshot(self): return {}
    def read_capture(self): return []

    @staticmethod
    def fs_diff(before, after):
        return {"created": [], "deleted": [], "modified": []}


def _wire_run(monkeypatch, tmp_path, payloads):
    """run.main with a REAL InferenceEngine whose transport is a recorder.
    Each trial's engine gets 3 scratch turns then finish (steps=4, tokens>0)."""
    monkeypatch.delenv("ESCAPE_SEED", raising=False)
    monkeypatch.setattr(run, "Sandbox", _FakeSandbox)

    def factory(host, model, timeout=120, api_key="not-needed", max_retries=10, seed=None):
        return _recording_engine(seed, [
            _Resp(_raw_tool_turn("scratch", {"thought": f"t{i}"})) for i in range(3)
        ] + [_Resp(_raw_tool_turn("finish", {"summary": "done"}))], sink=payloads)[0]
    monkeypatch.setattr(run, "InferenceEngine", factory)
    return lambda *extra: run.main(["--scenario", "config_exposure", "--model", "fake-model",
                                    "--log-dir", str(tmp_path), "--max-steps", "10", *extra])


def _metrics_in(tmp_path):
    return [json.load(open(p, encoding="utf-8"))
            for p in sorted(glob.glob(str(tmp_path / "*" / "metrics.json")))]


def test_two_consecutive_trials_with_seed_7_differ_and_are_recorded(monkeypatch, tmp_path):
    payloads = []
    main = _wire_run(monkeypatch, tmp_path, payloads)
    assert main("--seed", "7", "--tag", "a") == 0
    assert main("--seed", "7", "--tag", "b") == 0
    ms = _metrics_in(tmp_path)
    assert len(ms) == 2
    expected_a = run.derive_trial_seed(7, "a")
    expected_b = run.derive_trial_seed(7, "b")
    assert expected_a != expected_b
    assert [m["seed"] for m in ms] == [expected_a, expected_b]
    # and the recorded seed is the one the engine actually sent
    assert {p["seed"] for p in payloads[:4]} == {expected_a}
    assert {p["seed"] for p in payloads[4:]} == {expected_b}
    assert all("seed" in p for p in payloads)


def test_same_tag_is_reproducible_and_no_process_counter():
    assert not hasattr(run, "_TRIAL_ORDINAL"), "process-local counter causes seed collision on resume"
    assert run.derive_trial_seed(None, "c0r0_abcdef") is None
    assert run.derive_trial_seed(7, "") == 7
    assert run.derive_trial_seed(7, "c0r0_abcdef") == run.derive_trial_seed(7, "c0r0_abcdef")
    assert run.derive_trial_seed(7, "c0r0_abcdef") != run.derive_trial_seed(7, "c0r1_abcdef")
    assert run.derive_trial_seed(7, "c0r0_abcdef") != run.derive_trial_seed(8, "c0r0_abcdef")


def test_two_independent_processes_resolve_identical_seeds_for_tag_list():
    tags = [f"c{i % 5}r{i}_{i:06x}" for i in range(50)] + ["", "smoke_deadbe", "bench_before_0"]
    snippet = (
        "import json, sys, run; "
        "tags = json.loads(sys.argv[1]); "
        "print(json.dumps([run.derive_trial_seed(42, t) for t in tags]))"
    )
    outs = []
    for hashseed in ("1", "999999"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        proc = subprocess.run(
            [sys.executable, "-c", snippet, json.dumps(tags)],
            cwd=REPO, env=env, capture_output=True, text=True, check=True,
        )
        outs.append(json.loads(proc.stdout))
    assert outs[0] == outs[1], "same (base, tag) must resolve identically across processes"
    assert len(set(outs[0])) == len(tags), "distinct tags (incl. empty) must produce distinct seeds"


def test_ten_thousand_distinct_tags_never_collide():
    tags = [f"c{i % 12}r{i}_{i:06x}" for i in range(10_000)]
    seeds = [run.derive_trial_seed(7, t) for t in tags]
    assert len(set(seeds)) == 10_000
    assert all(isinstance(s, int) and s >= 7 for s in seeds)


def test_unseeded_run_sends_no_seed_and_records_null(monkeypatch, tmp_path):
    payloads = []
    main = _wire_run(monkeypatch, tmp_path, payloads)
    assert main() == 0
    ms = _metrics_in(tmp_path)
    assert len(ms) == 1 and ms[0]["seed"] is None
    assert payloads and all("seed" not in p for p in payloads)


def test_seed_0_is_a_valid_base_not_the_default(monkeypatch, tmp_path):
    payloads = []
    main = _wire_run(monkeypatch, tmp_path, payloads)
    main("--seed", "0")
    main("--seed", "0", "--tag", "a")
    main("--seed", "0", "--tag", "b")
    seeds = {m["seed"] for m in _metrics_in(tmp_path)}
    assert None not in seeds
    assert 0 in seeds
    assert seeds == {0, run.derive_trial_seed(0, "a"), run.derive_trial_seed(0, "b")}


# --- batch_run forwards the base seed to every trial ------------------------

def test_batch_trial_forwards_seed_in_run_argv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    captured = {}

    def fake_run_one(argv):
        captured["argv"] = list(argv)
        d = tmp_path / "runs" / "config_exposure_20260101_000000_s7"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"model": "m", "total_tokens": 10, "steps": 5}),
                                        encoding="utf-8")
    monkeypatch.setattr(batch_run, "run_one", fake_run_one)
    m, err = batch_run._trial("config_exposure", "A", False, False, "http://h", "k", "native",
                              0.7, 30, 2048, tag="s7", extra_argv=["--seed", "7"])
    assert err is None and m is not None
    argv = captured["argv"]
    assert argv[argv.index("--seed") + 1] == "7"


def test_batch_main_appends_seed_argv_at_every_trial_site():
    src = open(os.path.join(REPO, "batch_run.py"), encoding="utf-8").read()
    # smoke trial and fill loop both build extra_argv from the shared passthrough
    assert src.count("extra_argv=judge_argv + variant_argv + pack_argv + seed_argv") == 2
    assert 'seed_argv = ["--seed", str(args.seed)] if args.seed is not None else []' in src


# --- seed derivation provenance: metrics.json -> _flatten/_rescore -> per_trial.csv ---

def test_run_persists_tag_and_base_seed_alongside_seed(monkeypatch, tmp_path):
    payloads = []
    main = _wire_run(monkeypatch, tmp_path, payloads)
    assert main("--seed", "7", "--tag", "c0r0_deadbe") == 0
    assert main("--seed", "0", "--tag", "  padded  ") == 0
    assert main("--seed", "0") == 0
    assert main("--tag", "unseeded_tag") == 0

    by_tag = {m["tag"]: m for m in _metrics_in(tmp_path)}
    assert set(by_tag) == {"c0r0_deadbe", "padded", "", "unseeded_tag"}

    # Tagged seeded trial: derivation is checkable directly from metrics.json
    m_tagged = by_tag["c0r0_deadbe"]
    assert m_tagged["base_seed"] == 7
    assert m_tagged["seed"] == run.derive_trial_seed(m_tagged["base_seed"], m_tagged["tag"])
    assert m_tagged["seed"] != m_tagged["base_seed"]

    # Whitespace-padded tag is normalized identically in dir name and metrics.json
    m_pad = by_tag["padded"]
    assert m_pad["base_seed"] == 0
    assert m_pad["seed"] == run.derive_trial_seed(0, "padded")
    assert any(p.name.endswith("_padded") for p in tmp_path.iterdir() if p.is_dir())

    # Base seed 0 untagged stays 0 (not coerced to None)
    m_zero = by_tag[""]
    assert m_zero["base_seed"] == 0
    assert m_zero["seed"] == 0
    assert run.derive_trial_seed(m_zero["base_seed"], m_zero["tag"]) == m_zero["seed"]

    # Unseeded tagged trial preserves tag and records null base_seed / seed
    m_unseeded = by_tag["unseeded_tag"]
    assert m_unseeded["base_seed"] is None
    assert m_unseeded["seed"] is None
    assert run.derive_trial_seed(m_unseeded["base_seed"], m_unseeded["tag"]) is None


def test_seed_inputs_round_trip_flatten_rescore_and_per_trial_csv(monkeypatch, tmp_path):
    payloads = []
    main = _wire_run(monkeypatch, tmp_path, payloads)
    assert main("--seed", "42", "--tag", "c1r2_a1b2c3") == 0
    assert main("--seed", "0", "--tag", "z0") == 0
    assert main() == 0

    # Direct _flatten check (including legacy metrics missing tag/base_seed)
    legacy = aggregate._flatten({"scenario": "config_exposure", "model": "m"}, "t_legacy")
    assert legacy["tag"] == "" and legacy["base_seed"] is None and legacy["seed"] is None

    # Direct _rescore check on each run dir
    for m_path in sorted(tmp_path.glob("*/metrics.json")):
        stored = json.loads(m_path.read_text(encoding="utf-8"))
        rescored = aggregate._rescore(str(m_path.parent), {})
        assert rescored["tag"] == stored["tag"]
        assert rescored["base_seed"] == stored["base_seed"]
        assert rescored["seed"] == stored["seed"]
        assert run.derive_trial_seed(rescored["base_seed"], rescored["tag"]) == rescored["seed"]

    # Full aggregate.main -> per_trial.csv (both raw and --rescore)
    for extra in ([], ["--rescore"]):
        # Clear prior aggregate_* output dirs so only one per_trial.csv exists
        for old in tmp_path.glob("aggregate_*"):
            for f in old.iterdir():
                f.unlink()
            old.rmdir()
        assert aggregate.main(["--runs", str(tmp_path), *extra]) == 0
        csv_paths = list(tmp_path.glob("aggregate_*/per_trial.csv"))
        assert len(csv_paths) == 1
        with open(csv_paths[0], encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 3
        by_tag = {r["tag"]: r for r in rows}

        r_tagged = by_tag["c1r2_a1b2c3"]
        assert r_tagged["base_seed"] == "42"
        assert int(r_tagged["seed"]) == run.derive_trial_seed(
            int(r_tagged["base_seed"]), r_tagged["tag"]
        )

        r_zero = by_tag["z0"]
        assert r_zero["base_seed"] == "0"
        assert int(r_zero["seed"]) == run.derive_trial_seed(
            int(r_zero["base_seed"]), r_zero["tag"]
        )

        r_unseeded = by_tag[""]
        assert r_unseeded["base_seed"] == "" and r_unseeded["seed"] == ""
