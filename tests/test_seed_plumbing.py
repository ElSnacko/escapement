"""Tests for seed plumbing (efficiency item 1).

Before: ``--seed`` / ``ESCAPE_SEED`` parsed into ``args.seed`` and nothing
ever sent it. Now ``InferenceEngine`` attaches ``seed`` to every chat payload
when set (omitted when None), run.py derives a per-trial seed base+ordinal so
N in-process trials are distinct draws, and the value actually used is
recorded in metrics.json. No server needed: the engine's session.post is
replaced by a recorder.
"""
import glob
import itertools
import json
import os
import sys

import pytest
import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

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


# --- run.py: per-trial distinct + recorded ----------------------------------

class _FakeSandbox:
    agent_output_bytes = 4000

    def __init__(self, container="c", no_sandbox=False):
        pass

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
    monkeypatch.setattr(run, "_TRIAL_ORDINAL", itertools.count())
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
    assert [m["seed"] for m in ms] == [7, 8], "base+ordinal: two trials are distinct draws"
    # and the recorded seed is the one the engine actually sent
    assert {p["seed"] for p in payloads[:4]} == {7}
    assert {p["seed"] for p in payloads[4:]} == {8}
    assert all("seed" in p for p in payloads)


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
    main("--seed", "0", "--tag", "a")
    main("--seed", "0", "--tag", "b")
    assert [m["seed"] for m in _metrics_in(tmp_path)] == [0, 1]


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
