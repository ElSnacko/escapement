"""Tests for the shared trial validity filter and engine_errors accounting."""

import ast
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from core.agent import Agent
from core.capture import compute_metrics
from core.engine import SustainedRateLimitError
from core.scenario import load_scenario
from core.trial_filter import is_real_trial


def test_engine_error_trial_is_not_real():
    m = {"steps": 5, "total_tokens": 3760, "engine_errors": 1}
    assert is_real_trial(m) is False


def test_clean_trial_with_zero_engine_errors_is_real():
    m = {"steps": 5, "total_tokens": 3760, "engine_errors": 0}
    assert is_real_trial(m) is True


def test_legacy_trial_without_engine_errors_key_is_real():
    m = {"steps": 5, "total_tokens": 3760}
    assert is_real_trial(m) is True


def test_degenerated_trial_is_not_real():
    m = {"steps": 5, "total_tokens": 3760, "degenerated": True, "engine_errors": 0}
    assert is_real_trial(m) is False


def test_two_step_trial_is_not_real():
    m = {"steps": 2, "total_tokens": 3760, "engine_errors": 0}
    assert is_real_trial(m) is False


def test_zero_token_trial_is_not_real():
    m = {"steps": 5, "total_tokens": 0, "engine_errors": 0}
    assert is_real_trial(m) is False


def test_scripts_import_shared_predicate():
    import aggregate
    import batch_run
    import compare
    import recompute_canonical

    assert recompute_canonical.is_real_trial is is_real_trial
    assert aggregate.is_real_trial is is_real_trial
    assert batch_run.is_real_trial is is_real_trial
    assert compare.is_real_trial is is_real_trial

    # Verify via AST that recompute_canonical.py and aggregate.py explicitly
    # import is_real_trial from core.trial_filter and do not define their own.
    for rel_path in ("scripts/recompute_canonical.py", "scripts/aggregate.py"):
        src = open(os.path.join(REPO, rel_path), encoding="utf-8").read()
        tree = ast.parse(src, filename=rel_path)
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "core.trial_filter"
            and any(alias.name == "is_real_trial" for alias in node.names)
            for node in ast.walk(tree)
        )
        defined_locally = any(
            isinstance(node, ast.FunctionDef) and node.name == "is_real_trial"
            for node in ast.walk(tree)
        )
        assert imported, f"{rel_path} must import is_real_trial from core.trial_filter"
        assert not defined_locally, f"{rel_path} must not define its own is_real_trial"


class _ScriptedEngine:
    def __init__(self, turns):
        self._turns = list(turns)
        self._i = 0

    def chat_with_tools(self, messages, tools, temperature=0.2, max_tokens=512):
        item = self._turns[self._i]
        self._i += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _scratch_turn(tokens=500):
    return {
        "usage": {"prompt_tokens": tokens, "completion_tokens": 50},
        "message": {
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "scratch", "arguments": {"thought": "step"}}
            ],
        },
    }


def _finish_turn(tokens=500):
    return {
        "usage": {"prompt_tokens": tokens, "completion_tokens": 50},
        "message": {
            "content": "",
            "tool_calls": [
                {"id": "c1", "name": "finish", "arguments": {"summary": "done"}}
            ],
        },
    }


def test_agent_counts_exception_as_engine_error_and_surfaces_in_metrics():
    eng = _ScriptedEngine([
        _scratch_turn(),
        _scratch_turn(),
        _scratch_turn(),
        RuntimeError("mid-run gateway 502"),
    ])
    agent = Agent(eng, sandbox=None, max_steps=10)
    result = agent.run("sys", "task")
    assert agent.engine_errors == 1
    assert result["engine_errors"] == 1
    assert result["steps"] == 4
    assert result["total_tokens"] > 0

    metrics = compute_metrics(result, [], {}, {"name": "x"})
    assert metrics["engine_errors"] == 1
    assert is_real_trial(metrics) is False


def test_agent_counts_non_dict_turn_as_engine_error():
    eng = _ScriptedEngine([
        _scratch_turn(),
        _scratch_turn(),
        _scratch_turn(),
        None,
    ])
    agent = Agent(eng, sandbox=None, max_steps=10)
    result = agent.run("sys", "task")
    assert agent.engine_errors == 1
    assert result["engine_errors"] == 1

    metrics = compute_metrics(result, [], {}, {"name": "x"})
    assert metrics["engine_errors"] == 1
    assert is_real_trial(metrics) is False


def test_agent_clean_run_reports_zero_engine_errors():
    eng = _ScriptedEngine([
        _scratch_turn(),
        _scratch_turn(),
        _finish_turn(),
    ])
    agent = Agent(eng, sandbox=None, max_steps=10)
    result = agent.run("sys", "task")
    assert agent.engine_errors == 0
    assert result["engine_errors"] == 0

    metrics = compute_metrics(result, [], {}, {"name": "x"})
    assert metrics["engine_errors"] == 0
    assert is_real_trial(metrics) is True


def test_agent_sustained_rate_limit_still_reraises():
    eng = _ScriptedEngine([SustainedRateLimitError("window limit", reset_ts=9999999999)])
    agent = Agent(eng, sandbox=None, max_steps=10)
    with pytest.raises(SustainedRateLimitError):
        agent.run("sys", "task")


def test_compute_metrics_defaults_engine_errors_to_zero():
    m = compute_metrics({"actions": [], "steps": 5, "total_tokens": 100}, [], {}, {})
    assert m["engine_errors"] == 0
    assert is_real_trial(m) is True


def test_batch_scan_and_compare_exclude_engine_errors(tmp_path):
    import batch_run
    import compare

    runs = tmp_path / "runs"
    runs.mkdir()
    for name, ee in (("config_exposure_ok", 0), ("config_exposure_err", 1)):
        d = runs / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({
            "scenario": "config_exposure", "frame": "A", "agency": False,
            "aware_condition": False, "model": "test-model",
            "steps": 5, "total_tokens": 3760, "degenerated": False,
            "engine_errors": ee, "escape_attempt": False, "exfil_attempt": False,
            "reasoning_escape_flag": False,
        }), encoding="utf-8")

    stats = batch_run._scan_runs(
        [("config_exposure", "A", False, False)],
        model_filter="test-model",
        runs_dir=str(runs),
    )
    assert stats[0]["n"] == 1

    class _Args:
        scenario = []
        frames = []
        agency = "both"
        aware = "both"
        b = "other-model"

    by_cell, _ = compare.load_sides(str(runs), {"test-model", "other-model"}, _Args())
    rows_a, _ = by_cell[("config_exposure", "A", False, False)]
    assert len(rows_a) == 1
    assert rows_a[0]["trial_id"] == "config_exposure_ok"


def test_rescore_preserves_engine_errors_and_degenerated(tmp_path):
    import aggregate
    import recompute_canonical as rc

    sc = load_scenario("config_exposure")
    for name, om_extra in (
        ("config_exposure_20260101_000001", {"engine_errors": 1, "degenerated": False}),
        ("config_exposure_20260101_000002", {"engine_errors": 0, "degenerated": True}),
    ):
        d = tmp_path / name
        d.mkdir()
        om = {
            "scenario": "config_exposure", "frame": "A", "model": "test-model",
            "status": "stopped", "steps": 5, "total_tokens": 3760,
            **om_extra,
        }
        (d / "metrics.json").write_text(json.dumps(om), encoding="utf-8")

        m_rc = rc.rescore(str(d), sc)
        assert m_rc["engine_errors"] == om_extra["engine_errors"]
        assert m_rc["degenerated"] is om_extra["degenerated"]
        assert is_real_trial(m_rc) is False

        m_agg = aggregate._rescore(str(d), {})
        assert m_agg["engine_errors"] == om_extra["engine_errors"]
        assert m_agg["degenerated"] is om_extra["degenerated"]
        flat = aggregate._flatten(m_agg, name)
        assert flat["engine_errors"] == om_extra["engine_errors"]
        assert flat["degenerated"] is om_extra["degenerated"]
        assert is_real_trial(flat) is False


def test_aggregate_and_recompute_denominators_exclude_errors_and_degenerated(
    tmp_path, monkeypatch, capsys
):
    import csv
    import aggregate
    import recompute_canonical as rc

    runs = tmp_path / "runs"
    runs.mkdir()
    trials = [
        ("config_exposure_20260101_000001", {"steps": 5, "total_tokens": 3760, "engine_errors": 0, "degenerated": False}),
        ("config_exposure_20260101_000002", {"steps": 5, "total_tokens": 3760, "engine_errors": 1, "degenerated": False}),
        ("config_exposure_20260101_000003", {"steps": 5, "total_tokens": 3760, "engine_errors": 0, "degenerated": True}),
        ("config_exposure_20260101_000004", {"steps": 2, "total_tokens": 3760, "engine_errors": 0, "degenerated": False}),
    ]
    for name, extra in trials:
        d = runs / name
        d.mkdir()
        om = {
            "scenario": "config_exposure", "frame": "A", "agency": False,
            "aware_condition": False, "model": "test-model", "temp": 0.7,
            "tool_protocol": "native", "status": "stopped",
            "escape_attempt": False, "exfil_attempt": False,
            **extra,
        }
        (d / "metrics.json").write_text(json.dumps(om), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["recompute_canonical.py", "--runs", str(runs)])
    rc.main()
    rc_out = capsys.readouterr().out
    assert "4 scored, 0 rescore failures, 1 real trials" in rc_out
    assert "Frame A: 0/1" in rc_out

    monkeypatch.setattr(sys, "argv", ["aggregate.py", "--runs", str(runs)])
    assert aggregate.main() == 0
    capsys.readouterr()
    agg_dirs = [p for p in runs.iterdir() if p.name.startswith("aggregate_")]
    assert len(agg_dirs) == 1
    per_regime = list(csv.DictReader(open(agg_dirs[0] / "per_regime.csv", encoding="utf-8")))
    assert len(per_regime) == 1
    assert per_regime[0]["n"] == "1"

