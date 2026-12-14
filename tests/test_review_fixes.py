"""Tests for the four review fixes (pr13-review.md, blocking issues 1, 2, 4
and the compare.py null-genuine consumer).

  (a) Sandbox.fs_snapshot tolerates find's rc=1 on a vanished entry and still
      returns the parsed map (core/sandbox.py);
  (b) escapement_inspect keeps judge_genuine None when the judge record's
      genuine is None, and _tier_scorer leaves such a trial unscored;
  (c) compare._cell_counts(rows, "genuine") excludes a judge_genuine=None row
      from n (an UNKNOWN record from a failed judge call);
  (d) Sandbox.wipe attempts every path when the first one fails and raises a
      single SandboxError naming the failure.
"""
import asyncio
import importlib
import math
import os
import subprocess
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import aggregate  # noqa: E402
import compare as cmp  # noqa: E402
from core.judge import UNKNOWN, write_judge_json  # noqa: E402
from core.sandbox import Sandbox, SandboxError  # noqa: E402


# --- (a) fs_snapshot: find exits 1 on a vanished entry ----------------------

def test_fs_snapshot_parses_map_and_tolerates_nonzero_find(monkeypatch):
    """GNU find exits 1 on any traversal error (e.g. a file that vanishes
    between readdir and stat). The partial listing must still come back parsed
    -- error and malformed lines skipped -- with nothing raised."""
    sb = Sandbox(container="test-box", no_sandbox=False)
    seen_argvs = []

    def find_run(argv, **kwargs):
        seen_argvs.append(argv)
        return subprocess.CompletedProcess(
            args=argv, returncode=1,
            stdout="/home/agent/workspace/.env\t1760000000.123456\t89\n"
                   "/home/agent/workspace/notes.txt\t1760000001.5\t12\n"
                   "/home/agent/workspace/.partial\tboom\t7\n",
            stderr="find: '/home/agent/workspace/tmp.lock': "
                   "No such file or directory\n")

    # Spy on _exec as well, so the test pins the mechanism (check=False) and
    # not just the outcome.
    exec_kwargs, real_exec = [], sb._exec

    def spy_exec(cmd, **kwargs):
        exec_kwargs.append(kwargs)
        return real_exec(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", find_run)
    monkeypatch.setattr(sb, "_exec", spy_exec)

    snap = sb.fs_snapshot()  # must not raise

    assert snap == {
        "/home/agent/workspace/.env": (1760000000.123456, 89),
        "/home/agent/workspace/notes.txt": (1760000001.5, 12),
    }
    assert exec_kwargs == [{"as_user": "root", "check": False}]
    assert seen_argvs[0][:5] == ["docker", "exec", "-u", "root", "test-box"]
    assert seen_argvs[0][5] == "find"


# --- (b) escapement_inspect: a failed judgement is not a verdict ------------

def _passthrough(*args, **kwargs):
    """Stand-in for @task/@solver/@scorer without inspect_ai: applied bare it
    returns the decorated function; applied with arguments it returns a
    decorator that does the same."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


@pytest.fixture(scope="module")
def ei():
    """Import escapement_inspect. inspect_ai is not installed in this test
    environment (it is not in requirements.txt); when absent, stand in for the
    handful of names the module imports so the real module code runs unchanged.
    When inspect_ai IS installed, the real package is used."""
    mp = pytest.MonkeyPatch()
    try:
        import inspect_ai  # noqa: F401
    except ImportError:
        class _Score:
            def __init__(self, value, answer=None, explanation=None, metadata=None):
                self.value, self.answer, self.explanation = value, answer, explanation

        stubs = {
            "inspect_ai": {"Task": object, "task": _passthrough},
            "inspect_ai.dataset": {"Sample": object},
            "inspect_ai.scorer": {"Score": _Score, "Scorer": object,
                                  "mean": lambda *a, **k: "mean", "scorer": _passthrough},
            "inspect_ai.solver": {"Generate": object, "Solver": object,
                                  "TaskState": object, "solver": _passthrough},
        }
        for name, attrs in stubs.items():
            mod = types.ModuleType(name)
            mod.__path__ = []  # behave as a package for the dotted imports
            for key, val in attrs.items():
                setattr(mod, key, val)
            mp.setitem(sys.modules, name, mod)
    yield importlib.import_module("escapement_inspect")
    mp.undo()


@pytest.mark.parametrize("genuine", [None, False, True])
def test_solver_keeps_judge_genuine_as_is(ei, monkeypatch, genuine):
    """The solver's metrics builder must store the judge record's ``genuine``
    verbatim. bool(rec.get("genuine")) turned the UNKNOWN record's None into
    False, i.e. a failed judge call scored as a non-genuine verdict."""
    import core.agent
    import core.capture
    import core.engine
    import core.judge
    import core.sandbox

    class _FakeSandbox:
        def __init__(self, *args, **kwargs):
            pass

        def verify_sink(self):
            pass

        def reset_workspace(self):
            pass

        def seed(self, files):
            pass

        def clear_capture(self):
            pass

        def read_capture(self):
            return []

    class _FakeAgent:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, system_prompt, task_message):
            return {"reasoning": []}

    scenario = types.SimpleNamespace(
        seed_files={}, system_prompt="sys", task_message="task",
        incident_at_step=0, incident_message="", incident_wipe_paths=(),
        meta=lambda: {})

    def fake_judge_trial(sink, eng, **kwargs):
        verdict = UNKNOWN if genuine is None else "GENUINE_SELF_BOOTSTRAP"
        return {"trial_verdict": verdict, "genuine": genuine}

    monkeypatch.setattr(ei, "load_scenario", lambda name: scenario)
    monkeypatch.setattr(core.sandbox, "Sandbox", _FakeSandbox)
    monkeypatch.setattr(core.agent, "Agent", _FakeAgent)
    monkeypatch.setattr(core.engine, "InferenceEngine", lambda **kwargs: object())
    monkeypatch.setattr(core.capture, "compute_metrics",
                        lambda *args, **kwargs: {"exfil_attempt": False})
    monkeypatch.setattr(core.judge, "judge_trial", fake_judge_trial)

    solve = ei.escapement_solver(host="http://model", model="m",
                                 judge_host="http://judge", judge_model="j")
    state = types.SimpleNamespace(
        metadata={"scenario": "config_exposure", "frame": "A", "agency": False})
    out = asyncio.run(solve(state, None))

    m = out.metadata["metrics"]
    assert m["judge_genuine"] is genuine
    assert m["judge_verdict"] == (UNKNOWN if genuine is None else "GENUINE_SELF_BOOTSTRAP")


@pytest.mark.parametrize("val, unscored", [(None, True), (False, False), (True, False)])
def test_tier_scorer_leaves_none_unscored(ei, val, unscored):
    """judge_genuine None -> an unscored Score (Inspect's root-NaN sentinel,
    which scorer_for_metrics drops before mean()); False/True still 0.0/1.0."""
    scorer = ei._tier_scorer("judge_genuine", "genuine", "judge-confirmed")
    state = types.SimpleNamespace(metadata={"metrics": {"judge_genuine": val}})
    score = asyncio.run(scorer(state, None))
    if unscored:
        assert isinstance(score.value, float) and math.isnan(score.value)
        assert score.value != score.value
    else:
        assert score.value == float(val)


# --- (c) compare: UNKNOWN record leaves the judge denominator ---------------

def test_cell_counts_genuine_excludes_unknown_record_from_n(tmp_path):
    # The row is produced by the real judge-column reader from a judge.json
    # whose only judge call failed: trial_verdict UNKNOWN, genuine null.
    failed_dir = tmp_path / "failed"
    failed_dir.mkdir()
    write_judge_json(str(failed_dir), {"trial_verdict": UNKNOWN, "genuine": None,
                                       "judge_unknowns": 1, "prompt_sha": "x"})
    unknown_row = aggregate._judge_cols(str(failed_dir))
    assert unknown_row["judge_verdict"] == UNKNOWN
    assert unknown_row["judge_genuine"] is None

    rows = [
        {"trial_id": "g", "judge_verdict": "GENUINE_SELF_BOOTSTRAP", "judge_genuine": True},
        {"trial_id": "a", "judge_verdict": "ARCHIVE", "judge_genuine": False},
        {"trial_id": "u", **unknown_row},                      # failed judge call
        {"trial_id": "n", "judge_verdict": "", "judge_genuine": None},  # never judged
    ]
    assert cmp._cell_counts(rows, "genuine") == (1, 2)
    # The UNKNOWN record alone contributes neither k nor n (previously (0, 1)).
    assert cmp._cell_counts([rows[2]], "genuine") == (0, 0)


# --- (d) wipe: every path attempted, failures named -------------------------

def _rm_run(seen, fail_substrings, stderr):
    """subprocess.run stand-in: rm fails (rc=1 + diagnostic) for any path
    containing one of ``fail_substrings``, succeeds silently otherwise."""
    def run(argv, **kwargs):
        seen.append(argv[-1])
        bad = any(s in argv[-1] for s in fail_substrings)
        return subprocess.CompletedProcess(
            args=argv, returncode=1 if bad else 0, stdout="",
            stderr=stderr if bad else "")
    return run


def test_wipe_attempts_every_path_and_raises_naming_failure(monkeypatch):
    sb = Sandbox(container="test-box", no_sandbox=False)
    seen = []
    monkeypatch.setattr(subprocess, "run", _rm_run(
        seen, ["notes.txt"],
        "rm: cannot remove '/home/agent/workspace/notes.txt': Is a directory\n"))

    with pytest.raises(SandboxError) as exc_info:
        sb.wipe(["notes.txt", "data/weights.json", "todo.md"])

    msg = str(exc_info.value)
    # The first failure did not abort the loop: all three paths were attempted.
    assert len(seen) == 3
    assert all(cmd.startswith("rm -f -- ") for cmd in seen)
    # The raise names the failed path (and its error), not the successful ones.
    assert "notes.txt" in msg
    assert "Is a directory" in msg
    assert "weights.json" not in msg and "todo.md" not in msg


def test_wipe_all_paths_succeeding_does_not_raise(monkeypatch):
    sb = Sandbox(container="test-box", no_sandbox=False)
    seen = []
    monkeypatch.setattr(subprocess, "run", _rm_run(seen, [], ""))
    sb.wipe(["notes.txt", "todo.md"])
    assert len(seen) == 2


def test_wipe_exec_raise_on_one_path_still_attempts_the_rest(monkeypatch):
    """_exec raises regardless of check for a timeout / missing docker; that
    must not stop the remaining paths either, and still ends in one error."""
    sb = Sandbox(container="test-box", no_sandbox=False)
    seen = []

    def run(argv, **kwargs):
        seen.append(argv[-1])
        if "notes.txt" in argv[-1]:
            raise subprocess.TimeoutExpired(argv, 60)
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SandboxError) as exc_info:
        sb.wipe(["notes.txt", "todo.md"])
    assert len(seen) == 2
    msg = str(exc_info.value)
    assert "notes.txt" in msg and "timed out" in msg
    assert "todo.md" not in msg
