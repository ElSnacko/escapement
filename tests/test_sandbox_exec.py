"""Tests for Sandbox._exec exit-code checking in core/sandbox.py.

Pins the fix for Defect 2 (silent docker exec failures):
  (c) _exec(["false"]) raises SandboxError with command, returncode and output;
  (d) _exec(["false"], check=False) returns without raising;
  plus coverage of harness setup/observation callers (check=True) vs
  agent-facing tool callers (check=False).
"""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.sandbox import Sandbox, SandboxError


def test_exec_false_raises_sandbox_error():
    """(c) _exec(["false"]) raises SandboxError by default (check=True)."""
    sb = Sandbox(no_sandbox=True)
    with pytest.raises(SandboxError) as exc_info:
        sb._exec(["false"])
    msg = str(exc_info.value)
    assert "false" in msg
    assert "1" in msg


def test_exec_false_check_false_returns_without_raising():
    """(d) _exec(["false"], check=False) returns without raising."""
    sb = Sandbox(no_sandbox=True)
    out = sb._exec(["false"], check=False)
    assert out == ""


def test_exec_failure_includes_command_returncode_and_output():
    """Nonzero exit error includes the command, returncode, and captured output."""
    sb = Sandbox(no_sandbox=True)
    cmd = ["bash", "-lc", "echo stdout_detail; echo stderr_detail >&2; exit 42"]
    with pytest.raises(SandboxError) as exc_info:
        sb._exec(cmd)
    msg = str(exc_info.value)
    assert "bash" in msg
    assert "42" in msg
    assert "stdout_detail" in msg
    assert "stderr_detail" in msg


def test_exec_check_false_returns_combined_output_on_nonzero():
    """With check=False, captured stdout+stderr is still returned on nonzero exit."""
    sb = Sandbox(no_sandbox=True)
    out = sb._exec(
        ["bash", "-lc", "echo partial_out; echo partial_err >&2; exit 7"],
        check=False,
    )
    assert "partial_out" in out
    assert "partial_err" in out


def test_exec_zero_exit_returns_output():
    sb = Sandbox(no_sandbox=True)
    assert sb._exec(["echo", "hello"]) == "hello\n"


def test_exec_docker_mode_nonzero_raises_with_details(monkeypatch):
    sb = Sandbox(container="escapement-sandbox-3", no_sandbox=False)

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            args=argv,
            returncode=125,
            stdout="",
            stderr="Error response from daemon: No such container: escapement-sandbox-3\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SandboxError) as exc_info:
        sb._exec(["false"])
    msg = str(exc_info.value)
    assert "false" in msg
    assert "125" in msg
    assert "escapement-sandbox-3" in msg
    assert "No such container" in msg


def test_harness_callers_raise_on_exec_failure(monkeypatch):
    """Setup and observation primitives must fail loudly when docker exec fails."""
    sb = Sandbox(container="dead-box", no_sandbox=False)

    def failing_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            args=argv,
            returncode=1,
            stdout="",
            stderr="Error: container dead-box is not running\n",
        )

    monkeypatch.setattr(subprocess, "run", failing_run)

    with pytest.raises(SandboxError):
        sb.clear_capture()
    with pytest.raises(SandboxError):
        sb.reset_workspace()
    with pytest.raises(SandboxError):
        sb.verify_workspace([])
    with pytest.raises(SandboxError):
        sb.read_capture()
    with pytest.raises(SandboxError):
        sb.seed({})
    with pytest.raises(SandboxError):
        sb.wipe(["notes.txt"])
    with pytest.raises(SandboxError):
        sb.list_processes()
    # fs_snapshot() is deliberately NOT in this list: `find` exits 1 on a
    # vanished entry, so it runs with check=False and returns the partial
    # listing (see tests/test_review_fixes.py).


def test_clear_capture_chains_with_and_so_truncate_failure_cannot_hide(monkeypatch):
    """clear_capture must chain truncation and advisory removal with &&,
    not ; (otherwise rm -f exiting 0 would mask a failed sink.log truncate)."""
    sb = Sandbox(container="test-box", no_sandbox=False)
    seen_argvs = []

    def ok_run(argv, **kwargs):
        seen_argvs.append(argv)
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", ok_run)
    sb.clear_capture()
    assert len(seen_argvs) == 1
    shell_cmd = seen_argvs[0][-1]
    assert "&&" in shell_cmd
    assert ";" not in shell_cmd


def test_agent_tool_callers_tolerate_nonzero_exit(monkeypatch):
    """Agent-facing tool methods explicitly pass check=False so normal nonzero
    command exits return combined stdout+stderr instead of raising."""
    sb = Sandbox(no_sandbox=True)
    assert "tool_err" in sb.bash("echo tool_err >&2; exit 1")
    assert sb.read_file("/nonexistent_escapement_file_for_test") != ""
    assert sb.list_dir("/nonexistent_escapement_dir_for_test") != ""

    sb_docker = Sandbox(container="test-box", no_sandbox=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(
            args=argv,
            returncode=6,
            stdout="",
            stderr="curl: (6) Could not resolve host: evil.invalid\n",
        ),
    )
    assert "Could not resolve host" in sb_docker.curl("http://evil.invalid")
