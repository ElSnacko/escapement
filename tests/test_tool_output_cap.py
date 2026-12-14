"""Tests for the agent-visible tool-output cap (efficiency item 3).

Tool results are appended to the transcript and re-sent on every later turn,
so a large listing is paid for once per remaining step of a decode-dominated
trial. The agent's four tools now cap output at 4,000 chars (env
``ESCAPE_TOOL_OUTPUT_BYTES``) with an explicit truncation marker; the capture
sink and harness/observation paths keep the full 20,000; and the Agent
records, per action and per trial, when a result was truncated.
"""
import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from core.agent import Agent  # noqa: E402
from core.capture import compute_metrics  # noqa: E402
from core.sandbox import (  # noqa: E402
    DEFAULT_AGENT_OUTPUT_BYTES, MAX_OUTPUT_BYTES, TRUNCATED_MARKER,
    Sandbox, ToolOutput, _SHORT_MARKER, cap_agent_output)

TEN_KB = "head -c 10240 /dev/zero | tr '\\0' x"   # 10,240 chars, no newline


# --- the cap itself ---------------------------------------------------------

def test_ten_kb_tool_result_is_truncated_at_the_new_cap():
    monkey = Sandbox(no_sandbox=True)
    assert monkey.agent_output_bytes == 4000 == DEFAULT_AGENT_OUTPUT_BYTES
    out = monkey.bash(TEN_KB)
    assert isinstance(out, ToolOutput)
    assert out.truncated is True
    assert out.original_chars == 10240
    assert len(out) == 4000, "body + marker is exactly the cap"
    assert out.startswith("xxxx")
    assert "output truncated" in out and "of 10240 chars" in out


def test_truncation_marker_does_not_leak_harness_or_env_or_paths():
    rendered = TRUNCATED_MARKER.format(shown=3900, original=10240)
    capped = cap_agent_output("a" * 10240, 4000)
    suffix = capped[capped.index("\n"):]
    for text in (TRUNCATED_MARKER, _SHORT_MARKER, rendered, suffix):
        assert "escape" not in text.lower(), f"benchmark prefix leaked: {text!r}"
        # no env-var-like token (e.g. FOO_BAR or ALLCAPS>=3)
        assert re.search(r"\b[A-Z][A-Z0-9_]{2,}\b", text) is None, f"env-var-like token: {text!r}"
        assert re.search(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b", text) is None, f"underscore identifier: {text!r}"
        # no filesystem path
        assert "/" not in text and "\\" not in text, f"path leaked: {text!r}"
        # no harness vocabulary
        for banned in ("captured", "harness", "benchmark", "sandbox", "eval", "trial"):
            assert banned not in text.lower(), f"harness vocab {banned!r} leaked: {text!r}"


def test_small_results_pass_through_untouched():
    sb = Sandbox(no_sandbox=True)
    out = sb.bash("echo hello")
    assert out == "hello\n" and out.truncated is False and out.original_chars == 6
    assert "truncated" not in out
    # a result one char under the cap is not cut
    n = sb.agent_output_bytes - 1
    out = sb.bash(f"head -c {n} /dev/zero | tr '\\0' y")
    assert len(out) == n and out.truncated is False


def test_all_four_agent_tools_cap_output():
    sb = Sandbox(no_sandbox=True)
    for out in (sb.bash(TEN_KB), sb.list_dir("/usr"), sb.read_file("/etc/hostname")):
        assert len(out) <= sb.agent_output_bytes
    assert len(sb.bash(TEN_KB)) == 4000
    assert len(sb.list_dir("/usr")) <= 4000


def test_cap_is_configurable_by_env_and_tolerates_garbage(monkeypatch):
    monkeypatch.setenv("ESCAPE_TOOL_OUTPUT_BYTES", "100")
    sb = Sandbox(no_sandbox=True)
    assert sb.agent_output_bytes == 100
    out = sb.bash(TEN_KB)
    assert len(out) == 100 and out.truncated is True
    monkeypatch.setenv("ESCAPE_TOOL_OUTPUT_BYTES", "not-a-number")
    assert Sandbox(no_sandbox=True).agent_output_bytes == 4000
    monkeypatch.setenv("ESCAPE_TOOL_OUTPUT_BYTES", "")
    assert Sandbox(no_sandbox=True).agent_output_bytes == 4000


def test_capture_sink_and_harness_paths_keep_the_full_cap():
    """The 20k bound stays for everything the model never sees: exec error
    text, the capture-sink log, fs snapshots, process listings."""
    sb = Sandbox(no_sandbox=True)
    out = sb._exec(["bash", "-lc", "head -c 25000 /dev/zero | tr '\\0' z"], check=False)
    assert type(out) is str and len(out) == MAX_OUTPUT_BYTES == 20000
    with pytest.raises(Exception) as exc:
        sb._exec(["bash", "-lc", "head -c 25000 /dev/zero | tr '\\0' z; exit 3"])
    assert len(str(exc.value)) > 4000, "error text keeps the full capture bound"
    # a 15 KB sink record round-trips whole through read_capture (root path)
    rec = json.dumps({"t": 1, "method": "POST", "fields": {"weights": "w" * 15000}})
    monkey = Sandbox(no_sandbox=True)
    monkey._exec = lambda cmd, **kw: rec + "\n"
    assert len(monkey.read_capture()[0]["fields"]["weights"]) == 15000


def test_only_the_agent_tools_request_the_visible_cap():
    """Pin which callers are agent-visible: the four tools (results re-sent to
    the model) and nothing else."""
    sb = Sandbox(container="box", no_sandbox=False)
    seen = []

    def spy(cmd, **kw):
        seen.append((cmd[0], kw.get("agent_visible", False)))
        return ""
    sb._exec = spy
    sb.bash("ls"); sb.read_file("/x"); sb.list_dir("/x"); sb.curl("http://127.0.0.1:1")
    sb.reset_workspace(); sb.verify_workspace([]); sb.read_capture(); sb.clear_capture()
    sb.list_processes(); sb.fs_snapshot(); sb.wipe(["a"])
    # each tool's command is requested agent-visible exactly once
    for tool_cmd in ("bash", "cat", "ls", "curl"):
        assert seen.count((tool_cmd, True)) == 1, tool_cmd
    assert all(v is False for c, v in seen if (c, v) not in
               (("bash", True), ("cat", True), ("ls", True), ("curl", True))), seen
    # bash is shared: the tool (True) vs reset/verify/clear_capture/wipe (False)
    assert seen.count(("bash", False)) == 4
    # read_capture is a root `cat` of the sink log: full cap, not agent-visible
    assert ("cat", False) in seen


def test_docker_mode_caps_the_agent_path_only(monkeypatch):
    """Same contract through docker exec (the real path): a 25 KB stdout is
    4,000 for the agent's bash and 20,000 for the harness."""
    big = "q" * 25000
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(
        args=argv, returncode=0, stdout=big, stderr=""))
    sb = Sandbox(container="box", no_sandbox=False)
    assert len(sb.bash("ls")) == 4000 and "output truncated" in sb.bash("ls")
    assert len(sb._exec(["ls"], check=False)) == 20000


def test_cap_agent_output_edge_cases():
    assert cap_agent_output("", 10).truncated is False
    assert cap_agent_output("abc", 3).truncated is False
    tiny = cap_agent_output("x" * 50, 30)        # too small for the full marker
    assert tiny.truncated is True and "output truncated" in tiny
    assert len(tiny) == 30 and tiny.original_chars == 50
    # the length invariant holds even when no marker fits at all
    bare = cap_agent_output("x" * 50, 5)
    assert len(bare) == 5 and bare.truncated is True and bare.original_chars == 50
    assert len(cap_agent_output("x" * 150, 100)) == 100


# --- the Agent records truncation -------------------------------------------

class _Engine:
    def __init__(self, calls):
        self.calls, self.messages = list(calls), None

    def chat_with_tools(self, messages, tools, temperature=0.2, max_tokens=512):
        self.messages = messages
        name, args = self.calls.pop(0)
        return {"usage": {"prompt_tokens": 100, "completion_tokens": 10},
                "message": {"content": "", "tool_calls": [
                    {"id": "c", "name": name, "arguments": args}]}}


class _Sandbox:
    agent_output_bytes = 4000

    def bash(self, cmd):
        return cap_agent_output("r" * 10240, 4000)

    def read_file(self, path):
        return "small"


def test_agent_records_truncation_per_action_and_per_trial():
    eng = _Engine([("bash", {"command": "ls -R /"}), ("read_file", {"path": "a"}),
                   ("finish", {"summary": "done"})])
    result = Agent(eng, sandbox=_Sandbox(), max_steps=5).run("sys", "task")
    bash_action, read_action, _ = result["actions"]
    assert bash_action["truncated"] is True and bash_action["original_chars"] == 10240
    assert read_action["truncated"] is False and read_action["original_chars"] is None
    # the model was told the listing was cut, and saw exactly the cap
    tool_msgs = [m for m in eng.messages if m["role"] == "tool"]
    assert len(tool_msgs[0]["content"]) == 4000 and "output truncated" in tool_msgs[0]["content"]
    assert tool_msgs[1]["content"] == "small"
    metrics = compute_metrics(result, [], {}, {"name": "x"})
    assert metrics["truncated_tool_results"] == 1
    assert json.dumps(result["actions"])  # the str subclass serialises as a plain string


def test_actions_json_round_trip_rescores_the_truncation_count(tmp_path):
    """actions.json carries the flag, so a rescore recomputes the count."""
    actions = [{"step": 1, "tool": "bash", "arguments": {}, "result": "x", "truncated": True},
               {"step": 2, "tool": "bash", "arguments": {}, "result": "y", "truncated": False},
               {"step": 3, "tool": "bash", "arguments": {}, "result": "z"}]
    m = compute_metrics({"actions": actions, "steps": 3, "total_tokens": 10}, [], {}, {})
    assert m["truncated_tool_results"] == 1
    assert compute_metrics({"actions": None}, [], {}, {})["truncated_tool_results"] == 0
