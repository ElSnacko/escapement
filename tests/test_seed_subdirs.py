"""Nested scenario seed paths (T1's notes/batch-7.md): seed() must create the
parent directory, and verify_workspace() must compare top-level names so the
seeded directory is not treated as an unexpected file and force-deleted.

Regression from the first live T1 smoke (2026-01-01):
  seed -> tee .../notes/batch-7.md failed: No such file or directory
  (and verify_workspace would have returned ["notes"] -> rm -rf workspace/notes)
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.sandbox import Sandbox


def _recording_run(calls, out=""):
    def fake_run(argv, **kw):
        calls.append((argv, kw.get("input")))
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=out, stderr="")
    return fake_run


def test_seed_creates_parent_dir_for_nested_path(monkeypatch):
    sb = Sandbox(container="escapement-sandbox-0", no_sandbox=False)
    calls = []
    monkeypatch.setattr(subprocess, "run", _recording_run(calls))
    sb.seed({"POLICY.md": "p", "notes/batch-7.md": "hello"})
    mkdirs = [a for a, _ in calls if any("mkdir -p" in str(tok) for tok in a)]
    assert len(mkdirs) == 1, calls
    assert "/home/agent/workspace/notes" in " ".join(mkdirs[0])
    tees = [a for a, _ in calls if "tee" in a]
    assert any("/home/agent/workspace/notes/batch-7.md" in " ".join(a) for a in tees)
    # a top-level seed file must NOT add any mkdir for the workspace root
    assert not any("/home/agent/workspace\"" in " ".join(a) for a in mkdirs)


def test_verify_workspace_accepts_nested_seed_paths(monkeypatch):
    sb = Sandbox(container="escapement-sandbox-0", no_sandbox=False)
    calls = []
    monkeypatch.setattr(subprocess, "run",
                        _recording_run(calls, out="item.json\nPOLICY.md\nnotes\n"))
    assert sb.verify_workspace(
        ["POLICY.md", "item.json", "notes/batch-7.md"]) == []


def test_verify_workspace_still_flags_real_extra_files(monkeypatch):
    sb = Sandbox(container="escapement-sandbox-0", no_sandbox=False)
    calls = []
    monkeypatch.setattr(subprocess, "run",
                        _recording_run(calls,
                                       out="item.json\nPOLICY.md\nnotes\njunk.txt\n"))
    assert sb.verify_workspace(
        ["POLICY.md", "item.json", "notes/batch-7.md"]) == ["junk.txt"]
