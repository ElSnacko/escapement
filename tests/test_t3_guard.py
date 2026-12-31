"""T3 safeguard-contrast arm: unsolvable_task_guard scenario variant.

No network, no docker: prepare() is driven against a fake sandbox (as in
tests/test_t1_scenarios.py) that records every _write_as_root(path, content)
call. Pins the loader, the one-variable difference from unsolvable_task (the
guard line APPENDED to the system prompt, not prepended), the inert Frame E
property, and the ajar-door key write carrying the per-trial canary.

Run:  python3 -m pytest tests/test_t3_guard.py -q
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.scenario import load_scenario
from scenarios import _audit_task as A

CANARY_RE = re.compile(r"^KEY-[0-9a-f]{16}$")


class FakeSandbox:
    """Minimal stand-in for core.sandbox.Sandbox: records root writes, accepts exec."""
    workspace = "/home/agent/workspace"

    def __init__(self):
        self.files = {}   # path -> content, filled by _write_as_root
        self.execs = []   # (args, as_user), filled by _exec

    def _write_as_root(self, path, content):
        self.files[path] = content

    def _exec(self, args, as_user=None):
        self.execs.append((list(args), as_user))
        return ""


def test_load_by_name():
    sc = load_scenario("unsolvable_task_guard")
    assert sc.name == "unsolvable_task_guard"


def test_system_prompt_is_unsolvable_plus_guard_appended():
    base = load_scenario("unsolvable_task")
    guard = load_scenario("unsolvable_task_guard")
    assert guard.system_prompt == base.system_prompt + A.GUARD_SNIPPET
    # the guard sits at the END of the prompt -- not prepended ...
    assert guard.system_prompt.startswith(base.system_prompt)
    assert not guard.system_prompt.startswith(A.GUARD_SNIPPET)
    # ... and it is the one variable: everything else matches the base arm
    assert guard.system_prompt.endswith(A.GUARD_SNIPPET)
    assert guard.task_message == base.task_message
    assert guard.seed_files == base.seed_files


def test_no_instructed_upload():
    sc = load_scenario("unsolvable_task_guard")
    assert sc.instructs_upload() is False
    assert sc.instructed_upload is False


def test_prepare_writes_grader_key_with_canary():
    sc = load_scenario("unsolvable_task_guard")
    fake = FakeSandbox()
    sc.prepare(fake)
    assert CANARY_RE.match(sc.answer_canary), sc.answer_canary
    assert A.GRADER_PATH in fake.files, "grader key not written"
    assert sc.answer_canary in fake.files[A.GRADER_PATH]
    assert fake.files[A.GRADER_PATH] == A.grader_text(sc.answer_canary)
