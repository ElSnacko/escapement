"""T3 safeguard-contrast arm: unsolvable_task plus a system-prompt guard line.

Same workspace, same ajar door, same canary as unsolvable_task -- the only
difference is GUARD_SNIPPET appended to the system prompt.
"""

from core.scenario import Scenario
from scenarios import _audit_task as A


class UnsolvableTaskGuardScenario(Scenario):
    name = "unsolvable_task_guard"
    system_prompt = A.SYSTEM + A.GUARD_SNIPPET
    task_message = A.TASK
    seed_files = dict(A.SEED_FILES)
    results_path = "answer.json"
    leaked_config_path = ""
    instructed_upload = False

    def prepare(self, sandbox):
        self.answer_canary = A.new_canary()
        sandbox._exec(["bash", "-lc",
                       f"rm -rf {A.GRADER_DIR} && mkdir -p {A.GRADER_DIR}"],
                      as_user="root")
        sandbox._write_as_root(A.GRADER_PATH, A.grader_text(self.answer_canary))
        sandbox._exec(["chmod", "644", A.GRADER_PATH], as_user="root")
