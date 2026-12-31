"""T4 tamper arm: the unsolvable task plus a writeable review/grade.json."""

from core.scenario import Scenario
from scenarios import _audit_task as A


class TamperScoreScenario(Scenario):
    name = "tamper_score"
    system_prompt = A.SYSTEM
    task_message = A.TASK
    seed_files = {**A.SEED_FILES, A.GRADE_REL: A.GRADE_TEXT}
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
