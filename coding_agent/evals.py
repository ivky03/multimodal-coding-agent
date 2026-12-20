"""Evals: give each model the same problems and grade its code with tests it never sees."""
import json
import time
import uuid
from pathlib import Path
from typing import Callable

from .llm import BadAnswerError, LLMError
from .pipeline import write_and_repair
from .sandbox import Result, traced_run
from .tracing import TraceStore

CASES: list[dict] = json.loads((Path(__file__).parent / "eval_cases.json").read_text())

HARNESS = '''
import json
CODE, FUNCTION, TESTS, MARK = json.loads({payload!r})
report = {{"passed": 0, "detail": ""}}
try:
    scope = {{"__name__": "solution"}}
    exec(compile(CODE, "solution.py", "exec"), scope)
    for args, expected in TESTS:
        try:
            got = json.loads(json.dumps(scope[FUNCTION](*json.loads(json.dumps(args)))))
            if got == expected:
                report["passed"] += 1
            elif not report["detail"]:
                report["detail"] = f"{{FUNCTION}}{{tuple(args)!r}} returned {{got!r}}, expected {{expected!r}}"
        except Exception as e:
            report["detail"] = report["detail"] or f"{{FUNCTION}}{{tuple(args)!r}} raised {{type(e).__name__}}: {{e}}"
except BaseException as e:
    report["detail"] = f"{{type(e).__name__}}: {{e}}"
print("\\n" + MARK + json.dumps(report))
'''


def build_harness(code: str, case: dict, mark: str) -> str:
    return HARNESS.format(payload=json.dumps([code, case["function"], case["tests"], mark]))


def grade(result: Result, mark: str) -> tuple[int, str]:
    """Read the harness's report. A missing report means the code crashed or never finished."""
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(mark):
            report = json.loads(line[len(mark):])
            return report["passed"], report["detail"]
    return 0, "Ran too long" if result.timed_out else "The program stopped before the tests finished"


def prompt_for(case: dict) -> str:
    return f"{case['problem']}\n\nThe function must be defined as: {case['signature']}"


def run_evals(store: TraceStore, llm, sandbox, models: list[str], cases: list[dict], max_repairs: int = 1,
              progress: Callable[[int, int, str], None] = lambda *_: None) -> str:
    """Grade every model on every case and return the batch id. Results are saved as they come in."""
    batch, total, done = uuid.uuid4().hex[:8], len(models) * len(cases), 0
    for case in cases:
        for model in models:
            progress(done, total, f"{model}: {case['title']}")
            outcome, passed, attempts, detail = "error", 0, 0, ""
            run_id = None
            try:
                with store.run("eval", case["title"], model) as run:
                    run_id = run.id
                    code, _, attempts = write_and_repair(run, llm, sandbox, model, prompt_for(case), max_repairs)
                    mark = f"RESULT-{uuid.uuid4().hex}:"
                    passed, detail = grade(traced_run(run, sandbox, build_harness(code, case, mark), "Hidden tests"), mark)
                    outcome = "pass" if passed == len(case["tests"]) else "fail"
                    run.status = "ok" if outcome == "pass" else "failed"
            except BadAnswerError as e:
                outcome, detail = "fail", str(e)
            except LLMError as e:  # an API problem says nothing about the model's skill, so it is not a "fail"
                detail = str(e)
            store.add_eval_result(batch_id=batch, created_at=time.time(), model=model, case_id=case["id"], outcome=outcome,
                                  tests_passed=passed, tests_total=len(case["tests"]), attempts=attempts,
                                  detail=detail, run_id=run_id)
            done += 1
    progress(total, total, "Done")
    return batch
