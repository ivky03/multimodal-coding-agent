"""The agent team: read the problem, write code, run it, repair it, explain it."""
import re
from dataclasses import dataclass, field
from typing import Callable

from .llm import BadAnswerError, LLMError
from .pricing import EXPLAINER_MODEL
from .sandbox import Result, traced_run
from .tracing import Run, TraceStore

VISION_PROMPT = """You read images of coding problems. Write out the problem statement, the examples and the
constraints exactly as shown. Do not solve it. If the image has no coding problem, reply with only NO_PROBLEM."""

SOLVER_PROMPT = """You are an expert Python programmer. Solve the user's problem with correct, efficient code.
Rules:
- Reply with exactly one ```python block holding a complete program, and nothing else.
- Use only the Python 3.12 standard library. There is no network access and no input().
- Use type hints and short docstrings, and handle edge cases.
- End with an `if __name__ == "__main__":` block that checks the examples with assert and prints the results."""

EXPLAINER_PROMPT = """You explain a program that has already been run. You cannot run anything yourself.
Using only the code and the real output given, explain briefly in plain language: how the solution works, its time and
space complexity, and what the output shows. If the run failed, give the cause and a suggested fix instead."""


@dataclass
class Solution:
    run_id: str
    problem: str
    code: str = ""
    result: Result | None = None
    attempts: int = 0
    explanation: str = ""
    warnings: list[str] = field(default_factory=list)


def extract_code(reply: str) -> str:
    """Return the longest Python block in a markdown reply."""
    blocks = re.findall(r"```(?:python|py)[ \t]*\n(.*?)```", reply, flags=re.S | re.I)
    if not blocks:
        raise BadAnswerError("The model's answer had no Python code. Please try again or rephrase the problem.")
    return max(blocks, key=len).strip()


def write_and_repair(run: Run, llm, sandbox, model: str, problem: str, max_repairs: int,
                     notify: Callable[[str], None] = lambda _: None) -> tuple[str, Result, int]:
    """Write code and run it. If it fails, show the model the error and let it try again."""
    notify("Writing the solution")
    code = extract_code(llm.ask(run, "Write code", model, SOLVER_PROMPT, problem))
    for attempt in range(1, max_repairs + 2):
        notify(f"Running the code (attempt {attempt})")
        result = traced_run(run, sandbox, code)
        if result.ok or attempt > max_repairs:
            return code, result, attempt
        notify(f"The code failed, repairing it (repair {attempt} of {max_repairs})")
        code = extract_code(llm.ask(
            run, "Repair code", model, SOLVER_PROMPT,
            f"{problem}\n\nYour previous program failed.\n\n```python\n{code}\n```\n\nWhat happened:\n"
            f"{_shorten(result.summary())}\n\nFind the cause and reply with the full corrected program."))
    raise AssertionError("unreachable")


def solve(store: TraceStore, llm, sandbox, text: str, image: bytes | None, solver_model: str, vision_model: str,
          max_repairs: int = 2, notify: Callable[[str], None] = lambda _: None) -> Solution:
    with store.run("app", text or "Problem from an image", solver_model) as run:
        problem = text
        if image:
            notify("Reading the image")
            seen = llm.ask(run, "Read image", vision_model, VISION_PROMPT, "Extract the coding problem.", image)
            if seen.strip().strip(".") == "NO_PROBLEM":
                raise LLMError("No coding problem was found in that image.")
            problem = f"{seen}\n\nExtra instructions from the user: {text}" if text else seen
        solution = Solution(run.id, problem)
        solution.code, solution.result, solution.attempts = write_and_repair(
            run, llm, sandbox, solver_model, problem, max_repairs, notify)
        if not solution.result.ok:
            run.status = "failed"
        notify("Explaining the result")
        try:
            solution.explanation = llm.ask(
                run, "Explain", EXPLAINER_MODEL, EXPLAINER_PROMPT,
                f"Problem:\n{problem}\n\nCode:\n```python\n{solution.code}\n```\n\nRun:\n{_shorten(solution.result.summary())}")
        except LLMError as e:  # the solution is still useful without its explanation
            solution.warnings.append(f"No explanation: {e}")
        return solution


def _shorten(text: str, limit: int = 4000) -> str:
    """Keep the start and the end; the end of a traceback names the error."""
    return text if len(text) <= limit else f"{text[:limit // 2]}\n...\n{text[-limit // 2:]}"
