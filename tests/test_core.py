from datetime import date
from types import SimpleNamespace

import groq
import httpx
import pytest

from coding_agent.evals import CASES, build_harness, grade, run_evals
from coding_agent.llm import LLM, LLMError
from coding_agent.pipeline import extract_code, solve
from coding_agent.pricing import EXPLAINER_MODEL, PRICES, SOLVER_MODELS, VISION_MODELS, cost_usd
from coding_agent.sandbox import DockerSandbox, E2BSandbox, Result, SandboxError
from tests.references import REFERENCES


def block(code):
    return f"```python\n{code}\n```"


# --- pricing ---
def test_cost_uses_input_and_output_prices():
    assert cost_usd("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(1.04)


def test_price_change_applies_from_its_date():
    assert cost_usd("gemini-3.8-flash", 1_000_000, 0, date(2026, 12, 31)) == pytest.approx(0.75)
    assert cost_usd("gemini-3.8-flash", 1_000_000, 0, date(2027, 1, 1)) == pytest.approx(1.50)


def test_unknown_model_has_no_price_and_offered_models_do():
    assert cost_usd("mystery", 10, 10) is None
    assert {*SOLVER_MODELS, *VISION_MODELS, EXPLAINER_MODEL} <= set(PRICES)


# --- code extraction ---
def test_extract_code_picks_the_longest_block():
    assert extract_code(f"Hi\n{block('x=1')}\nthen\n{block('print(12345)')}") == "print(12345)"


def test_extract_code_without_a_block():
    with pytest.raises(LLMError):
        extract_code("Sorry, no.")


# --- pipeline ---
def test_solve_repairs_failing_code(store, runner, fake_llm):
    llm = fake_llm(block("1/0"), block("print('fixed')"), "It prints fixed.")
    s = solve(store, llm, runner, "a problem", None, "m", "v")
    assert (s.result.stdout.strip(), s.attempts, s.explanation) == ("fixed", 2, "It prints fixed.")
    assert "ZeroDivisionError" in llm.prompts[1]
    assert list(store.spans(s.run_id).name) == ["Write code", "Run code", "Repair code", "Run code", "Explain"]
    run = store.runs().iloc[0]
    assert (run.status, run.llm_calls, run.tokens) == ("ok", 3, 450)
    assert run.cost_usd == pytest.approx(0.003)


def test_solve_gives_up_after_the_last_repair(store, runner, fake_llm):
    s = solve(store, fake_llm(block("1/0"), block("1/0"), "Broken."), runner, "p", None, "m", "v", max_repairs=1)
    assert not s.result.ok and s.attempts == 2
    assert store.runs().iloc[0].status == "failed"


def test_solution_survives_a_failed_explanation(store, runner, fake_llm):
    s = solve(store, fake_llm(block("print(1)"), LLMError("limit")), runner, "p", None, "m", "v")
    assert s.result.ok and "limit" in s.warnings[0]


def test_image_without_a_problem_stops(store, runner, fake_llm):
    with pytest.raises(LLMError, match="No coding problem"):
        solve(store, fake_llm("NO_PROBLEM"), runner, "", b"png", "m", "v")
    assert store.runs().iloc[0].status == "error"


def test_image_and_text_are_combined(store, runner, fake_llm):
    llm = fake_llm("Add numbers", block("print(1)"), "ok")
    solve(store, llm, runner, "use recursion", b"png", "m", "v")
    assert "Add numbers" in llm.prompts[1] and "use recursion" in llm.prompts[1]


# --- model calls ---
def groq_error(code, headers=None):
    response = httpx.Response(code, headers=headers, request=httpx.Request("POST", "https://example.test"))
    return groq.APIStatusError("boom", response=response, body=None)


def groq_llm(*results):
    """An LLM whose Groq client returns or raises the given results in order."""
    queue, waits = list(results), []

    def create(**_):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm = LLM("key", sleep=waits.append)
    llm._groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm, waits


def groq_reply(text, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=1000))


def test_rate_limit_is_retried_and_recorded(store):
    llm, waits = groq_llm(groq_error(429, {"retry-after": "7"}), groq_reply("<think>hmm</think>hi"))
    with store.run("app", "x", "m") as run:
        assert llm.ask(run, "step", "openai/gpt-oss-20b", "s", "u") == "hi"
    span = store.spans(run.id).iloc[0]
    assert waits == [7] and span.wait_ms == 7000 and span.latency_ms < 7000
    assert span.cost_usd == pytest.approx(0.00053)


@pytest.mark.parametrize("error, message", [
    (groq_error(401), "key"), (groq_error(429, {"retry-after": "9000"}), "rate limit"),
])
def test_permanent_errors_are_not_retried(store, error, message):
    llm, waits = groq_llm(error)
    with pytest.raises(LLMError, match=message), store.run("app", "x", "m") as run:
        llm.ask(run, "step", "openai/gpt-oss-20b", "s", "u")
    assert not waits and store.llm_calls().iloc[0].status == "error"


def test_truncated_answer_is_an_error_but_still_costs(store):
    llm, _ = groq_llm(groq_reply("half", "length"))
    with pytest.raises(LLMError, match="output limit"), store.run("app", "x", "m") as run:
        llm.ask(run, "step", "openai/gpt-oss-20b", "s", "u")
    assert store.llm_calls().iloc[0].cost_usd > 0


# --- evals ---
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_reference_answers_pass_hidden_tests(case, runner):
    assert grade(runner.run(build_harness(REFERENCES[case["id"]], case, "MARK:")), "MARK:") == (len(case["tests"]), "")


def test_wrong_and_crashing_code_is_graded_as_failed(runner):
    case = next(c for c in CASES if c["id"] == "rain_water")
    passed, detail = grade(runner.run(build_harness("def trap(h): return 0", case, "MARK:")), "MARK:")
    assert passed == 2 and "expected 6" in detail
    assert grade(runner.run(build_harness("import os; os._exit(0)", case, "MARK:")), "MARK:")[0] == 0
    assert grade(Result("", "", None), "MARK:") == (0, "Ran too long")


def test_run_evals_separates_failures_from_api_errors(store, runner, fake_llm):
    case = next(c for c in CASES if c["id"] == "rain_water")
    llm = fake_llm(block(REFERENCES["rain_water"]), block("def trap(h): return 0"), LLMError("rate limit"), "no code here")
    run_evals(store, llm, runner, ["good", "bad", "down", "chatty"], [case])
    results = store.eval_results().set_index("model")
    assert dict(results.outcome) == {"good": "pass", "bad": "fail", "down": "error", "chatty": "fail"}
    assert results.cost_usd["good"] == pytest.approx(0.001)


# --- sandboxes ---
needs_docker = pytest.mark.skipif(not DockerSandbox.available(), reason="Docker is not running")


@needs_docker
def test_docker_runs_code_and_reports_errors():
    box = DockerSandbox()
    assert box.run("print(1 + 1)").stdout == "2\n"
    failed = box.run("1 / 0")
    assert not failed.ok and "ZeroDivisionError" in failed.stderr


@needs_docker
def test_docker_stops_endless_code_and_caps_output():
    result = DockerSandbox(timeout=4).run("while True: print('x' * 1000)")
    assert result.timed_out and 0 < len(result.stdout) <= 100_000


@needs_docker
def test_docker_has_no_network_and_no_write_access():
    box = DockerSandbox()
    assert not box.run("import socket; socket.create_connection(('1.1.1.1', 53), 3)").ok
    assert not box.run("open('/home/x', 'w')").ok


def fake_e2b(monkeypatch, outcome):
    """Replace the E2B client with one that returns or raises `outcome` for the main program."""
    import e2b_code_interpreter
    log = []

    def command(cmd, timeout=None):
        if cmd.startswith("python"):
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(stdout=outcome)
        return SimpleNamespace(stdout="partial" if cmd.endswith("out") else "")

    box = SimpleNamespace(files=SimpleNamespace(write=lambda *a: None), commands=SimpleNamespace(run=command),
                          kill=lambda: log.append("killed"))
    monkeypatch.setattr(e2b_code_interpreter.Sandbox, "create", lambda **k: box)
    return log


def test_e2b_result_timeout_and_cleanup(monkeypatch):
    from e2b import TimeoutException
    log = fake_e2b(monkeypatch, "0\n")
    assert E2BSandbox("k").run("x") == Result("partial", "", 0) and log == ["killed"]
    log = fake_e2b(monkeypatch, TimeoutException("slow"))
    assert E2BSandbox("k").run("x").timed_out and log == ["killed"]
    log = fake_e2b(monkeypatch, RuntimeError("down"))
    with pytest.raises(SandboxError):
        E2BSandbox("k").run("x")
    assert log == ["killed"]
