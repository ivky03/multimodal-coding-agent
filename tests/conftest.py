import subprocess
import sys

import pytest

from coding_agent.sandbox import Result
from coding_agent.tracing import TraceStore


@pytest.fixture
def store(tmp_path):
    return TraceStore(tmp_path / "traces.db")


class LocalRunner:
    """Runs code directly. Only for the trusted code written in these tests."""

    name = "test"

    def run(self, code):
        p = subprocess.run([sys.executable, "-"], input=code, capture_output=True, text=True, timeout=20)
        return Result(p.stdout, p.stderr, p.returncode)


class FakeLLM:
    """Returns prepared replies in order, and raises any that are exceptions."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, run, step, model, system, user, image=None):
        self.prompts.append(user)
        with run.span(step, "llm", model) as span:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            span.input_tokens, span.output_tokens, span.cost_usd = 100, 50, 0.001
            return reply


@pytest.fixture
def runner():
    return LocalRunner()


@pytest.fixture
def fake_llm():
    return FakeLLM
