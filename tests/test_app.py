"""Opens every page, empty and with data, without calling any real service."""
import pytest
from streamlit.testing.v1 import AppTest

from coding_agent.evals import CASES, run_evals
from coding_agent.llm import LLMError
from coding_agent.sandbox import DockerSandbox
from coding_agent.tracing import TraceStore


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DB", str(tmp_path / "t.db"))
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "E2B_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(DockerSandbox, "available", staticmethod(lambda: False))
    return AppTest.from_file("../app.py", default_timeout=30)


def open_page(app, page):
    app.run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    return app


@pytest.mark.parametrize("page", ["Solve", "Traces", "Costs", "Evals"])
def test_empty_pages(app, page):
    open_page(app, page)


def test_missing_setup_is_explained(app):
    messages = " ".join(w.value for w in open_page(app, "Solve").warning)
    assert "Groq" in messages and "sandbox" in messages


@pytest.mark.parametrize("page", ["Traces", "Costs", "Evals"])
def test_pages_with_data(app, page, tmp_path, runner, fake_llm):
    llm = fake_llm("```python\ndef trap(h): return 0\n```", LLMError("rate limit"))
    run_evals(TraceStore(tmp_path / "t.db"), llm, runner, ["a", "b"], [c for c in CASES if c["id"] == "rain_water"])
    assert open_page(app, page).dataframe
