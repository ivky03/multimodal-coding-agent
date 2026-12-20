"""Opens every page, empty and with data, without calling any real service."""
import pytest
from streamlit.testing.v1 import AppTest

from coding_agent import ui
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
    app.button(key=f"nav_{page}").click().run()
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
    shown = " ".join(h.proto.body for h in open_page(app, page).get("html"))
    assert "Nothing" not in shown and "No " not in shown.split("</style>")[-1]
    assert {"Traces": "Trapped rain water", "Costs": "Write code", "Evals": "Not graded"}[page] in shown


def test_html_helpers_escape_their_input():
    assert "<script>" not in ui.table(["<script>"], [["<script>", ui.bar(1, 2, "<script>")]]) + ui.verdict("<script>", True)


def test_example_fills_the_problem_box(app):
    open_page(app, "Solve")
    next(b for b in app.button if b.label == "Solve a Sudoku board").click().run()
    assert not app.exception and "Sudoku" in app.text_area[0].value
