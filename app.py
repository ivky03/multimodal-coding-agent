"""Streamlit interface. Start it with: streamlit run app.py"""
import io
import os
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from coding_agent import ui
from coding_agent.evals import CASES, run_evals
from coding_agent.llm import LLM, LLMError
from coding_agent.pipeline import solve
from coding_agent.pricing import SOLVER_MODELS, VISION_MODELS
from coding_agent.sandbox import DockerSandbox, E2BSandbox, SandboxError
from coding_agent.tracing import DEFAULT_DB, TraceStore

PAGES = ["Solve", "Traces", "Costs", "Evals"]
RUN_STATUS = {"ok": "Passed", "failed": "Code failed", "error": "Stopped by an error", "stopped": "Cancelled", "running": "Running"}
STEP_PROBLEM = {"ok": "", "failed": "Code failed", "error": "Error"}
EXAMPLES = {
    "Longest substring without repeats": "Given a string, return the length of the longest substring without repeating "
                                         "characters. Example: 'abcabcbb' gives 3.",
    "Merge overlapping meetings": "Given a list of meetings as [start, end] pairs, merge the ones that overlap and return "
                                  "them sorted. Example: [[1,3],[2,6],[8,10]] gives [[1,6],[8,10]].",
    "Solve a Sudoku board": "Solve a 9x9 Sudoku given as a list of 9 strings, with '.' for empty cells. Print the solved board.",
}
FREE_NOTE = "Estimates at list price. On the free Groq and Gemini plans you pay nothing."

load_dotenv()
st.set_page_config(page_title="Coding Agent Lab", page_icon=":material/terminal:", layout="wide")
store = TraceStore(os.getenv("TRACE_DB", DEFAULT_DB))


def money(value: float) -> str:
    return "$0" if not value else f"${value:,.2f}" if value >= 1 else f"${value:.5f}"


def short(model: str) -> str:
    return model.split("/")[-1]


def clip(label: str, length: int) -> str:
    label = " ".join(label.split())
    return label if len(label) <= length else label[:length - 1].rstrip() + "…"


def when(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%d %b, %H:%M")


@st.cache_data(ttl=20, show_spinner=False)
def docker_available() -> bool:
    return DockerSandbox.available()


def go(page: str) -> None:
    st.session_state.page = page


def open_trace(run_id: str) -> None:
    st.session_state.page, st.session_state.run_id = "Traces", run_id


def top_bar() -> tuple[str, dict]:
    page = st.session_state.setdefault("page", "Solve")
    with st.container(key="topbar", horizontal=True, vertical_alignment="center"):
        st.html(ui.brand(), width="content")
        for name in PAGES:
            st.button(name, key=f"nav_{name}", type="tertiary", on_click=go, args=(name,))
        st.space("stretch")
        with st.popover("API keys", icon=":material/key:"):
            st.caption("Read from `.env`. Anything typed here is used for this session only.")
            keys = {name: st.text_input(name, type="password", placeholder="Set in .env" if os.getenv(env) else "Not set")
                    or os.getenv(env, "")
                    for name, env in (("Groq", "GROQ_API_KEY"), ("Gemini", "GEMINI_API_KEY"), ("E2B", "E2B_API_KEY"))}
    st.html(f"<style>.st-key-topbar .st-key-nav_{page} button "
            "{color:var(--ink);font-weight:600;border-radius:0;box-shadow:0 2px 0 var(--teal)}</style>")
    return page, keys


def get_sandbox(keys: dict):
    if keys["E2B"]:
        return E2BSandbox(keys["E2B"])
    if docker_available():
        return DockerSandbox()
    return None


def ready(keys: dict, sandbox) -> bool:
    if not keys["Groq"]:
        st.warning("Add a Groq API key to `.env` or under API keys.")
    if not sandbox:
        st.warning("Code needs a sandbox to run in. Start Docker Desktop or add an E2B API key.")
    return bool(keys["Groq"] and sandbox)


def step_items(spans: pd.DataFrame) -> list[dict]:
    items = []
    for s in spans.itertuples():
        note = f"{s.latency_ms / 1000:.2f}s"
        if s.kind == "llm":
            note += ", price unknown" if pd.isna(s.cost_usd) else f", {money(s.cost_usd)}"
        items.append({"name": s.name, "who": short(s.model), "note": note, "kind": s.kind,
                      "problem": STEP_PROBLEM.get(s.status, s.status)})
    return items


def read_upload(upload) -> bytes | None:
    """Return the image as a PNG of sensible size, or None if it cannot be opened."""
    try:
        picture = Image.open(upload).convert("RGBA")
        picture.thumbnail((2000, 2000))
        flat = Image.new("RGB", picture.size, "white")  # transparent areas would turn black otherwise
        flat.paste(picture, mask=picture.getchannel("A"))
        buffer = io.BytesIO()
        flat.save(buffer, "PNG")
        return buffer.getvalue()
    except (OSError, Image.DecompressionBombError):
        return None


def use_example(problem: str) -> None:
    st.session_state.problem = problem


def solve_page(keys: dict) -> None:
    sandbox = get_sandbox(keys)
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.title("Solve a problem")
        is_ready = ready(keys, sandbox)
        with st.container(key="composer"):
            text = st.text_area("Describe it", key="problem", height=150, placeholder="Paste or type a coding problem").strip()
            upload = st.file_uploader("Or add a screenshot", type=["png", "jpg", "jpeg"],
                                      help="With both, your text is treated as extra instructions.")
            if upload:
                st.image(upload)
            solver = st.selectbox("Written by", SOLVER_MODELS, format_func=short)
            with st.expander("More options"):
                vision = st.selectbox("Screenshots read by", VISION_MODELS)
                repairs = st.slider("Repairs allowed if the code fails", 0, 3, 2)
            clicked = st.button("Solve", type="primary", disabled=not is_ready, width="stretch")
        if sandbox:
            st.caption(f"Runs in {sandbox.name} with no internet access, for 30 seconds at most.")
        if not text and not upload:
            with st.container(key="examples", gap="small"):
                st.caption("Or try one of these")
                for name, problem in EXAMPLES.items():
                    st.button(name, type="tertiary", on_click=use_example, args=(problem,))
    with right:
        if clicked:
            run_solver(keys, sandbox, text, upload, solver, vision, repairs)
        if solution := st.session_state.get("solution"):
            show_solution(solution)
        elif not clicked:
            st.html(ui.empty("Your solution will appear here",
                             "One model writes the code, a sandbox runs it, and the model repairs it if it fails. "
                             "Every step is timed and priced."))


def run_solver(keys, sandbox, text, upload, solver, vision, repairs) -> None:
    st.session_state.pop("solution", None)
    if not text and not upload:
        st.warning("Describe a problem or add a screenshot first.")
        return
    if upload and not keys["Gemini"]:
        st.warning("Reading screenshots needs a Gemini API key.")
        return
    image = read_upload(upload) if upload else None
    if upload and not image:
        st.error("That image could not be opened.")
        return
    area = st.empty()
    with area.status("Working", expanded=True) as status:
        try:
            st.session_state.solution = solve(store, LLM(keys["Groq"], keys["Gemini"]), sandbox, text, image,
                                              solver, vision, repairs, notify=st.write)
        except (LLMError, SandboxError) as e:
            status.update(label="Stopped", state="error")
            st.error(str(e))
            return
    area.empty()


def show_solution(solution) -> None:
    spans = store.spans(solution.run_id)
    seconds = (spans.latency_ms + spans.wait_ms).sum() / 1000
    repairs = solution.attempts - 1
    if solution.result.ok:
        after = f" after {repairs} repair{'s' * (repairs > 1)}," if repairs else ""
        st.html(ui.verdict(f"Ran cleanly{after} in {seconds:.1f} seconds", True))
    else:
        st.html(ui.verdict("The code still fails", False))
    st.html(ui.steps(step_items(spans)))
    code, output, why, problem = st.tabs(["Code", "Output", "Explanation", "Problem"])
    code.code(solution.code, language="python", height=460)
    output.code(solution.result.summary(), language=None)
    why.markdown(solution.explanation or "No explanation available.")
    for warning in solution.warnings:
        why.warning(warning)
    problem.text(solution.problem)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html(ui.facts([("estimated cost", money(spans.cost_usd.sum())),
                          ("tokens", f"{spans.input_tokens.sum() + spans.output_tokens.sum():,}")]), width="content")
        st.space("stretch")
        st.button("Open the trace", on_click=open_trace, args=(solution.run_id,))


def traces_page() -> None:
    st.title("Traces")
    st.html(ui.lead("The full record of each run: every model call and every code run, in order."))
    runs = store.runs()
    if runs.empty:
        st.html(ui.empty("No runs yet", "Solve a problem and its trace will show up here."))
        return
    left, right = st.columns([4, 8], gap="large")
    with left:
        source = st.segmented_control("Show", ["All", "Solve", "Evals"], default="All", label_visibility="collapsed")
        listed = runs if source in (None, "All") else runs[runs.source == {"Solve": "app", "Evals": "eval"}[source]]
        chosen = st.session_state.get("run_id")
        if chosen not in set(runs.id):
            chosen = (listed if len(listed) else runs).iloc[0].id
        limit = st.session_state.setdefault("run_limit", 25)
        with st.container(height=620, border=False, gap=None):
            if listed.empty:
                st.caption("Nothing here yet.")
            for run in listed.head(limit).itertuples():
                label = clip(run.label, 40).translate({ord(c): "\\" + c for c in "\\`*_[]$:#<>~"})
                status = "" if run.status == "ok" else f", :red[{RUN_STATUS[run.status].lower()}]"
                st.button(f"**{label}**  \n:gray[{short(run.solver_model)}, {when(run.started_at)}]{status}", key=f"run_{run.id}",
                          width="stretch", on_click=open_trace, args=(run.id,))
            if len(listed) > limit:
                st.button("Show more", type="tertiary", on_click=lambda: st.session_state.update(run_limit=limit + 25))
        st.html(f"<style>.st-key-run_{chosen} button, .st-key-run_{chosen} button:hover {{background:var(--tint)}}</style>")
    with right, st.container(key="detail"):
        show_trace(runs[runs.id == chosen].iloc[0])


def show_trace(run) -> None:
    st.html(ui.verdict(clip(run.label, 80), True))
    seconds = "Running" if pd.isna(run.duration_ms) else f"{run.duration_ms / 1000:.1f}s"
    st.html(ui.facts([("result", RUN_STATUS[run.status]), ("total time", seconds), ("estimated cost", money(run.cost_usd)),
                      ("tokens", f"{run.tokens:,}"), ("model calls", str(run.llm_calls))]))
    spans = store.spans(run.id)
    if spans.empty:
        st.caption("This run has no recorded steps.")
        return
    spans["Step"] = [f"{i}. {name}" for i, name in enumerate(spans.name, 1)]
    spans["Type"] = spans.kind.map({"llm": "Model call", "sandbox": "Code run"})
    spans["start"] = spans.started_at - run.started_at
    spans["end"] = spans.start + (spans.latency_ms + spans.wait_ms) / 1000
    spans["seconds"] = spans.latency_ms / 1000
    st.altair_chart(alt.Chart(spans).mark_bar(size=14, cornerRadius=3).encode(
        y=alt.Y("Step:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False, labelPadding=10)),
        x=alt.X("start:Q", title="Seconds since the start", axis=alt.Axis(gridColor="#e6ecea", tickCount=6, domain=False)), x2="end:Q",
        color=alt.Color("Type:N", scale=alt.Scale(domain=["Model call", "Code run"], range=[ui.TEAL, ui.ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Step", "Type", "model", alt.Tooltip("seconds", format=".2f"), "input_tokens", "output_tokens",
                 alt.Tooltip("cost_usd", format="$.5f"), "status"],
    ).properties(height=alt.Step(30), background="#ffffff"))
    for span in spans.itertuples():
        facts = [short(span.model), f"{span.seconds:.2f}s"]
        if span.kind == "llm":
            facts.append(f"{span.input_tokens:,} in, {span.output_tokens:,} out")
            facts.append("price unknown" if pd.isna(span.cost_usd) else money(span.cost_usd))
        if span.wait_ms:
            facts.append(f"waited {span.wait_ms / 1000:.0f}s for the rate limit")
        problem = STEP_PROBLEM.get(span.status, span.status)
        with st.expander(f"**{span.Step}**  :gray[{',  '.join(facts)}]".replace("$", r"\$") + (f"  :red[{problem}]" if problem else "")):
            if span.error:
                st.error(span.error)
            sent, received = st.tabs(["Code" if span.kind == "sandbox" else "Prompt", "Output" if span.kind == "sandbox" else "Answer"])
            sent.code(span.input, language="python" if span.kind == "sandbox" else None, wrap_lines=True, height=340)
            received.code(span.output or "(nothing)", language=None, wrap_lines=True, height=340)


def costs_page() -> None:
    st.title("Costs")
    st.html(ui.lead(FREE_NOTE))
    calls = store.llm_calls()
    if calls.empty:
        st.html(ui.empty("No model calls yet", "Solve a problem and its cost will show up here."))
        return
    with st.container(horizontal=True, gap="medium"):
        period = st.segmented_control("Period", ["All time", "30 days", "7 days", "24 hours"], default="All time")
        source = st.segmented_control("From", ["Everything", "Solve", "Evals"], default="Everything")
    days = {"24 hours": 1, "7 days": 7, "30 days": 30}.get(period)
    if days:
        calls = calls[calls.started_at >= datetime.now().timestamp() - days * 86400]
    if source in ("Solve", "Evals"):
        calls = calls[calls.source == {"Solve": "app", "Evals": "eval"}[source]]
    if calls.empty:
        st.html(ui.empty("Nothing in this view", "Choose a longer period or a different source."))
        return
    runs, total = calls.run_id.nunique(), calls.cost_usd.sum()
    st.html(ui.facts([("estimated total", money(total)), ("per run", money(total / runs)),
                      ("per 1,000 runs", money(total / runs * 1000)), ("runs", f"{runs:,}"), ("model calls", f"{len(calls):,}"),
                      ("tokens", f"{calls.input_tokens.sum() + calls.output_tokens.sum():,}")], lead_first=True))
    unpriced = ((calls.cost_usd.isna()) & (calls.status == "ok")).sum()
    if unpriced:
        st.warning(f"{unpriced} call(s) have no known price and are not counted.")

    st.header("By model")
    st.html(cost_table(calls, "model", "Model"))
    st.header("By step")
    st.html(cost_table(calls, "name", "Step"))
    daily = calls.assign(day=calls.started_at.map(lambda t: datetime.fromtimestamp(t).strftime("%Y-%m-%d"))) \
        .groupby("day", as_index=False).cost_usd.sum()
    if len(daily) > 1:
        st.header("By day")
        st.altair_chart(alt.Chart(daily).mark_bar(color=ui.TEAL, size=18, cornerRadiusEnd=3).encode(
            x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("cost_usd:Q", title=None, axis=alt.Axis(format="$.4f", gridColor="#e6ecea", domain=False)),
            tooltip=["day", alt.Tooltip("cost_usd", format="$.5f")]).properties(height=220))


def cost_table(calls: pd.DataFrame, column: str, title: str) -> str:
    groups = sorted(calls.groupby(column), key=lambda g: -g[1].cost_usd.sum())
    largest = max(g.cost_usd.sum() for _, g in groups)
    rows = []
    for name, g in groups:
        typical = g[g.status == "ok"].latency_ms.median()
        rows.append([short(name), ui.bar(g.cost_usd.sum(), largest, money(g.cost_usd.sum())), f"{len(g):,}",
                     f"{g.input_tokens.sum():,}", f"{g.output_tokens.sum():,}",
                     "–" if pd.isna(typical) else f"{typical / 1000:.2f}s", (g.status == "error").sum()])
    return ui.table([title, "Estimated cost", "Calls", "Tokens in", "Tokens out", "Median time", "Failed calls"], rows)


def evals_page(keys: dict) -> None:
    st.title("Evals")
    st.html(ui.lead("An exam for AI models. Each one solves the same problems, and its code is graded by hidden tests it never sees."))
    results = store.eval_results()
    with st.expander("Run a new exam", expanded=results.empty):
        sandbox = get_sandbox(keys)
        is_ready = ready(keys, sandbox)
        models = st.pills("Models", SOLVER_MODELS, selection_mode="multi", default=SOLVER_MODELS[:2], format_func=short)
        titles = {case["title"]: case for case in CASES}
        chosen = st.pills("Problems", list(titles), selection_mode="multi", default=list(titles))
        st.caption(f"At least {len(models) * len(chosen)} model calls. Free plan limits may slow it down.")
        if st.button("Run the exam", type="primary", disabled=not (is_ready and models and chosen)):
            progress = st.progress(0.0)
            try:
                run_evals(store, LLM(keys["Groq"], keys["Gemini"]), sandbox, models, [titles[t] for t in chosen],
                          progress=lambda done, total, label: progress.progress(done / total, f"{label} ({done} of {total})"))
                progress.empty()
            except SandboxError as e:
                st.error(str(e))
            results = store.eval_results()
    with st.expander("How to read the results"):
        st.markdown(
            "- **Pass rate**: the share of problems where every hidden test passed.\n"
            "- **First try**: how often the code ran cleanly without a repair.\n"
            "- **Cost per solved problem**: total cost divided by problems passed. It shows which model gives the most for the money.\n"
            "- **Not graded**: the API call failed, for example on a rate limit. That says nothing about the model, so it is "
            "left out of the pass rate.\n\n"
            "Answers vary between runs, and eight problems is a small exam. Small differences may be luck.")
    if results.empty:
        st.html(ui.empty("No results yet", "Run the exam above to compare models."))
        return
    batches = results.groupby("batch_id").created_at.min().sort_values(ascending=False)
    batch = batches.index[0]
    if len(batches) > 1:
        batch = st.selectbox("Results from", batches.index, format_func=lambda b: f"{when(batches[b])} ({b})", width=320)
    results = results[results.batch_id == batch]

    board = []
    for model, group in results.groupby("model"):
        graded = group[group.outcome != "error"]
        passed = int((graded.outcome == "pass").sum())
        board.append({"model": model, "passed": passed, "graded": len(graded), "rate": passed / len(graded) if len(graded) else None,
                      "first": (graded.attempts == 1).mean() if len(graded) else None,
                      "seconds": graded.llm_ms.mean() / 1000 if len(graded) else None, "cost": group.cost_usd.sum(),
                      "each": group.cost_usd.sum() / passed if passed else None, "errors": len(group) - len(graded)})
    board.sort(key=lambda r: (-(r["rate"] if r["rate"] is not None else -1), r["each"] or float("inf")))
    dearest = max((r["each"] or 0 for r in board), default=0)
    st.header("Ranking")
    st.html(ui.table(
        ["Model", "Pass rate", "Cost per solved problem", "First try", "Time per problem", "Total cost", "Not graded"],
        [[short(r["model"]),
          "–" if r["rate"] is None else ui.bar(r["rate"], 1, f"{r['passed']} of {r['graded']}"),
          "–" if r["each"] is None else ui.bar(r["each"], dearest, money(r["each"])),
          "–" if r["first"] is None else f"{r['first']:.0%}",
          "–" if r["seconds"] is None else f"{r['seconds']:.1f}s", money(r["cost"]), r["errors"]] for r in board]))

    st.header("Problem by problem")
    names = {case["id"]: case["title"] for case in CASES}
    labels = {"pass": "Pass", "fail": "Fail", "error": "Not graded"}
    outcomes = {(r.case_id, r.model): r.outcome for r in results.itertuples()}
    order = [r["model"] for r in board]
    st.html(ui.table(["Problem", *map(short, order)], [
        [names.get(case, case), *(ui.mark(outcomes[case, m], labels[outcomes[case, m]]) if (case, m) in outcomes else "–" for m in order)]
        for case in dict.fromkeys(results.case_id)]))
    misses = results[results.outcome != "pass"]
    if len(misses):
        st.header("What went wrong")
    for miss in misses.itertuples():
        with st.expander(f"**{names.get(miss.case_id, miss.case_id)}**  :gray[{short(miss.model)}, "
                         f"{miss.tests_passed} of {miss.tests_total} hidden tests passed]"):
            st.text(miss.detail)
            st.button("Open the trace", key=f"miss_{miss.id}", on_click=open_trace, args=(miss.run_id,))
    st.caption(FREE_NOTE)


st.html(ui.CSS)
page, api_keys = top_bar()
if page == "Solve":
    solve_page(api_keys)
elif page == "Traces":
    traces_page()
elif page == "Costs":
    costs_page()
else:
    evals_page(api_keys)
