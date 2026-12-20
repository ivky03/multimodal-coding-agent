"""Streamlit interface. Start it with: streamlit run app.py"""
import io
import os
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from coding_agent.evals import CASES, run_evals
from coding_agent.llm import LLM, LLMError
from coding_agent.pipeline import solve
from coding_agent.pricing import SOLVER_MODELS, VISION_MODELS
from coding_agent.sandbox import DockerSandbox, E2BSandbox, SandboxError
from coding_agent.tracing import DEFAULT_DB, TraceStore

BLUE, ORANGE = "#257de0", "#f47230"
STATUS = {"ok": "✅ ok", "failed": "❌ code failed", "error": "⚠️ error", "stopped": "⏹ stopped", "running": "⏳ running"}
FREE_NOTE = "Costs are estimates at list price. On the free Groq and Gemini plans you pay $0."

load_dotenv()
st.set_page_config(page_title="Coding Agent Lab", page_icon="🧪", layout="wide")
store = TraceStore(os.getenv("TRACE_DB", DEFAULT_DB))


def money(value: float) -> str:
    return "$0" if not value else f"${value:,.2f}" if value >= 1 else f"${value:.5f}"


def when(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%d %b %H:%M:%S")


@st.cache_data(ttl=20, show_spinner=False)
def docker_available() -> bool:
    return DockerSandbox.available()


def bar_chart(data: pd.DataFrame, category: str, value: str, title: str, axis_format: str):
    """Horizontal single-colour bars, largest first, with the value at the end of each bar."""
    base = alt.Chart(data, title=title).encode(
        y=alt.Y(f"{category}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=None, axis=alt.Axis(format=axis_format, tickCount=4, gridColor="#ececec"),
                scale=alt.Scale(domainMin=0, padding=40)),
        tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", format=axis_format)],
    )
    bars = base.mark_bar(color=BLUE, size=18, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=5, color="#191919").encode(text=alt.Text(f"{value}:Q", format=axis_format))
    return (bars + labels).properties(height=alt.Step(34))


def sidebar() -> tuple[str, dict]:
    with st.sidebar:
        st.title("🧪 Coding Agent Lab")
        page = st.radio("Page", ["Solve", "Traces", "Costs", "Evals"], label_visibility="collapsed")
        st.divider()
        with st.expander("API keys", expanded=not os.getenv("GROQ_API_KEY")):
            st.caption("Read from .env. Anything typed here is used for this session only.")
            keys = {name: st.text_input(f"{name} key", type="password", placeholder="from .env" if os.getenv(env) else "")
                    or os.getenv(env, "")
                    for name, env in (("Groq", "GROQ_API_KEY"), ("Gemini", "GEMINI_API_KEY"), ("E2B", "E2B_API_KEY"))}
    return page, keys


def get_sandbox(keys: dict):
    if keys["E2B"]:
        return E2BSandbox(keys["E2B"])
    if docker_available():
        return DockerSandbox()
    return None


def ready(keys: dict, sandbox) -> bool:
    if not keys["Groq"]:
        st.warning("Add a Groq API key to `.env` or in the sidebar.")
    if not sandbox:
        st.warning("Code needs a sandbox to run in. Start Docker Desktop or add an E2B API key.")
    return bool(keys["Groq"] and sandbox)


def solve_page(keys: dict) -> None:
    st.header("Solve a coding problem")
    sandbox = get_sandbox(keys)
    is_ready = ready(keys, sandbox)
    left, right = st.columns([3, 2])
    text = left.text_area("Describe the problem", height=180,
                          placeholder="Example: find the longest substring without repeating characters.")
    upload = right.file_uploader("Or upload an image of it", type=["png", "jpg", "jpeg"],
                                 help="You can use both: the text is then treated as extra instructions.")
    if upload:
        right.image(upload, width=260)
    a, b, c = st.columns(3)
    solver = a.selectbox("Model that writes the code", SOLVER_MODELS)
    vision = b.selectbox("Model that reads images", VISION_MODELS)
    repairs = c.slider("Repair attempts if the code fails", 0, 3, 2)
    if sandbox:
        st.caption(f"Code runs in {sandbox.name}, with no internet access and a 30-second limit.")

    if st.button("Solve", type="primary", disabled=not is_ready):
        st.session_state.pop("solution", None)
        if not text.strip() and not upload:
            st.warning("Describe a problem or upload an image first.")
            return
        if upload and not keys["Gemini"]:
            st.warning("Reading images needs a Gemini API key.")
            return
        image = None
        if upload:
            try:
                picture = Image.open(upload).convert("RGBA")
                picture.thumbnail((2000, 2000))
                flat = Image.new("RGB", picture.size, "white")  # transparent areas would turn black otherwise
                flat.paste(picture, mask=picture.getchannel("A"))
                buffer = io.BytesIO()
                flat.save(buffer, "PNG")
                image = buffer.getvalue()
            except (OSError, Image.DecompressionBombError):
                st.error("That image could not be opened.")
                return
        with st.status("Working", expanded=True) as status:
            try:
                st.session_state.solution = solve(store, LLM(keys["Groq"], keys["Gemini"]), sandbox, text.strip(), image,
                                                  solver, vision, repairs, notify=st.write)
                status.update(label="Finished", state="complete", expanded=False)
            except (LLMError, SandboxError) as e:
                status.update(label="Stopped", state="error")
                st.error(str(e))

    solution = st.session_state.get("solution")
    if not solution:
        return
    spans = store.spans(solution.run_id)
    if solution.result.ok:
        st.success("The code ran without errors." + (f" It needed {solution.attempts - 1} repair(s)." if solution.attempts > 1 else ""))
    else:
        st.error("The code still fails after all repair attempts.")
    for column, (label, value) in zip(st.columns(4), (
            ("Estimated cost", money(spans.cost_usd.sum())), ("Tokens", f"{spans.input_tokens.sum() + spans.output_tokens.sum():,}"),
            ("Model calls", (spans.kind == "llm").sum()), ("Code runs", solution.attempts))):
        column.metric(label, value)
    code_tab, output_tab, why_tab, problem_tab = st.tabs(["Code", "Output", "Explanation", "Problem"])
    code_tab.code(solution.code, language="python")
    output_tab.code(solution.result.summary(), language=None)
    why_tab.markdown(solution.explanation or "No explanation available.")
    for warning in solution.warnings:
        why_tab.warning(warning)
    problem_tab.text(solution.problem)
    st.caption(f"Trace {solution.run_id}. Open the Traces page to see every step.")


def traces_page() -> None:
    st.header("Traces")
    st.caption("A trace is the full record of one run: every model call and every code run, in order.")
    runs = store.runs()
    if runs.empty:
        st.info("No runs yet. Solve a problem first.")
        return
    table = pd.DataFrame({
        "Time": runs.started_at.map(when), "Source": runs.source, "Problem": runs.label, "Model": runs.solver_model,
        "Status": runs.status.map(STATUS), "Seconds": runs.duration_ms / 1000, "Model calls": runs.llm_calls,
        "Tokens": runs.tokens, "Est. cost": runs.cost_usd,
    })
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", height=300,
                         column_config={"Seconds": st.column_config.NumberColumn(format="%.1f"),
                                        "Est. cost": st.column_config.NumberColumn(format="$%.5f")})
    chosen = event.selection.rows[0] if event.selection.rows else 0
    run = runs.iloc[chosen]
    st.subheader(run.label)
    st.caption("Select a row above to open another run.")
    spans = store.spans(run.id)
    if spans.empty:
        st.info("This run has no recorded steps.")
        return
    spans["Step"] = [f"{i}. {name}" for i, name in enumerate(spans.name, 1)]
    spans["Type"] = spans.kind.map({"llm": "Model call", "sandbox": "Code run"})
    spans["start"] = spans.started_at - run.started_at
    spans["end"] = spans.start + (spans.latency_ms + spans.wait_ms) / 1000
    spans["seconds"] = spans.latency_ms / 1000
    st.altair_chart(alt.Chart(spans, title="Timeline (seconds since the start)").mark_bar(size=16, cornerRadius=4).encode(
        y=alt.Y("Step:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("start:Q", title=None, axis=alt.Axis(gridColor="#ececec")), x2="end:Q",
        color=alt.Color("Type:N", scale=alt.Scale(domain=["Model call", "Code run"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Step", "Type", "model", alt.Tooltip("seconds", format=".2f"), "input_tokens", "output_tokens",
                 alt.Tooltip("cost_usd", format="$.5f"), "status"],
    ).properties(height=alt.Step(34)))
    for span in spans.itertuples():
        facts = [span.model, f"{span.seconds:.2f}s"]
        if span.kind == "llm":
            facts.append(f"{span.input_tokens:,} in / {span.output_tokens:,} out")
            facts.append("price unknown" if pd.isna(span.cost_usd) else money(span.cost_usd))
        if span.wait_ms:
            facts.append(f"waited {span.wait_ms / 1000:.0f}s for the rate limit")
        with st.expander(f"{STATUS[span.status][0]} {span.Step} · " + " · ".join(facts).replace("$", r"\$")):
            if span.error:
                st.error(span.error)
            before, after = st.columns(2)
            before.caption("Input")
            before.code(span.input, language="python" if span.kind == "sandbox" else None, wrap_lines=True, height=350)
            after.caption("Output")
            after.code(span.output or "(nothing)", language=None, wrap_lines=True, height=350)


def costs_page() -> None:
    st.header("Costs")
    st.caption(FREE_NOTE)
    calls = store.llm_calls()
    if calls.empty:
        st.info("No model calls yet. Solve a problem first.")
        return
    a, b = st.columns(2)
    period = a.selectbox("Period", ["All time", "Last 24 hours", "Last 7 days", "Last 30 days"])
    source = b.selectbox("Source", ["All", "Solve page", "Evals"])
    days = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30}.get(period)
    if days:
        calls = calls[calls.started_at >= datetime.now().timestamp() - days * 86400]
    if source != "All":
        calls = calls[calls.source == {"Solve page": "app", "Evals": "eval"}[source]]
    if calls.empty:
        st.info("No model calls match these filters.")
        return
    runs, total = calls.run_id.nunique(), calls.cost_usd.sum()
    for column, (label, value) in zip(st.columns(5), (
            ("Estimated cost", money(total)), ("Average per run", money(total / runs)),
            ("Per 1,000 runs", money(total / runs * 1000)), ("Model calls", f"{len(calls):,}"),
            ("Tokens", f"{calls.input_tokens.sum() + calls.output_tokens.sum():,}"))):
        column.metric(label, value)
    unpriced = calls[calls.cost_usd.isna() & (calls.status == "ok")]
    if len(unpriced):
        st.warning(f"{len(unpriced)} call(s) have no known price and are not counted.")
    calls["day"] = calls.started_at.map(lambda t: datetime.fromtimestamp(t).strftime("%Y-%m-%d"))
    left, right = st.columns(2)
    left.altair_chart(bar_chart(calls.groupby("model", as_index=False).cost_usd.sum(), "model", "cost_usd", "Cost by model", "$.5f"))
    right.altair_chart(bar_chart(calls.groupby("name", as_index=False).cost_usd.sum(), "name", "cost_usd", "Cost by step", "$.5f"))
    daily = calls.groupby("day", as_index=False).cost_usd.sum()
    if len(daily) > 1:
        st.altair_chart(alt.Chart(daily, title="Cost by day").mark_bar(color=BLUE, size=18, cornerRadiusEnd=4).encode(
            x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("cost_usd:Q", title=None, axis=alt.Axis(format="$.4f", gridColor="#ececec")),
            tooltip=["day", alt.Tooltip("cost_usd", format="$.5f")]).properties(height=220))
    st.subheader("Details by model")
    ok = calls[calls.status == "ok"]
    details = calls.groupby("model").agg(Calls=("id", "count"), Input=("input_tokens", "sum"),
                                         Output=("output_tokens", "sum"), Cost=("cost_usd", "sum"))
    details["Median seconds"] = ok.groupby("model").latency_ms.median() / 1000
    details["Failed calls"] = (calls.status == "error").groupby(calls.model).sum()
    st.dataframe(details.reset_index().rename(columns={"model": "Model", "Input": "Input tokens", "Output": "Output tokens",
                                                       "Cost": "Est. cost"}), hide_index=True,
                 column_config={"Est. cost": st.column_config.NumberColumn(format="$%.5f"),
                                "Median seconds": st.column_config.NumberColumn(format="%.2f")})


def evals_page(keys: dict) -> None:
    st.header("Evals")
    with st.expander("New to evals? Start here"):
        st.markdown(
            "An **eval** is an exam for an AI model. Every model gets the same problems, and its code is graded by "
            "**hidden tests** it never sees.\n\n"
            "- **Pass rate**: the share of problems where every hidden test passed. Higher is better.\n"
            "- **First-try rate**: how often its code ran cleanly without a repair.\n"
            "- **Cost per solved problem**: total cost divided by problems passed. This shows which model gives the most for the money.\n"
            "- **Error**: the API call failed, for example on a rate limit. That says nothing about the model, so it is left out of the pass rate.\n\n"
            "Answers vary between runs, and eight problems is a small exam. Small differences may be luck.")
    sandbox = get_sandbox(keys)
    is_ready = ready(keys, sandbox)
    models = st.multiselect("Models to compare", SOLVER_MODELS, default=SOLVER_MODELS[:2])
    titles = {case["title"]: case for case in CASES}
    chosen = st.multiselect("Problems", list(titles), default=list(titles))
    st.caption(f"This makes at least {len(models) * len(chosen)} model calls. Free limits may slow it down.")
    if st.button("Run evals", type="primary", disabled=not (is_ready and models and chosen)):
        bar = st.progress(0.0)
        try:
            run_evals(store, LLM(keys["Groq"], keys["Gemini"]), sandbox, models, [titles[t] for t in chosen],
                      progress=lambda done, total, label: bar.progress(done / total, f"{label} ({done}/{total})"))
            bar.empty()
        except SandboxError as e:
            st.error(str(e))

    results = store.eval_results()
    if results.empty:
        st.info("No results yet. Run the evals to see a comparison.")
        return
    batches = results.groupby("batch_id").created_at.min().sort_values(ascending=False)
    batch = st.selectbox("Results from", batches.index, format_func=lambda b: f"{when(batches[b])} ({b})")
    results = results[results.batch_id == batch]
    rows = []
    for model, group in results.groupby("model"):
        graded = group[group.outcome != "error"]
        passed = (graded.outcome == "pass").sum()
        rows.append({
            "Model": model, "Passed": f"{passed}/{len(graded)}", "Pass rate": passed / len(graded) if len(graded) else None,
            "First-try rate": (graded.attempts == 1).mean() if len(graded) else None,
            "Avg. model seconds": graded.llm_ms.mean() / 1000 if len(graded) else None, "Est. cost": group.cost_usd.sum(),
            "Cost per solved": group.cost_usd.sum() / passed if passed else None, "Errors": len(group) - len(graded)})
    board = pd.DataFrame(rows).sort_values(["Pass rate", "Cost per solved"], ascending=[False, True])
    percent = st.column_config.NumberColumn(format="percent")
    dollars = st.column_config.NumberColumn(format="$%.5f")
    st.dataframe(board, hide_index=True, column_config={
        "Pass rate": percent, "First-try rate": percent, "Est. cost": dollars, "Cost per solved": dollars,
        "Avg. model seconds": st.column_config.NumberColumn(format="%.2f")})
    left, right = st.columns(2)
    scored = board.dropna(subset=["Pass rate"])
    if len(scored):
        left.altair_chart(bar_chart(scored, "Model", "Pass rate", "Pass rate", ".0%"))
    solved = board.dropna(subset=["Cost per solved"])
    if len(solved):
        right.altair_chart(bar_chart(solved, "Model", "Cost per solved", "Cost per solved problem", "$.5f"))
    st.subheader("Problem by problem")
    names = {case["id"]: case["title"] for case in CASES}
    icons = {"pass": "✅ pass", "fail": "❌ fail", "error": "⚠️ error"}
    grid = results.assign(Problem=results.case_id.map(lambda c: names.get(c, c)), mark=results.outcome.map(icons))
    st.dataframe(grid.pivot(index="Problem", columns="model", values="mark"))
    misses = results[results.outcome != "pass"]
    for miss in misses.itertuples():
        with st.expander(f"{icons[miss.outcome][0]} {miss.model} on {names.get(miss.case_id, miss.case_id)}: "
                         f"{miss.tests_passed}/{miss.tests_total} hidden tests"):
            st.text(miss.detail)
            st.caption(f"Trace {miss.run_id}")
    st.caption(FREE_NOTE)


page, api_keys = sidebar()
if page == "Solve":
    solve_page(api_keys)
elif page == "Traces":
    traces_page()
elif page == "Costs":
    costs_page()
else:
    evals_page(api_keys)
