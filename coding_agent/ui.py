"""Look and feel: the stylesheet and a few small HTML building blocks.

Everything passed to these helpers is escaped, unless it is already a `Raw` piece of HTML.
"""
from html import escape

TEAL, ORANGE = "#00866f", "#d9622b"  # model calls, code runs

CSS = """
<style>
:root { --ink:#14211d; --muted:#566761; --line:#d5dedb; --teal:#00866f; --tint:#e0efeb; --orange:#d9622b;
        --red:#b3261e; --mono:'IBM Plex Mono',monospace; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stMainBlockContainer"] { max-width:1240px; padding:1.4rem 2rem 5rem; }
h1 { font-size:2rem !important; letter-spacing:-.025em; padding:0 0 .4rem !important; }
h2 { font-size:1.15rem !important; letter-spacing:-.01em; padding:1.2rem 0 .3rem !important; }

/* top bar */
.st-key-topbar { border-bottom:1px solid var(--line); padding-bottom:.55rem; margin-bottom:1.3rem; }
.st-key-topbar .brand { font-weight:700; font-size:1.1rem; letter-spacing:-.02em; white-space:nowrap; margin-right:1.6rem; }
.st-key-topbar .brand i { display:inline-block; width:.55em; height:.95em; background:var(--orange); margin-left:.25em;
                          vertical-align:-.12em; }
.st-key-topbar [class*="st-key-nav_"] button { color:var(--muted); padding:.3rem .7rem; font-weight:500; }
.st-key-topbar [class*="st-key-nav_"] button:hover { color:var(--ink); }

/* panels */
.st-key-composer, .st-key-detail { background:#fff; border:1px solid var(--line); border-radius:8px; padding:1.2rem 1.3rem 1.3rem; }
.st-key-examples button { text-align:left; justify-content:flex-start; color:var(--teal); padding:.1rem 0; min-height:0; }

/* run list */
[class*="st-key-run_"] button { justify-content:flex-start; text-align:left; border:0; border-radius:6px; background:transparent;
                                padding:.5rem .7rem; }
[class*="st-key-run_"] button > div { width:100%; justify-content:flex-start; }
[class*="st-key-run_"] button p { font-size:.88rem; line-height:1.4; text-align:left; }
[class*="st-key-run_"] button:hover { background:#e8eeec; }

/* building blocks */
.lead { color:var(--muted); max-width:68ch; margin:0 0 .6rem; }
.steps { display:flex; gap:3px; overflow-x:auto; margin:.3rem 0 .9rem; }
.step { flex:1 0 112px; border-top:4px solid var(--teal); padding:.5rem .5rem 0 0; font-size:.85rem; line-height:1.4; }
.step.sandbox { border-color:var(--orange); }
.step.bad { border-top-style:dashed; border-color:var(--red); }
.step b { display:block; font-weight:600; }
.step span { color:var(--muted); display:block; font-size:.78rem; overflow-wrap:anywhere; }
.step .bad { color:var(--red); font-weight:600; }
.verdict { font-size:1.45rem; font-weight:700; letter-spacing:-.02em; margin:0 0 .5rem; }
.verdict.bad { color:var(--red); }
.facts { display:flex; flex-wrap:wrap; gap:.4rem 2.4rem; margin:.2rem 0 .8rem; align-items:flex-end; }
.facts:has(.big) { margin-top:1rem; }
.facts div { font-size:.82rem; color:var(--muted); }
.facts b { display:block; color:var(--ink); font-size:1.15rem; font-weight:600; font-variant-numeric:tabular-nums; }
.facts .big b { font-size:2.9rem; line-height:1.05; letter-spacing:-.04em; font-weight:700; }
.scroll { overflow-x:auto; }
table.t { width:100%; border-collapse:collapse; font-size:.9rem; font-variant-numeric:tabular-nums; }
.t th { text-align:right; font-weight:500; color:var(--muted); font-size:.8rem; padding:.45rem .8rem; border-bottom:1px solid var(--ink);
        white-space:nowrap; }
.t td { text-align:right; padding:.6rem .8rem; border-bottom:1px solid var(--line); white-space:nowrap; }
.t th:first-child, .t td:first-child { text-align:left; padding-left:0; font-weight:600; }
.t th.l { text-align:left; } .t th.c { text-align:center; }
.t .bar { display:flex; align-items:center; gap:.6rem; min-width:170px; }
.t .bar i { display:block; height:12px; background:var(--teal); border-radius:0 3px 3px 0; min-width:2px; }
.t .mark { display:block; text-align:center; border-radius:4px; padding:.28rem .6rem; font-weight:500; }
.t .pass { background:var(--tint); color:#00594a; }
.t .fail { background:#f9dfdc; color:#8c1c15; }
.t .error { background:#eceeed; color:#4d5a55; }
.empty { border:1px dashed #b4c2bd; border-radius:8px; padding:2.4rem 2rem; color:var(--muted); }
.empty b { display:block; color:var(--ink); font-size:1.1rem; margin-bottom:.3rem; }
@media (max-width:640px) { [data-testid="stMainBlockContainer"] { padding:3rem 1rem 4rem; }
  .st-key-topbar .brand { margin-right:.4rem; } .facts .big { flex-basis:100%; } }
</style>
"""


class Raw(str):
    """HTML that is already safe to show."""


def text(value) -> str:
    return value if isinstance(value, Raw) else escape(str(value))


def brand() -> str:
    return '<div class="brand">Coding Agent Lab<i></i></div>'


def lead(message: str) -> str:
    return f'<p class="lead">{text(message)}</p>'


def empty(title: str, message: str) -> str:
    return f'<div class="empty"><b>{text(title)}</b>{text(message)}</div>'


def verdict(message: str, good: bool) -> str:
    return f'<p class="verdict{"" if good else " bad"}">{text(message)}</p>'


def facts(items: list[tuple[str, str]], lead_first: bool = False) -> str:
    """A row of figures. With `lead_first`, the first one is shown large."""
    cells = (f'<div{" class=big" if lead_first and i == 0 else ""}><b>{text(value)}</b>{text(label)}</div>'
             for i, (label, value) in enumerate(items))
    return f'<div class="facts">{"".join(cells)}</div>'


def steps(items: list[dict]) -> str:
    """The path a run took, one block per step."""
    html = []
    for item in items:
        note = f'<span class="bad">{text(item["problem"])}</span>' if item["problem"] else ""
        html.append(f'<div class="step {text(item["kind"])}{" bad" if item["problem"] else ""}"><b>{text(item["name"])}</b>'
                    f'<span>{text(item["who"])}</span><span>{text(item["note"])}</span>{note}</div>')
    return f'<div class="steps">{"".join(html)}</div>'


def bar(value: float, largest: float, label: str) -> Raw:
    width = 100 * value / largest if largest else 0
    return Raw(f'<div class="bar"><i style="width:{width:.1f}px"></i>{text(label)}</div>')


def mark(outcome: str, label: str) -> Raw:
    return Raw(f'<span class="mark {text(outcome)}">{text(label)}</span>')


def table(headers: list[str], rows: list[list]) -> str:
    # Headings follow their column: numbers are right-aligned, bars start at the left, marks are centred.
    graphic = [next((c for c in column if isinstance(c, Raw)), "") for column in zip(*rows)] or [""] * len(headers)
    sides = ["l" if "class=\"bar" in g else "c" if g else "" for g in graphic]
    head = "".join(f'<th class="{side}">{text(h)}</th>' for h, side in zip(headers, sides))
    body = "".join("<tr>" + "".join(f"<td>{text(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table class="t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
