"""Records every run and every step inside it in a local SQLite file.

A *run* is one problem being solved. A *span* is one step of that run:
a model call or a sandbox execution.
"""
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "traces.db"
MAX_TEXT = 20_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, source TEXT, label TEXT, solver_model TEXT,
    started_at REAL, duration_ms REAL, status TEXT
);
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT REFERENCES runs(id),
    name TEXT, kind TEXT, model TEXT, started_at REAL, latency_ms REAL,
    wait_ms REAL DEFAULT 0, input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cost_usd REAL, status TEXT, error TEXT, input TEXT, output TEXT
);
CREATE INDEX IF NOT EXISTS spans_run ON spans(run_id);
CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, created_at REAL, model TEXT,
    case_id TEXT, outcome TEXT, tests_passed INTEGER, tests_total INTEGER,
    attempts INTEGER, detail TEXT, run_id TEXT REFERENCES runs(id)
);
"""


@dataclass
class Span:
    """Filled in by the code being traced, then saved when the step ends."""

    input: str = ""
    output: str = ""
    latency_ms: float | None = None  # set it to exclude time spent waiting on rate limits
    wait_ms: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    status: str = "ok"
    error: str = ""


class Run:
    def __init__(self, store: "TraceStore", run_id: str):
        self.store, self.id, self.status = store, run_id, "ok"

    @contextmanager
    def span(self, name: str, kind: str, model: str = ""):
        span, start = Span(), time.time()
        try:
            yield span
        except BaseException as e:
            span.status, span.error = "error", span.error or str(e) or type(e).__name__
            raise
        finally:
            latency = span.latency_ms if span.latency_ms is not None else (time.time() - start) * 1000
            self.store.execute(
                "INSERT INTO spans (run_id, name, kind, model, started_at, latency_ms, wait_ms, input_tokens,"
                " output_tokens, cost_usd, status, error, input, output) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.id, name, kind, model, start, latency, span.wait_ms, span.input_tokens, span.output_tokens,
                 span.cost_usd, span.status, span.error[:MAX_TEXT], span.input[:MAX_TEXT], span.output[:MAX_TEXT]),
            )


class TraceStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def execute(self, sql: str, params: tuple = ()) -> None:
        with self._connect() as db:
            db.execute(sql, params)

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with self._connect() as db:
            return pd.read_sql_query(sql, db, params=params)

    @contextmanager
    def run(self, source: str, label: str, solver_model: str):
        run, start = Run(self, uuid.uuid4().hex[:12]), time.time()
        self.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                     (run.id, source, label[:200], solver_model, start, None, "running"))
        try:
            yield run
        except Exception:
            run.status = "error"
            raise
        except BaseException:  # Streamlit's Stop button, Ctrl+C
            run.status = "stopped"
            raise
        finally:
            self.execute("UPDATE runs SET duration_ms=?, status=? WHERE id=?",
                         ((time.time() - start) * 1000, run.status, run.id))

    def runs(self) -> pd.DataFrame:
        return self.query(
            "SELECT r.*, COUNT(CASE WHEN s.kind='llm' THEN 1 END) AS llm_calls,"
            " COALESCE(SUM(s.input_tokens + s.output_tokens), 0) AS tokens,"
            " COALESCE(SUM(s.cost_usd), 0) AS cost_usd"
            " FROM runs r LEFT JOIN spans s ON s.run_id = r.id GROUP BY r.id ORDER BY r.started_at DESC")

    def spans(self, run_id: str) -> pd.DataFrame:
        return self.query("SELECT * FROM spans WHERE run_id=? ORDER BY id", (run_id,))

    def llm_calls(self) -> pd.DataFrame:
        return self.query("SELECT s.*, r.source FROM spans s JOIN runs r ON r.id = s.run_id WHERE s.kind='llm'")

    def add_eval_result(self, **row) -> None:
        columns = ", ".join(row)
        marks = ", ".join("?" * len(row))
        self.execute(f"INSERT INTO eval_results ({columns}) VALUES ({marks})", tuple(row.values()))

    def eval_results(self) -> pd.DataFrame:
        return self.query(
            "SELECT e.*, COALESCE(SUM(s.cost_usd), 0) AS cost_usd,"
            " COALESCE(SUM(CASE WHEN s.kind='llm' THEN s.latency_ms END), 0) AS llm_ms"
            " FROM eval_results e LEFT JOIN spans s ON s.run_id = e.run_id GROUP BY e.id ORDER BY e.id")
