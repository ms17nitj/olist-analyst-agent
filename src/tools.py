from contextlib import closing
import json
import sqlite3
import time
from typing import Annotated, Any, Literal,List
import uuid
import tempfile
import os
import shutil
import subprocess
from pathlib import Path

from langchain.tools import tool
from langgraph.types import interrupt

import pandas as pd
import plotly.express as px
from pydantic import Field

from config import settings
from sandbox import AVAILABLE_LIBS,PREAMBLE, _build_docker_cmd

PLOTTERS = {
    "line": px.line,
    "bar": px.bar,
    "scatter": px.scatter,
}

def _query_rows(query: str, max_rows=10000) -> tuple[list[str], list[tuple], bool]:
    """Run one read-only SELECT with a timeout and a row cap.

    Returns (columns, rows, truncated): at most max_rows rows, and truncated=True if
    the result had more. Raises sqlite3.Error on bad SQL, write attempts or timeout
    (the timeout error's sqlite_errorname is "SQLITE_INTERRUPT"); callers decide how
    to report it.
    """

    # Rule 1. Block non-SELECT statements and forbidden keywords
    if not query.lstrip().lower().startswith(("select", "with")):
        raise sqlite3.ProgrammingError(
            "Only a single SELECT (or WITH ... SELECT) query is allowed."
        )

    uri = f"{settings.db_path.as_uri()}?mode=ro"  # read-only: writes fail

    with closing(sqlite3.connect(uri, uri=True)) as db_conn:
        # Rule 2. Set a timeout for long-running queries
        deadline = time.monotonic() + settings.query_timeout_sec
        db_conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)

        cursor = db_conn.execute(query)

        columns = [desc[0] for desc in (cursor.description or [])]
        rows = cursor.fetchmany(max_rows + 1)

    truncated = len(rows) > max_rows

    return columns, rows[:max_rows], truncated


@tool
def run_sql(
    query: Annotated[
        str, Field(description="One SQLite SELECT or WITH...SELECT query")
    ],
) -> str:
    """Run one read-only SQL query on the Olist e-commerce database (SQLite).

    Use it for any question that needs numbers from the data. Returns at most 50 rows
    as JSON, so compute totals, averages and percentages in SQL.
    """

    try:
        columns, rows, truncated = _query_rows(query, max_rows=settings.max_rows)
    except sqlite3.Error as e:
        if getattr(e, "sqlite_errorname", None) == "SQLITE_INTERRUPT":
            return json.dumps(
                {
                    "error": f"Query timed out after {settings.query_timeout_sec}s. Add filters or aggregate in SQL."
                }
            )
        return json.dumps({"error": f"SQL error: {e}"})

    data = [dict(zip(columns, row)) for row in rows]
    if not data:
        note = "No data found."
    elif truncated:
        note = f"Results truncated to first {settings.max_rows} rows. Aggregate or filter in SQL for full totals."
    else:
        note = f"{len(data)} row(s) returned."

    return json.dumps({"rows": data, "truncated": truncated, "note": note}, default=str)


@tool
def create_chart(
    query: Annotated[
        str,
        Field(
            description="One SQLite SELECT (or WITH … SELECT) query returning the data to plot."
        ),
    ],
    chart_type: Annotated[
        Literal["line", "bar", "scatter"],
        Field(
            description="'line': trend over time; 'bar': compare categories; 'scatter': correlation between two numeric columns."
        ),
    ],
    title: Annotated[
        str,
        Field(
            description="Short title with units, e.g. 'Monthly revenue, 2017 (BRL)'."
        ),
    ],
    x_col: Annotated[str, Field(description="Column for the x-axis")],
    y_col: Annotated[str, Field(description="Column for the y-axis (numeric).")],
) -> str:
    """
    Run one read-only SELECT query and save the result as an interactive HTML chart.
    Use when visualizing trends over time, comparing 5+ categories, or showing correlations,rather than returning a plain table.
    Aggregate data in SQL first (e.g., GROUP BY month).Returns the saved HTML file path and row count, not raw rows.
    """

    # Execute the query and get the data
    try:
        columns, rows, truncated = _query_rows(query, max_rows=settings.chart_max_rows)
    except sqlite3.Error as e:
        if getattr(e, "sqlite_errorname", None) == "SQLITE_INTERRUPT":
            return json.dumps(
                {
                    "error": f"Query timed out after {settings.query_timeout_sec}s. Add filters or aggregate in SQL."
                }
            )
        return json.dumps({"error": f"SQL error: {e}"})

    # Check 1: Enforce row cap
    if truncated:
        return json.dumps(
            {
                "error": f"More than {settings.chart_max_rows:,} rows. Aggregate in SQL first."
            }
        )

    # Check 2: Ensure query returned data
    if not rows:
        return json.dumps(
            {"error": "No rows returned. Check filters and exact stored values."}
        )

    # Check 3: Verify required columns exist in result
    missing_cols = [c for c in (x_col, y_col) if c not in columns]
    if missing_cols:
        return json.dumps(
            {
                "error": f"Columns not found: {missing_cols}. Available columns: {columns}"
            }
        )

    # Check 4: Ensure y_col is numeric
    data = pd.DataFrame(rows, columns=columns)
    if not pd.api.types.is_numeric_dtype(data[y_col]):
        return json.dumps({"error": f"y_col '{y_col}' must be numeric."})

    try:
        # Create chart
        fig = PLOTTERS[chart_type](data, x=x_col, y=y_col, title=title)

        # save chart to disk
        settings.charts_dir.mkdir(parents=True, exist_ok=True)
        chart_path = (
            settings.charts_dir
            / f"chart_{chart_type}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.html"
        )

        fig.write_html(chart_path, include_plotlyjs="cdn")

    except Exception as e:
        return json.dumps({"error": f"Chart error: {e}"})

    return json.dumps(
        {"status": "ok", "chart_path": str(chart_path), "rows_plotted": len(data)}
    )

@tool
def ask_clarification(
    question: Annotated[
        str,
        "One short, direct question to resolve genuine ambiguity when no saved preference or business rule decides."
        ],
    options: Annotated[
        List[str],
    "2 to 3 concise, mutually exclusive choices (the user can also reply with custom free-text)."
    ],
):
    """
    Ask the user one short clarifying question when a request has multiple valid meanings that produce different numbers and no saved preference or business rule decides. Offer 2-3 options.
    """

    clean_question =question.strip()
    clear_options=[opt.strip() for opt in options if isinstance(opt,str) and opt.strip()]

    if len(clear_options) < 2:
        return json.dumps({"error": "ask_user requires at least 2 non-empty options."})

    # Stateless pause: re-running from line 1 on resume is completely safe
    answer =interrupt(
        {
            "type": "clarification",
            "question": clean_question,
            "options": clear_options,
        }
    )

    return str(answer).strip()


def _collect_charts(workdir: Path, output_dir: Path) -> tuple[list[Path], list[str]]:
    """Copy PNG charts the script saved in workdir to output_dir, before workdir is deleted.

    The files were written by model-written code, so treat them as untrusted:skip symlinks and non-files, accept real PNGs only, cap size and count and use our own file names. Returns (saved paths, notes about skipped files).
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    skipped: list[str] = []

    for path in sorted(workdir.glob("*.png")):

        if len(saved) >= settings.MAX_CHARTS:
            skipped.append(f"{path.name}: more than {settings.MAX_CHARTS} charts")
            continue

        # check file vaild png
        if path.is_symlink() or not path.is_file():   # a symlink could point at a host file such as .env
            skipped.append(f"{path.name}: not a regular file")
            continue

        if path.stat().st_size > settings.MAX_CHART_BYTES:
            skipped.append(f"{path.name}: larger than {settings.MAX_CHART_BYTES // (1024 * 1024)} MB")
            continue

        with path.open("rb") as f:
            if f.read(len(settings.PNG_SIGNATURE)) != settings.PNG_SIGNATURE:
                skipped.append(f"{path.name}: not a PNG image")
                continue

        dest = (
            settings.charts_dir
            / f"chart_python_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{path.suffix}"
        )

        dest.write_bytes(path.read_bytes())
        saved.append(dest)

    return saved,skipped

@tool
def run_python(code: str) -> str:
    """
    Run Python in an isolated Docker sandbox (no internet) for statistics,complex transformations, or custom charts on the Olist SQLite database.

    Pre-loaded: `conn` (read-only sqlite3), `pd`, `np`, `stats` (scipy), `plt`.
    Libraries: pandas, numpy, scipy, matplotlib only (no others can be installed).

    Use `run_sql` for simple lookups. Filter/aggregate in SQL first, `print()` final results, and save plots as `.png` in the current directory (e.g. `plt.savefig("chart.png")`).
    """

    run_id = uuid.uuid4().hex[:12]
    container_name = f"olist_py_{run_id}"
    settings.sandbox_tmp_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(suffix=f"py_sandbox_{run_id}_",dir=settings.sandbox_tmp_dir) as tmp:
        workdir =Path(tmp)
        os.chmod(workdir, 0o777)  # Allow container user (65534:65534) to write charts
        (workdir / "analysis.py").write_text(PREAMBLE, encoding="utf-8")
        (workdir / "code.py").write_text(code, encoding="utf-8")

        try:
            proc =subprocess.run(
                _build_docker_cmd(container_name=container_name, workdir=workdir),
                capture_output =True,
                text=True,
                timeout=settings.sandbox_timeout_sec,
                env={"PATH": os.environ.get("PATH", "")},
            )

        except subprocess.TimeoutExpired:
            subprocess.run([settings.docker_bin, "rm", "-f", container_name], capture_output=True)

            return (
                    f"Execution timed out after {settings.sandbox_timeout_sec}s. "
                    "Filter or aggregate more data in SQL before processing in Python."
                )

        if proc.returncode != 0:
            err =proc.stderr.strip()[-settings.max_output_chars:]


            if "ModuleNotFoundError" in err:
                err += (
                        "\n\nHint: Network access is disabled in the sandbox, so packages cannot be installed. "
                        f"Available libraries: {AVAILABLE_LIBS}. Rewrite your script using these."
                    )

            return f"Python execution error (fix the script and retry):\n{err}"


        stdout = proc.stdout.strip()[:settings.max_output_chars]
        saved,skipped  = _collect_charts(workdir, settings.charts_dir)

        parts = [stdout] if stdout else []
        if saved:
            parts.append("Saved charts: " + ", ".join(str(p) for p in saved))

        if skipped:
            parts.append("Not saved: " + "; ".join(skipped))

        return "\n".join(parts) or "Script finished with no output. Remember to print() your results."

TOOLS = [run_sql, create_chart,run_python]
