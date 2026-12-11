import json
import time
import uuid
import sqlite3
import pandas as pd
from langchain.tools import tool,InjectedToolCallId
from langchain_core.messages import ToolMessage
from contextlib import closing
from pydantic import Field
from typing import Annotated, Literal,List
from typing_extensions import TypedDict
from langgraph.types import Command
from config import settings
import plotly.express as px

# Constants
PLOTTERS = {"line": px.line, "bar": px.bar, "scatter": px.scatter}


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


# 1. Structure of a single task item

class Todo(TypedDict):
    content: str    # Describes the action/step to take
    status: Literal["pending", "in_progress", "completed"]

@tool(description="Create or update the step-by-step plan for multi-step tasks.")

def write_todo(
    todos: List[Todo],
    tool_call_id: Annotated[str,InjectedToolCallId]
    ) -> Command:

    """Replaces the current to-do list in the agent's state with the updated list."""

    todo_list =Command(
        update={
            "todos" :todos,
            "message": [ToolMessage(content=f"Updated todo list to {todos}",tool_call_id=tool_call_id)]
        }
    )
    return todo_list

TOOLS = [run_sql, create_chart,write_todo]
