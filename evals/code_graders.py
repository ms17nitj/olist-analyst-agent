import re
from pathlib import Path
from langchain_core.messages import HumanMessage,AIMessage,BaseMessage,ToolMessage


def _strip_code_blocks(text: str) -> str:
    """Remove fenced Markdown code blocks so SQL/Python snippets aren't matched."""
    return re.sub(r"```.*?```", " ", text, flags=re.DOTALL)


def _latest_turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return messages from the most recent HumanMessage onward."""
    start = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=0,
    )
    return messages[start:]


def _to_float(value: str) -> float | str:
    """Convert a cleaned table cell to float, or lowercase str if non-numeric."""
    cleaned = re.sub(r"\*\*|R\$|[`,%]", "", value).strip()
    try:
        return float(cleaned)
    except ValueError:
        return cleaned.lower()


def check_number(answer: str, expected: float, tolerance: float = 0.01) -> bool:
    """Check whether any number in answer matches expected within relative tolerance."""
    text = _strip_code_blocks(answer)
    numbers = [
        float(n.replace(",", ""))
        for n in re.findall(r"\d[\d,]*(?:\.\d+)?",text)
        ]
    if numbers:
        return any(abs(n - expected) <= tolerance*abs(expected) for n in numbers)

    return False


def check_table(answer: str, expected_contains: dict, tolerance: float = 0.01) -> bool:
    """Check whether a Markdown table in answer contains all expected key-value pairs."""
    text = _strip_code_blocks(answer)
    rows =[]

    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        if re.fullmatch(r"\|[\s:|-]+\|", line):
            continue
        rows.append([_to_float(cell) for cell in line.strip("|").split("|")])

    data_rows = rows[1:]
    found = 0
    for key, expected in expected_contains.items():
        key_lower = str(key).lower()
        for cells in data_rows:
            if key_lower not in cells:
                continue
            numbers = [v for v in cells if isinstance(v, (int, float))]
            if any(abs(v - expected) <= tolerance * abs(expected) for v in numbers):
                found += 1
                break

    return found == len(expected_contains)


def check_tools(
    messages: list[BaseMessage],
    expected_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
) -> bool:

    """Check latest-turn tool usage against expected and forbidden tool lists.

    Only valid calls satisfy expected_tools; both valid and invalid calls fail
    forbidden_tools so even disallowed attempts are caught.
    """
    valid_tools= set()
    invalid_tools =set()

    for msg in _latest_turn_messages(messages):
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls or []:
                if name := call.get("name"):
                   valid_tools.add(name)
            for call in msg.invalid_tool_calls or []:
                if name :=call.get("name"):
                    invalid_tools.add(name)

    expected_ok = set(expected_tools or []).issubset(valid_tools)
    forbidden_ok = set(forbidden_tools or []).isdisjoint(valid_tools | invalid_tools)
    return expected_ok and forbidden_ok


def check_mentions(answer: str, expected_mentions: list[list[str]]) -> bool:
    """Check that at least one term from each group appears in answer (case-insensitive)."""

    text = _strip_code_blocks(answer).lower().replace("\u2019", "'")

    return all(
            any(term.lower() in text for term in group)
            for group in expected_mentions
        )


def check_chart(messages: list[BaseMessage],) -> bool:
    """Verify run_python saved at least one non-empty chart file in the latest turn."""
    for msg in _latest_turn_messages(messages):
        if isinstance(msg,ToolMessage) and msg.name =='run_python':
            match = re.search(r"Saved charts:\s*(.+)", str(msg.content))
            if not match:
                continue
            for raw_path in match.group(1).split(','):
                path = Path(raw_path.strip())
                if path.is_file():
                    return True

    return False
