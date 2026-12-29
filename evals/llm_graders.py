from functools import cache

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage,HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from config import settings

RUBRIC_PROMPT = """\
<role>
You grade one answer from a data-analyst agent against a rubric. You are strict and you grade each
rubric criterion separately.
</role>

<question>
{question}
</question>

<rubric>
{rubric}
</rubric>

<answer>
{answer}
</answer>

<tool_evidence>
{tool_evidence}
</tool_evidence>

<rules>
- Grade every rubric criterion on its own, in order, and return exactly one verdict per criterion.
  Copy each criterion's exact wording into the output so it can be mapped back cleanly.
- The rubric is the reference: its numbers and conclusions are the correct ones. The tool evidence is the
  agent's own work (its queries and their results); it shows what the agent saw, not what is true.
- A criterion that states numbers passes only if the answer gives numbers that match them within about 1%.
  "About" in a criterion means the value is approximate.
- A criterion that requires every number to come from a tool result passes only if each number in the
  answer appears in the tool evidence or is a simple calculation from it (a difference, a ratio, a rounding).
- Judge only what the answer actually says. Wording, length, formatting and a confident tone do not matter,
  and you must not credit something the answer only implies.
- If you cannot tell whether a criterion is met, fail it and say what is missing.
- For each criterion, write the reason first: quote or describe the part of the answer you checked and how
  it compares with the criterion. Then give the verdict.
</rules>
"""

class CriterionGrade(BaseModel):
    criterion: str = Field(
        description="Exact wording of the rubric criterion being graded."
    )
    reason: str = Field(
        description=(
            "Quote or describe the relevant part of the answer and compare it "
            "against the criterion before deciding the verdict."
        )
    )
    is_correct: bool = Field(
        description="True if the criterion is met; false otherwise."
    )

class RubricGrade(BaseModel):
    results: list[CriterionGrade] = Field(
        description="One grade per rubric criterion, in the exact order listed."
    )


@cache
def _get_judge_llm() -> ChatGoogleGenerativeAI:
    """Return a single cached judge LLM shared by all LLM graders."""
    rate_limiter = InMemoryRateLimiter(requests_per_second=0.2)
    return ChatGoogleGenerativeAI(
        model=settings.judge_model,
        temperature=0,
        rate_limiter=rate_limiter,
    )


def _extract_reference_evidence(messages: list[BaseMessage]) -> str:
    """Extract tool calls and tool outputs from messages for the judge."""

    EVIDENCE_TOOLS = {"run_sql", "run_python"}
    steps: list[str] = []
    start = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=0,
    )

    for msg in messages[start:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            steps.extend(
                f"Tool call: {tool['name']} | Args: {tool['args']}"
                for tool in msg.tool_calls
                if tool.get("name") in EVIDENCE_TOOLS
            )
        elif isinstance(msg, ToolMessage) and msg.name in EVIDENCE_TOOLS:
            steps.append(f"Tool result ({msg.name}):\n{str(msg.content)}")

    return "\n\n".join(steps) if steps else "No tool evidence was recorded."

def _all_failed(rubric: list[str], reason: str) -> RubricGrade:
    """A grade where every criterion failed for the same reason (e.g. the judge call failed)."""
    return RubricGrade(
        results=[
            CriterionGrade(criterion=item,reason=reason,is_correct=False)
            for item in rubric]
    )


def check_rubric(
    question: str,
    rubric: list[str],
    answer: str,
    messages: list[BaseMessage],
) -> RubricGrade:
    """Grade an agent answer against each rubric criterion individually."""

    judge = _get_judge_llm().with_structured_output(RubricGrade)
    judge_prompt = RUBRIC_PROMPT.format(
        question=question,
        rubric="\n".join(f"{i}. {item}" for i, item in enumerate(rubric, start=1)),
        answer=answer,
        tool_evidence=_extract_reference_evidence(messages),
    )

    try:
        grade = judge.invoke(judge_prompt)
    except Exception as exc:
        return _all_failed(rubric, f"Judge call failed: {exc}")

    if not isinstance(grade, RubricGrade):
        return _all_failed(rubric, "Judge returned no valid output.")

    # Any criterion the judge skipped counts as failed.
    for item in rubric[len(grade.results) :]:
        grade.results.append(
            CriterionGrade(
                criterion=item,
                reason="No verdict from the judge.",
                is_correct=False,)
                )

    return grade
