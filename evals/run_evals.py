from datetime import datetime, timezone
import time
import hashlib
from pathlib import Path
import sys
from typing import Any
import logging

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.messages import AIMessage, BaseMessage
import mlflow
import yaml

from agent import ask, create_analyst_agent
from code_graders import (
    _latest_turn_messages,
    check_chart,
    check_mentions,
    check_number,
    check_table,
    check_tools,
)
from config import settings
from llm_graders import check_rubric
from tracking import setup_mlflow_tracking

logger = logging.getLogger(__name__)


def _load_golden_dataset(path: Path) -> tuple[dict, str, str]:
    """Load golden YAML dataset along with its version and short SHA-256 hash."""
    raw_bytes = path.read_bytes()
    dataset_hash = hashlib.sha256(raw_bytes).hexdigest()[:8]
    dataset = yaml.safe_load(raw_bytes.decode("utf-8"))
    version = str(dataset.get("version", 0))
    return dataset, version, dataset_hash


def _build_user_and_thread_ids(
    run_id: str,
    task_id: str,
    trial: int,
    turn: dict,
) -> tuple[str, str]:
    """Build deterministic user and thread IDs for an eval trial."""
    prefix = f"eval-{run_id}-{task_id}-t{trial}"
    user_id = f"{prefix}-{turn.get('user', 'default')}"
    thread_id = f"{prefix}-{turn.get('thread', 't1')}"
    return user_id, thread_id


def _summarize_turn(messages: list[BaseMessage]) -> dict[str, Any]:
    """Extract model call count, total token usage, and tool-call summaries."""
    total_tokens = 0
    tool_calls = []
    model_calls =0

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue

        model_calls += 1

        if msg.usage_metadata:
            total_tokens += msg.usage_metadata.get("total_tokens", 0)

        if msg.tool_calls:
            tool_calls.extend(
                {
                    "name": tool.get("name", "unknown"),
                    "args": tool.get("args", {})
                }
                for tool in msg.tool_calls
            )

    return {
            "model_calls": model_calls,
            "total_tokens": total_tokens,
            "tool_calls": tool_calls,
        }


def run_turn(
        agent: Any,
        turn: dict,
        turn_number: int,
        user_id: str,
        thread_id: str,
        tolerance: float,
) -> dict:
    """Run one agent turn, execute deterministic and optional LLM checks, and summarize usage."""
    question = turn["question"]
    result = ask(agent, question=question, user_id=user_id, thread_id=thread_id)

    messages = _latest_turn_messages(result.value.get("messages",[]))
    if not messages:
        return {
            "turn": turn_number,
            "user_id": user_id,
            "thread_id": thread_id,
            "passed": False,
            "code_checks": {},
            "llm_judge_checks": {},
            "model_calls": 0,
            "total_tokens": 0,
            "tool_calls": [],
            "answer": "",
            "error": "Agent returned no messages.",
        }

    answer = messages[-1].text
    code_checks: dict[str, bool] = {}
    llm_judge_checks: dict[str, Any] = {}

    # 1. Deterministic checks (fast, exact, code-based)
    if (expected_number := turn.get("expected")) is not None:
        code_checks["number"] = check_number(answer, expected_number,tolerance)

    if expected_contains := turn.get("expected_contains"):
        code_checks["table"] = check_table(answer, expected_contains,tolerance)

    expected_tools = turn.get("expected_tools") or []
    forbidden_tools = turn.get("forbidden_tools") or []
    if expected_tools or forbidden_tools:
        code_checks["tools"] = check_tools(messages,expected_tools,forbidden_tools,)

    if expected_mentions := turn.get("expected_mentions"):
        code_checks["mentions"] = check_mentions(answer,expected_mentions,)

    if turn.get("check") == "chart":
        code_checks["chart"] = check_chart(messages)

    # 2. LLM-as-a-judge check (run only if a rubric exists)
    rubric_passed = True
    if rubric := turn.get("rubric"):
        rubric_grade = check_rubric(
            question=question,
            rubric=rubric,
            answer=answer,
            messages=messages,
        )
        rubric_passed = bool(rubric_grade.results) and all(
            c.is_correct for c in rubric_grade.results
        )
        llm_judge_checks["rubric"] = {
            "passed": rubric_passed,
            "criteria": [c.model_dump() for c in rubric_grade.results],
        }

    # 3. response summary
    summary = _summarize_turn(messages)
    turn_passed = all(code_checks.values()) and rubric_passed

    return {
        "turn": turn_number,
        "user_id": user_id,
        "thread_id": thread_id,
        "passed": turn_passed,
        "code_checks": code_checks,
        "llm_judge_checks": llm_judge_checks,
        "model_calls": summary["model_calls"],
        "total_tokens": summary["total_tokens"],
        "tool_calls": summary["tool_calls"],
        "answer": answer,
        "error": None,
    }


def run_trial(
        agent,
        task: dict,
        trial: int,
        run_id: str,
        tolerance: float
        ) -> dict:
    """Run every turn of one task once and return the trial record."""
    turns = task.get("turns") or [task]
    turn_results = []
    error = None

    try:
        for turn_number, turn in enumerate(turns, start=1):
            user_id, thread_id = _build_user_and_thread_ids(run_id, task["id"], trial, turn)
            result = run_turn(
                agent=agent,
                turn=turn,
                turn_number=turn_number,
                user_id=user_id,
                thread_id=thread_id,
                tolerance=tolerance,
                )
            turn_results.append(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return {
        "trial": trial,
        "passed": (error is None and bool(turn_results) and all(t["passed"] for t in turn_results)),
        "error": error,
        "model_calls": sum(t["model_calls"] for t in turn_results),
        "total_tokens": sum(t["total_tokens"] for t in turn_results),
        "turns": turn_results,
        }


def run_task(
    agent: Any,
    task: dict,
    n_trials: int,
    run_id: str,
    tolerance,
) -> dict[str, Any]:
    """Run all trials for one task and log results as a nested MLflow run."""
    task_id = task["id"]

    with mlflow.start_run(run_name=task_id, nested=True):
        mlflow.set_tags(
            {
            "task_id": task_id,
            "eval_type": task.get("suite", "regression"),
            })

        trial_results = []
        for trial in range(1, n_trials + 1):
            trial_result = run_trial(agent, task, trial, run_id, tolerance)
            trial_results.append(trial_result)

        total_trials = len(trial_results)
        passed_trials = sum(int(trial["passed"]) for trial in trial_results)
        pass_at_k = any(trial["passed"] for trial in trial_results)
        pass_pow_k = all(trial["passed"] for trial in trial_results)

        mlflow.log_metrics({
            "total_trials": total_trials,
            "passed_trials": passed_trials,
            "pass_at_k": float(pass_at_k),
            "pass_pow_k": float(pass_pow_k),
        })
        mlflow.log_dict({"trials": trial_results}, f"task_{task_id}_results.json")

    return {
        "task_id": task_id,
        "total_trials": total_trials,
        "passed_trials": passed_trials,
        "pass_at_k": pass_at_k,
        "pass_pow_k": pass_pow_k,
        "trials": trial_results,
    }


def main(n_trials: int = 3, tolerance: float = 0.01) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    setup_mlflow_tracking(settings.mlflow_eval_experiment)

    suite_path = ROOT / "evals" / "golden.yaml"
    eval_suite, version, dataset_hash = _load_golden_dataset(suite_path)
    tasks = eval_suite["tasks"]

    agent, pool = create_analyst_agent(enable_human_in_loop=False)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    logger.info("Starting eval run=%s",run_id,)
    task_results = []

    try:
        with mlflow.start_run(run_name=f'eval_{run_id}'):
            mlflow.set_tags({
                "dataset_name": "olist_golden",
                "dataset_version": str(version),
                "dataset_hash": dataset_hash,
            })
            mlflow.log_params({
                "run_id": run_id,
                "agent_model": settings.agent_model,
                "judge_model": settings.judge_model,
                "n_trials": n_trials,
                "tolerance": tolerance,
                "total_tasks": len(tasks),
            })

            for idx, task in enumerate(tasks, start=1):
                task_start = time.perf_counter()
                logger.info("[%d/%d] Running task: %s", idx, len(tasks), task["id"])
                try:
                    task_result = run_task(agent, task, n_trials, run_id, tolerance)
                    task_results.append(task_result)
                    logger.info(
                        "[%d/%d] %s: %d/%d trials passed",
                        idx, len(tasks), task["id"], task_result["passed_trials"], n_trials
                        )
                except Exception as exc:
                    logger.exception(
                        "[%d/%d] Task %s failed after %.1fs: %s",
                        idx,len(tasks),task["id"],time.perf_counter() - task_start,exc,
                        )

                    task_result = {
                            "task_id": task["id"],
                            "total_trials": 0,
                            "passed_trials": 0,
                            "pass_at_k": False,
                            "pass_pow_k": False,
                        }
                    task_results.append(task_result)

            num_cases = len(task_results)
            total_trials = sum(t["total_trials"] for t in task_results)
            total_passed = sum(t["passed_trials"] for t in task_results)
            pass_at_k = sum(t["pass_at_k"] for t in task_results)
            pass_pow_k = sum(t["pass_pow_k"] for t in task_results)

            mlflow.log_metrics({
                "num_tasks": num_cases,
                "total_trials": total_trials,
                "passed_trials": total_passed,
                "trial_pass_rate": total_passed / total_trials if total_trials else 0.0,
                "pass_at_k": pass_at_k / num_cases if num_cases else 0.0,
                "pass_pow_k": pass_pow_k / num_cases if num_cases else 0.0,
                })

    finally:
        pool.close()

if __name__ == "__main__":
    main()
