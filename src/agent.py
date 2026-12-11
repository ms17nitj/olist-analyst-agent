import logging
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, TodoListMiddleware,AgentMiddleware
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from prompts import build_analyst_system_prompt
from tools import TOOLS
from context import CONTEXT_MIDDLEWARE

logger = logging.getLogger(__name__)


def create_analyst_agent() -> Any:
    """Builds and configures the analyst agent with production guardrails."""

    system_prompt = build_analyst_system_prompt()

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=0,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.2),
    )

    ANALYST_MIDDLEWARE: list[AgentMiddleware[Any, Any]] = [
        ModelCallLimitMiddleware(run_limit=settings.max_model_calls, exit_behavior="end"),
        TodoListMiddleware(),
        *CONTEXT_MIDDLEWARE
    ]

    analyst_agent = create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=system_prompt,
        middleware=ANALYST_MIDDLEWARE,
    )

    logger.info(
        "Initialized analyst_agent with model=%s and %d tools",
        settings.llm_model,
        len(TOOLS),
    )

    return analyst_agent

def ask(agent, question: str) -> dict:
    """Run one question through an agent; returns the full state, including every message."""
    return agent.invoke({"messages": [{"role": "user", "content": question}]})
