import logging
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
)
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command,GraphOutput

from config import settings
from context import CONTEXT_MIDDLEWARE
from memory import build_memory, recall, remember
from prompts import build_analyst_system_prompt
from tools import TOOLS,ask_clarification
from user_context import UserContext

logger = logging.getLogger(__name__)

def create_analyst_agent(enable_human_in_loop: bool = True,
                         with_memory: bool = True
                        ) -> Any:
    """Builds and configures the analyst agent with production guardrails."""

    system_prompt = build_analyst_system_prompt(with_memory = with_memory)

    llm = ChatGoogleGenerativeAI(
        model=settings.agent_model,
        temperature=0,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.2),
    )

    analyst_middleware: list[AgentMiddleware[Any, Any]] = [
        ModelCallLimitMiddleware(
            run_limit=settings.max_model_calls,
            exit_behavior="end"
            ),
        TodoListMiddleware(),
        *CONTEXT_MIDDLEWARE
    ]

    # Base read-only analysis tools; optional memory and HITL tools are gated
    # so automated eval runs stay stateless and never block on user input.
    all_tools = [*TOOLS]
    if with_memory:
        all_tools.extend([recall, remember])
    if enable_human_in_loop:
        all_tools.append(ask_clarification)

    pool, checkpoints, store =build_memory()
    logger.info("Initialized PostgreSQL checkpointer and vector store")

    analyst_agent = create_agent(
        model=llm,
        tools=all_tools,
        system_prompt=system_prompt,
        checkpointer=checkpoints,
        store=store,
        context_schema=UserContext,
        middleware=analyst_middleware,

    )

    logger.info(
        "Initialized analyst_agent with model=%s and %d tools",
        settings.agent_model,
        len(all_tools)
        )

    return analyst_agent, pool

def ask(
        agent,
        question: str,
        thread_id: str,
        user_id:str|None,
        ) -> GraphOutput:

    """Run one question through an agent; returns the full state, including every message."""

    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
        context = UserContext(user_id=user_id) if user_id else None,
        version="v2"
    )

    if result.interrupts:

        payload = result.interrupts[0].value
        user_input = input(f"{payload['question']} {payload['options']}: ").strip()

        result = agent.invoke(
            Command(resume=user_input),
            config={"configurable": {"thread_id": thread_id}},
            context = UserContext(user_id=user_id) if user_id else None,
            version="v2"
            )

    return result
