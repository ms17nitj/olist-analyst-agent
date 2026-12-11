from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ClearToolUsesEdit,
    SummarizationMiddleware
)
from config import settings

summarization_model = ChatGoogleGenerativeAI(
        model=settings.summarization_llm_model,
        temperature=0,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.2),
)

CONTEXT_MIDDLEWARE =[
    # 1. Clear Old Tool Results
    ContextEditingMiddleware(
        edits=[
            ClearToolUsesEdit(
                trigger=settings.tool_prune_threshold_tokens,
                keep=settings.tool_prune_keep_recent,
                exclude_tools=["create_chart"],
                placeholder="[cleared: run the query again if you need it]",
            )
    ]),

     # 2. Summarize old messages if the history still grows too long
     SummarizationMiddleware(
        model=summarization_model,
        trigger=("tokens", settings.summary_threshold_tokens),
        keep=("messages", settings.summary_keep_messages),
     )
]
