import hashlib
import logging
from typing import Annotated, Literal

from langchain.tools import ToolRuntime, tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from config import settings
from user_context import UserContext

logger = logging.getLogger(__name__)

def build_memory() -> tuple[ConnectionPool[Connection[DictRow]], PostgresSaver, PostgresStore]:

    """
    Initialize PostgreSQL short-term checkpointer and long-term semantic store.

    Returns:
        A tuple of (checkpointer, store) sharing a single connection pool.
    """

    # Initialize the connection pool
    pool: ConnectionPool[Connection[DictRow]]= ConnectionPool(
        conninfo=settings.db_url,
        min_size=1,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row
            },
        open=True,
    )

    try:
        # 1. Short-Term Memory (Thread-level checkpoints)
        checkpoints = PostgresSaver(pool)
        checkpoints.setup()

        # 2. Long-Term Memory (Cross-thread semantic vector store)
        embedding_model = GoogleGenerativeAIEmbeddings(
            model=settings.long_term_embedding_model,
            output_dimensionality=768
        )

        store = PostgresStore(
            pool,
            index={
                "dims": 768,
                "embed": embedding_model,
                "fields": ["Text"]}
        )
        store.setup()
        logger.info("PostgreSQL checkpointer and vector store setup complete")

    except Exception:
        pool.close()
        logger.exception("Failed to initialize PostgreSQL memory backends")
        raise

    return pool, checkpoints, store

def generate_memory_key(text: str) -> str:
    """Generate a deterministic blake2b key from whitespace-normalized text."""
    normalized_text = " ".join(text.strip().lower().split())
    return hashlib.blake2b(normalized_text.encode("utf-8"), digest_size=16).hexdigest()

@tool
def remember(
    content: Annotated[
        str,
        "One short third-person statement of a single preference or fact the user stated, "
        "e.g. 'User wants revenue to include freight.' To delete, copy the text exactly as recall returned it.",
    ],
    action: Annotated[
        Literal["save", "delete"],
        "Use save to add a new memory and update existing memory, or delete to remove an existing one.",
    ],
    runtime: ToolRuntime[UserContext],
) -> str:
    """Save or delete a lasting preference the user stated for future conversations, e.g. "always include freight in revenue". Not for one-off requests about the current question."""

    if not (user_id := getattr(runtime.context, "user_id", None)):
        return "Memory unavailable for anonymous sessions."

    if not (clean_content := (content or "").strip()):
        return "No content provided to save or delete."

    store = runtime.store
    if store is None:
        return "Memory is not configured for this agent."

    namespace = ("memories", user_id)

    # Search only active memories so soft-deleted entries do not interfere
    existing_memories = store.search(
        namespace,
        query=clean_content,
        filter={"active": True},
        limit=1,
    )

    top_match = existing_memories[0] if existing_memories else None
    if top_match is not None and (top_match.score is None or top_match.score < 0.90):
        top_match = None


    if action == "save":
        new_key = generate_memory_key(clean_content)

        # Remove old key only when a different key holds a semantically duplicate/outdated memory
        if top_match is not None and top_match.key != new_key:
            store.delete(namespace=namespace, key=top_match.key)

        store.put(
            namespace=namespace,
            key=new_key,
            value={"Text": clean_content, "active": True},
            index=["Text"],
        )
        return f"Saved memory: {clean_content}"

    elif action == "delete":
        if top_match is not None:
            store.put(
                namespace=namespace,
                key=top_match.key,
                value={"Text": top_match.value["Text"], "active": False},
                index=False,
            )
            return f"Deleted memory: {top_match.value['Text']}"

        return f"Memory not found: {clean_content}"

    else:
        return f"Unsupported action: {action}"

@tool
def recall(
    query: Annotated[str,
                     "Targeted search phrase describing the user preference, metric definition, or table rule to look up.",]
                     ,
    runtime: ToolRuntime[UserContext]
    ):

    """Search long-term memory for relevant user preferences, domain context, or verified workflow rules."""

    if not getattr(runtime.context, "user_id", None):
        return "Memory unavailable for anonymous sessions."

    store = runtime.store
    if store is None:
        return "Memory is not configured for this agent."

    namespace = ("memories", runtime.context.user_id)

    # Search only active memories
    results  = store.search(
        namespace,
        query=query,
        filter={"active": True},
        limit=3
        )

    relevnt_memory=[
        item.value["Text"]
        for item in sorted(results, key=lambda x: x.updated_at, reverse=True)
        if item.score is None or item.score >= 0.70
        ]

    if not relevnt_memory:
        return f"No active memories found matching: {query}"

    return "\n".join(f"- {m}" for m in relevnt_memory)
