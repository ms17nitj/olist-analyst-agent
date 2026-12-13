# config.py: centralized, immutable application settings grouped by domain.
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass, field
from urllib.parse import quote

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent

@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    # --- 1. File System Paths ---
    root: Path = ROOT
    db_path: Path = ROOT / "data" / "olist.db"
    semantic_dir: Path = ROOT / "semantic"
    charts_dir: Path = ROOT / "outputs" / "charts"


    # --- 2. Database ---
    POSTGRES_USER =os.getenv("POSTGRES_USER")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
    POSTGRES_DB = os.getenv("POSTGRES_DB")
    POSTGRES_PORT =os.getenv("POSTGRES_PORT")
    POSTGRES_HOST =os.getenv("POSTGRES_HOST")

    @property
    def db_url(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{quote(self.POSTGRES_PASSWORD)}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # --- 2. LLM Models ---
    llm_model: str = os.getenv("LLM_MODEL", "gemini-flash-lite-latest")
    long_term_embedding_model = "gemini-embedding-001"

    # --- 3. Agent & Query Guardrails ---
    max_model_calls: int = 10
    max_retries: int = 3          # total SQL attempts (1 initial + n-1 repairs)
    query_timeout_sec: int = 10
    max_rows: int = 50            # cap returned rows to prevent context bloat
    chart_max_rows: int = 10_000  # higher cap for offloaded chart scripts

    # --- 4. Context Hygiene Thresholds ---
    summarization_llm_model: str ="gemini-flash-lite-latest"
    tool_prune_threshold_tokens: int = 20_000
    tool_prune_keep_recent: int =5
    summary_threshold_tokens: int = 40_000
    summary_keep_messages: int = 20

    # --- Derived Semantic Layer Paths ---
    @property
    def tables_path(self) -> Path:
        return self.semantic_dir / "tables.yaml"

    @property
    def business_rules_path(self) -> Path:
        return self.semantic_dir / "business_rules.yaml"

settings = Settings()
