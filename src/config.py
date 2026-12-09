import os
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    root: Path = ROOT
    db_path: Path = ROOT / "data" / "olist.db"
    semantic_dir: Path = ROOT / "semantic"
    charts_dir: Path = ROOT / "outputs" / "charts"

    # LLM & Execution Guardrails
    llm_model: str = os.getenv("LLM_MODEL", "gemini-flash-lite-latest")
    max_model_calls: int = 10

    max_rows: int = 50
    chart_max_rows: int = 10000
    query_timeout_sec: int = 10
    max_retries: int = 3  # total attempts (first try + 2 repairs)

    @property
    def tables_path(self) -> Path:
        return self.semantic_dir / "tables.yaml"

    @property
    def business_rules_path(self) -> Path:
        return self.semantic_dir / "business_rules.yaml"


settings = Settings()
