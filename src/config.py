# config.py: centralized, immutable application settings grouped by domain.
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass, field
from urllib.parse import quote
import shutil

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
    agent_model: str = "gemini-flash-lite-latest"
    judge_model: str = "gemini-3.7-flash"
    embedding_model: str = "gemini-embedding-001"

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

    # --- 5. Code Sandbox (run_python, §2.5) ---
    docker_bin: str = (
        os.getenv("DOCKER_BIN")
        or shutil.which("docker")
        or "/Applications/Docker.app/Contents/Resources/bin/docker"
    )

    sandbox_tmp_dir: Path = Path(os.getenv("SANDBOX_TMP_DIR", "/tmp/olist_sandboxes"))
    sandbox_image: str = os.getenv("SANDBOX_IMAGE", "olist-python-sandbox:latest")
    sandbox_timeout_sec: int = 30
    max_output_chars: int = 4000

    PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
    MAX_CHARTS = 5
    MAX_CHART_BYTES = 5 * 1024 * 1024

    # --- MLflow tracking (local, git-ignored) ---
    mlflow_dir: Path = ROOT / "mlflow"
    mlflow_app_experiment: str = "olist-analyst-app"
    mlflow_eval_experiment: str = "olist-analyst-evals"

settings = Settings()
