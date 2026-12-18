from config import settings
from pathlib import Path

AVAILABLE_LIBS = "pandas, numpy, scipy, matplotlib"   # must match sandbox/requirements.txt

PREAMBLE = """\
import sqlite3
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_rows", 50)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)

conn = sqlite3.connect("file:/data/olist.sqlite?mode=ro", uri=True)
conn.execute("PRAGMA query_only = ON;")

exec(compile(open("/work/code.py").read(), "code.py", "exec"))
"""

def _build_docker_cmd(container_name: str, workdir: Path) -> list[str]:

    """Build hardened docker run flags with no network, read-only root, and strict limits."""
    return [

        # 1. Container lifecycle & naming
        settings.docker_bin,
        "run",
        "--rm",                                         # Ephemeral: auto-delete on exit
        "--name", container_name,                       # Enables force-kill on timeout

        # 2. Security isolation (zero-trust)
        "--network=none",                               # No internet / outbound calls
        "--read-only",                                  # Immutable container root FS
        "--cap-drop=ALL",                               # Drop Linux capabilities
        "--security-opt=no-new-privileges",             # Prevent privilege escalation
        "--user=65534:65534",                            # Run as unprivileged nobody user

        # 3. Resource caps (prevent crashes / fork bombs)
        "--memory=512m",                                # Cap RAM
        "--memory-swap=512m",                           # Disable swap abuse
        "--cpus=1.0",                                   # Cap CPU
        "--pids-limit=64",                              # Prevent fork bombs

        # 4. File mounts & environment
        "-e", "MPLCONFIGDIR=/work/.mpl",                  # Avoid read-only home cache warnings
        "-v", f"{settings.db_path}:/data/olist.sqlite:ro", # Read-only Olist DB mount
        "-v", f"{workdir}:/work:rw",                      # Isolated scratch folder
        "-w", "/work",

        # 5. Image & script command
        settings.sandbox_image,
        "python", "-I", "/work/analysis.py",            # Isolated Python execution
    ]
