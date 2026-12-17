"""Choose a run directory before importing worker and model settings."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BP_SCOPE = os.environ.get("MDS_BP_SCOPE", "off")
if BP_SCOPE not in {"off", "union", "pool"}:
    raise ValueError("MDS_BP_SCOPE must be off, union or pool")
OUT = (
    ROOT
    / "runs"
    / "five_cohorts"
    / ("e1_e9_no_bp" if BP_SCOPE == "off" else f"e1_e9_bp_{BP_SCOPE}")
)
