"""The journal pipeline has a dedicated, resumable output directory."""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "runs" / "journal"
