"""Shared code of the full-state calibration pilots: reply parsers, per-check scoring, intervals, the CLI runner."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]          # supplementary/full_state_pilots
ROOT = HERE.parents[1]                              # repository root
DATA = HERE / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
