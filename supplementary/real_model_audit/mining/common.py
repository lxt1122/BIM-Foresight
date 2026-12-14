"""Paths of the edit-mining audit on the TU Wien and RWTH models (no model call).

Environment variables (shared with ../regeneration):
  AUDIT_MODELS  folder with the third-party models in the layout of ../models.json (default: <repo>/models); the
                prepared TU Wien IFC is read from <repo>/models/tuwien/prepared (python scripts/download_models.py tuwien-prepared)
  AUDIT_OUT     result folder (default: <system temp>/bimforesight_audit/out); mining results go to AUDIT_OUT/tuwien,
                RWTH results to AUDIT_OUT/rwth, and the regeneration audit's results are read from AUDIT_OUT
Inputs shipped with the repository: data/twp/preparation/tuwien_rooms.json (the curated room set) and
../tuwien_eligibility.json (which walls of the prepared model may be edited: eligibility.py).
The package's geometry module writes its own outputs under models/; the audit points it at AUDIT_OUT/tuwien instead.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.benchmark.twp import geom as G  # noqa: E402

REGENERATION_OUT = Path(os.environ.get("AUDIT_OUT", Path(tempfile.gettempdir()) / "bimforesight_audit" / "out"))
OUT = REGENERATION_OUT / "tuwien"
RWTH_OUT = REGENERATION_OUT / "rwth"
MODELS = Path(os.environ.get("AUDIT_MODELS", ROOT / "models"))
ROOMS = T.DATA / "twp" / "preparation" / "tuwien_rooms.json"
ELIG = HERE.parent / "tuwien_eligibility.json"
G.OUT = OUT
