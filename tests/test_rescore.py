"""Re-score every shipped run from its traces and compare all outcome columns with the shipped scores.csv (and the
Sonnet token_axes.csv). Needs the traces of the GitHub Release; skipped without them:
  BIMFORESIGHT_TRACES=<release>/traces python -m unittest tests.test_rescore"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import score_run as SR  # noqa: E402

TRACES = Path(os.environ.get("BIMFORESIGHT_TRACES", ROOT.parent / "BIM-Foresight-release" / "traces"))
RUNS = ("probe_h/qwen", "probe_h/sonnet", "mr48/qwen/a0", "mr48/qwen/p1_p2", "mr48/qwen/p4_m2", "mr48/qwen/i1_i2",
        "hx/qwen/a0", "twp/qwen/a0_m2", "mr48/sonnet/a0", "mr48/sonnet/p2", "mr48/sonnet/p4_m2", "mr48/sonnet/i1_i2",
        "twp/sonnet/a0")


class Rescore(unittest.TestCase):
    def test_every_run(self):
        if not TRACES.is_dir():
            self.skipTest(f"no traces at {TRACES}")
        for run in RUNS:
            with self.subTest(run=run):
                shipped, new, missing = SR.score_rows(ROOT / "results" / run, TRACES / run)
                self.assertEqual(missing, [])
                self.assertEqual(len(new), len(shipped))
                self.assertEqual(SR.compare(shipped, new), [])


if __name__ == "__main__":
    unittest.main()
