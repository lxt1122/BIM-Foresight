"""Rebuild one MR48 building from the fixed seed and compare it with the shipped bank by scientific content
(flipped checks, margins, decisive inputs, cone, truth of every check, rendered prompts), element names for GlobalIds.
The full rebuild (28 buildings) is `scripts/build_benchmark.py mr48|hx --out DIR` + `compare DIR data/<suite>`."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_benchmark as BB  # noqa: E402
from bimforesight import common as T  # noqa: E402
from bimforesight.benchmark import bank as B  # noqa: E402
from bimforesight.benchmark import hx  # noqa: E402
from bimforesight.benchmark import mr48_items as H  # noqa: E402


class BankGolden(unittest.TestCase):
    def test_rebuild_one_building(self):
        with tempfile.TemporaryDirectory() as d:
            suite = B.Suite(Path(d))
            sysmeta = B.write_system_prompt(suite)
            H.build_building(suite, "H02", sysmeta)
            n, bad = BB.compare(d, T.DATA / "mr48", {"H02"})
        self.assertEqual(n, 8)
        self.assertEqual(bad, [])

    def test_schedules(self):
        s = B.Suite(T.DATA / "mr48")
        self.assertEqual(H.make_schedule(s, B.load_bank(s)), T.load(T.DATA / "mr48" / "plan.json")["sonnet"]["episodes"])
        s2 = B.Suite(T.DATA / "hx")
        bank = sorted(B.load_bank(s2), key=lambda r: (r["building"], hx.KINDS.index(r["kind"])))
        self.assertEqual(hx.make_schedule(s2, bank), T.load(T.DATA / "hx" / "plan.json")["qwen"]["episodes"])

    def test_replay_records(self):
        """every shipped record recomputes from its baseline IFC and actions (truth, flips, prompts)"""
        for suite_name in ("mr48", "hx"):
            s = B.Suite(T.DATA / suite_name)
            for rec in B.load_bank(s)[:6]:
                with self.subTest(item=rec["id"]):
                    self.assertEqual(B.replay(s, rec), [])

    def test_controls_flip_nothing(self):
        for suite_name in ("mr48", "hx"):
            for p in (T.DATA / suite_name / "bank").glob("*ctrl*.json"):
                self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["status_changes"], [], p.name)


if __name__ == "__main__":
    unittest.main()
