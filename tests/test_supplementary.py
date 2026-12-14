"""Re-run the offline supplementary steps and compare every number with the shipped JSONs (supplementary/).

  python -m unittest tests.test_supplementary
  BIMFORESIGHT_TRACES=<release>/traces python -m unittest tests.test_supplementary     # + the trace-based EOS steps
  BIMFORESIGHT_SLOW=1 python -m unittest tests.test_supplementary                     # + the Probe T rebuild (~3 min)

The steps that need the third-party IFC models (real-model audit, RWTH / DCR dump size), the engine cross-check (over
an hour on one process) and every model call are not run here; supplementary/ lists their commands.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / "supplementary"
for p in (ROOT, SUP, SUP / "full_state_pilots", SUP / "probe_t", SUP / "eos_sensitivity", SUP / "rule_consistency",
          SUP / "real_model_audit", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import same_numbers as SN  # noqa: E402

TRACES = Path(os.environ.get("BIMFORESIGHT_TRACES", ROOT.parent / "BIM-Foresight-release" / "traces"))


def shipped(rel):
    return json.loads((SUP / rel).read_text(encoding="utf-8"))


def same(new, rel, ignore=()):
    return SN.differences(json.loads(json.dumps(new, default=str)), shipped(rel), ignore)


class FullStatePilots(unittest.TestCase):
    def test_three_room(self):
        import score_three_room as M
        self.assertEqual(same(M.run()["summary"], "full_state_pilots/three_room_summary.json"), [])

    def test_scale(self):
        import score_scale as M
        self.assertEqual(same(M.run()[2], "full_state_pilots/scale_summary.json"), [])

    def test_decoy(self):
        import score_decoy as M
        self.assertEqual(same(M.run()[1], "full_state_pilots/decoy_summary.json"), [])

    def test_multilayer(self):
        import score_multilayer as M
        self.assertEqual(same(M.run()[2], "full_state_pilots/multilayer_summary.json"), [])

    def test_qwen(self):
        import score_qwen_full_state as M
        self.assertEqual(same(M.run()[2], "full_state_pilots/qwen_full_state_summary.json"), [])


class ProbeT(unittest.TestCase):
    def test_rescore(self):
        import csv
        import score as M
        import score_run as SR
        rows, summ = M.run()
        with open(SUP / "probe_t" / "scores.csv", encoding="utf-8", newline="") as fh:
            self.assertEqual(SR.compare(list(csv.DictReader(fh)), rows), [])
        self.assertEqual(same(summ, "probe_t/summary.json"), [])
        self.assertEqual(summ["decision"]["signal"]["genuine_miss_episodes"]["num"], 5)

    @unittest.skipUnless(os.environ.get("BIMFORESIGHT_SLOW"), "set BIMFORESIGHT_SLOW=1 for the Probe T rebuild")
    def test_rebuild(self):
        import build as B
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(B.main(["--out", td, "--compare"]), 0)


class EOS(unittest.TestCase):
    def test_part2(self):
        import resample_eos as M
        self.assertEqual(same(M.summarize(), "eos_sensitivity/part2_summary.json"), [])

    def test_sensitivity_from_shipped_drop_list(self):
        import sensitivity as M
        self.assertEqual(same(M.run(traces=None), "eos_sensitivity/sensitivity_mr48.json"), [])

    @unittest.skipUnless(TRACES.is_dir(), f"no traces at {TRACES}")
    def test_trace_steps(self):
        import premature_eos as PE
        import summarize_eos as SE
        import contexts as CX
        self.assertEqual(same(PE.count(TRACES), "eos_sensitivity/premature_turns.json"), [])
        self.assertEqual(same(SE.summarize(TRACES), "eos_sensitivity/part1_summary.json"), [])
        ref = json.loads((TRACES / "eos" / "contexts.json").read_text(encoding="utf-8"))
        self.assertEqual(CX.compare(CX.build(TRACES), ref), [])


class RuleConsistency(unittest.TestCase):
    def test_counts(self):
        import audit as M
        n = M.audit()
        self.assertEqual(same(n, "rule_consistency/rule_consistency.json"), [])
        self.assertEqual((n["rooms"], n["r5_r6_mismatches"], n["r7_room_states"], n["r7_mismatches"]), (576, 0, 6144, 0))


class DumpSize(unittest.TestCase):
    def test_procedural_buildings(self):
        import dump_size as M
        rows = {r["building"]: r for r in shipped("real_model_audit/dump_size.json")["buildings"]}
        for sid, (path, af) in M.PROCEDURAL.items():
            with self.subTest(building=sid):
                self.assertEqual(SN.differences(M.procedural(sid, path, af), rows[sid], ignore=M.TIMES), [])


if __name__ == "__main__":
    unittest.main()
