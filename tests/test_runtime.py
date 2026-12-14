"""Pins on the runner behaviour that decides episode outcomes: infrastructure classification, attempts per episode
(Qwen 2 + one granted attempt = 3, Sonnet 2, Sonnet on TWP 4), the request contents sent to vLLM and the turn cap."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import loop as RC  # noqa: E402
from bimforesight.agent import prompts as PQ  # noqa: E402
from bimforesight.agent import qwen_vllm as CV  # noqa: E402
import test_replay as TR  # noqa: E402


class J:
    def __init__(self, attempts, grants=()):
        self.d = dict(attempts=attempts, grants=[dict(episode_id=g) for g in grants])


def att(eid, infra, final=False, k=1):
    return dict(state="finalized", runner="Q-cluster", episode_id=eid, attempt_id=f"{eid}-{k}", infra=infra,
                final=final, status="error" if infra else "completed", billing="zero")


class Infra(unittest.TestCase):
    def test_is_infra(self):
        for s in (408, 429, 500, 503, 529):
            self.assertTrue(RC.is_infra(dict(status="error", api_error_status=s)))
        self.assertTrue(RC.is_infra(dict(status="error", exception_infra=True)))
        for tr in (dict(status="error", api_error_status=400), dict(status="max_turns"), dict(status="truncated"),
                   dict(status="completed"), dict(status="error")):
            self.assertFalse(RC.is_infra(tr))


class Attempts(unittest.TestCase):
    def test_default_two_attempts(self):
        self.assertEqual(RC.MAX_ATTEMPTS, 2)
        self.assertIsNone(RC.mandatory_stop(J([att("e", True)]), False))
        self.assertEqual(RC.mandatory_stop(J([att("e", True), att("e", True, k=2)]), False)[0], "circuit_breaker")

    def test_grant_allows_a_third_attempt(self):
        two = [att("e", True), att("e", True, k=2)]
        self.assertIsNone(RC.mandatory_stop(J(two, grants=["e"]), False))
        self.assertEqual(RC.mandatory_stop(J(two + [att("e", True, k=3)], grants=["e"]), False)[0], "circuit_breaker")

    def test_twp_policy_four_attempts(self):
        three = [att("e", True, k=k) for k in (1, 2, 3)]
        with RC.run_policy(max_attempts=4, infra_unknown_cost_retries=True):
            self.assertIsNone(RC.mandatory_stop(J(three), False))
            self.assertEqual(RC.mandatory_stop(J(three + [att("e", True, k=4)]), False)[0], "circuit_breaker")
        self.assertEqual(RC.MAX_ATTEMPTS, 2)

    def test_final_attempt_never_retried(self):
        self.assertIsNone(RC.mandatory_stop(J([att("e", True), att("e", False, final=True, k=2)]), False))


class Requests(unittest.TestCase):
    def test_first_request_and_turn_cap(self):
        tr = None
        d = TR.TRACES / "mr48/qwen/a0"
        if not d.is_dir():
            self.skipTest("no traces")
        p = next(p for p in sorted(d.rglob("*.json")) if "infra_failed" not in p.parts)
        tr = T.load(p)
        sent = []

        class Capture(TR.FakeServer):
            def send(self, req, timeout=None, role="agent"):
                sent.append(req)
                return super().send(req, timeout, role)
        conv = CV.Conversation(TR.episode_of(tr), Capture(tr["turns"]), tr["arm_spec"], att=TR._Att())
        conv.run_until_answer()
        r = sent[0]
        self.assertEqual(r["messages"][0], {"role": "system", "content": PQ.SYSTEM_PROMPT})
        self.assertEqual(r["messages"][1]["content"], T.at(TR.episode_of(tr)["prompt"]).read_text(encoding="utf-8"))
        self.assertEqual((r["temperature"], r["top_p"], r["top_k"]), (0.6, 0.95, 20))
        self.assertEqual([t["function"]["name"] for t in r["tools"]],
                         ["get_building_summary", "list_elements", "query_spatial_box", "get_elements",
                          "get_related_elements"])
        self.assertLessEqual(len(sent), tr["max_turns"])
        self.assertEqual(tr["max_turns"], 30)


if __name__ == "__main__":
    unittest.main()
