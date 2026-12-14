"""P4 / M2 arm definitions."""
from __future__ import annotations

from bimforesight import common as T

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AP = T.PROMPTS_DIR
FILES = dict(followup="P4_followup.txt", critic="M2_critic.txt", revise="M2_revise.txt")
STAGE2_TURNS, CRITIC_TURNS, REVISE_MIN_TURNS = 30, 20, 10


def text(name):
    return (AP / name).read_text(encoding="utf-8")


def approved():
    """{arm: the arm's stage-2 keys} from the files"""
    return dict(P4=dict(followups=[text(FILES["followup"])], stage2_turns=STAGE2_TURNS),
                M2=dict(graph="m2", stage2_turns=STAGE2_TURNS, critic_turns=CRITIC_TURNS,
                        revise_min_turns=REVISE_MIN_TURNS, critic_prompt=text(FILES["critic"]),
                        revise_prompt=text(FILES["revise"])))


NOTES = dict(P4="same-context self-review: stage 1 = A0, then prompts/P4_followup.txt with 30 more turns",
             M2="fresh-context critic (LangGraph): stage 1 = A0, critic <= 20 turns (prompts/M2_critic.txt), "
                "revise >= 10 of the 30 stage-2 turns (prompts/M2_revise.txt)")


def run_arms():
    return [dict(arm=a, repeats=2, note=NOTES[a], **s) for a, s in approved().items()]


if __name__ == "__main__":
    print(json.dumps(run_arms(), indent=1, ensure_ascii=False))
