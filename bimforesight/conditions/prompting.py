"""Prompt-only arms P1 (visible step-by-step reasoning before the JSON answer) and P2 (rule-agnostic impact
checklist + "do not assume"): their texts are read verbatim from prompts/."""
from __future__ import annotations

from bimforesight import common as T

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AP = T.PROMPTS_DIR
RUN_ARMS = T.DATA / "arms" / "qwen_p1_p2.json"


def suffix(name):
    return "\n\n" + (AP / name).read_text(encoding="utf-8").rstrip("\n")


def approved():
    """{arm: {user_suffix, system_suffix?}} from the files"""
    return dict(P1=dict(user_suffix=suffix("P1_suffix.txt"), system_suffix=suffix("P1_system.txt")),
                P2=dict(user_suffix=suffix("P2_suffix.txt")))


NOTES = dict(P1="explicit chain of thought (prompts/P1_suffix.txt + P1_system.txt)",
             P2="generic impact checklist + no-assume (prompts/P2_suffix.txt)")


def run_arms():
    return [dict(arm=a, repeats=2, note=NOTES[a], **s) for a, s in approved().items()]


def write():
    RUN_ARMS.write_text(json.dumps(run_arms(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return [str(RUN_ARMS)]


if __name__ == "__main__":
    print(write())
