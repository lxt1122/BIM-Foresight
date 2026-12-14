"""Stage-2 arms: P4 (same-context tool-backed self-review) and M2 (fresh-context critic, LangGraph).

P4 = one follow-up message after the first answer and stage2_turns = 30 extra turns. M2 = the three-node graph
answer -> critic -> revise: stage 1 is identical to A0; a fresh-context critic with the same query tools sees only
the parsed stage-1 prediction and returns {"missing", "wrong", "notes"} within critic_turns = 20; the primary agent
revises within max(revise_min_turns = 10, 30 - critic turns). A stage-2 attempt that ends without a parseable
answer falls back to the stage-1 answer."""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import TypedDict

from bimforesight.agent import qwen_vllm as CV
from bimforesight.agent import prompts as PQ
from bimforesight.agent.prompts import extract_answer, scoring_view

RC, S = CV.RC, CV.S
LANGGRAPH = "1.2.25"              # == requirements.txt; run_shard refuses an M2 shard on any other version
CRITIC_FAILED = "critic_failed"   # stage2 status when the critic gave no parseable review (revise skipped)
GRAPH_ARM_KEYS = ("stage2_turns", "critic_turns", "revise_min_turns", "critic_prompt", "revise_prompt")
TRACING_VARS = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")


def tracing_problem(env=None):
    env = os.environ if env is None else env
    on = [k for k in TRACING_VARS if str(env.get(k, "")).strip().lower() not in ("", "0", "false", "no", "off")]
    return f"LangSmith / LangChain tracing is on ({', '.join(on)}): unset it, nothing may leave the node" if on else None


def arm_problems(arm):
    """-> problems of a P4 (followups + stage2_turns) or M2 (graph "m2") arm; [] for any other arm"""
    if arm.get("graph") not in (None, "m2"):
        return [f"{arm.get('arm')}: unknown graph {arm.get('graph')!r}"]
    bad = []
    if arm.get("graph") == "m2":
        bad += [f"{arm['arm']}: m2 needs {k}" for k in GRAPH_ARM_KEYS if arm.get(k) is None]
        bad += [f"{arm['arm']}: m2 takes no followups"] if arm.get("followups") else []
        if not bad:
            bad += [f"{arm['arm']}: critic_prompt lacks {{answer}}"] if "{answer}" not in arm["critic_prompt"] else []
            bad += [f"{arm['arm']}: revise_prompt lacks {{review}}"] if "{review}" not in arm["revise_prompt"] else []
            if not 1 <= arm["critic_turns"] <= arm["stage2_turns"] - arm["revise_min_turns"]:
                bad.append(f"{arm['arm']}: critic_turns must leave revise_min_turns of stage2_turns")
    else:
        bad += [f"{arm.get('arm')}: {k} is for graph m2" for k in GRAPH_ARM_KEYS[1:] if arm.get(k) is not None]
        if arm.get("stage2_turns") is not None and len(arm.get("followups") or []) != 1:
            bad.append(f"{arm.get('arm')}: stage2_turns needs exactly one follow-up (P4)")
    if arm.get("stage2_turns") is not None and not (isinstance(arm["stage2_turns"], int) and arm["stage2_turns"] > 0):
        bad.append(f"{arm.get('arm')}: stage2_turns must be a positive integer")
    return bad


# ----------------------------------------------------------------------------- answers, prompts, review
def answer_checks(text):
    """-> the changed_checks list exactly as written in the answer the extraction rule extracts and parse_answer scores
    (malformed entries kept), or None when the text has no parseable answer"""
    text = extract_answer(text)
    if not PQ.parse_answer(text)["ok"]:
        return None
    return [c for c in PQ._top_level_objects(str(text)) if "changed_checks" in c[2]][-1][2]["changed_checks"]


def task_without_output(user_prompt):
    """the agent's task text without the trailing OUTPUT section (one answer format in the critic's message)"""
    if not user_prompt.endswith(PQ.OUTPUT_TEXT):
        raise RC.RunRefused("the task prompt does not end with agent.prompts.OUTPUT_TEXT")
    return user_prompt[:-len(PQ.OUTPUT_TEXT)].rstrip("\n")


def critic_message(user_prompt, template, checks):
    ans = json.dumps({"changed_checks": checks}, ensure_ascii=False)
    return task_without_output(user_prompt) + "\n\n" + template.rstrip("\n").replace("{answer}", ans)


def revise_message(template, review):
    rv = json.dumps({"missing": review["missing"], "wrong": review["wrong"], "notes": review.get("notes", "")},
                    ensure_ascii=False)
    return template.rstrip("\n").replace("{review}", rv)


def parse_review(text):
    """-> (review, error): the object holding the last "missing" key (the same rule as answers: brackets in the
    critic's prose do not hide it, an earlier object is never used), with "missing" and "wrong" both lists of
    strings; review = {missing, wrong, notes} (notes "" when absent or not a string); otherwise (None, why)"""
    if not text or not str(text).strip():
        return None, "empty"
    try:
        cands = [c for c in PQ._top_level_objects(extract_answer(str(text), "missing"))
                 if {"missing", "wrong"} <= set(c[2])]
    except (ValueError, RecursionError, OverflowError) as ex:
        return None, f"json: {type(ex).__name__}"
    if not cands:
        return None, "json: no top-level object with missing and wrong"
    _, _, obj, dup = cands[-1]
    if dup:
        return None, f"json: {dup}"
    if not all(isinstance(obj[k], list) and all(isinstance(x, str) for x in obj[k]) for k in ("missing", "wrong")):
        return None, "missing / wrong are not lists of strings"
    notes = obj.get("notes")
    return {"missing": obj["missing"], "wrong": obj["wrong"], "notes": notes if isinstance(notes, str) else ""}, None


# ----------------------------------------------------------------------------- stages
def record_first(conv):
    """end stage 1; -> the first answer (also tr["first_answer"]) or None when stage 2 is skipped"""
    rec = conv.end_stage("answer")
    tr = conv.tr
    checks = answer_checks(tr["final_text"]) if tr["status"] == "completed" else None
    if checks is None:
        tr["stage2"] = dict(ran=False, skipped_because=tr["status"] if tr["status"] != "completed" else "parse")
        return None
    tr["first_answer"] = dict(turn=tr["answers"][-1]["turn"], text=tr["final_text"],
                              terminal_reason=tr["terminal_reason"], checks=checks, stage1_turns=rec["n_turns"])
    return tr["first_answer"]


FALLBACK_STATUSES = ("completed", "max_turns", "truncated", CV.CONTEXT_EXHAUSTED)   # stage 2's expected non-answer exits


def settle_stage2(conv, stage):
    """end stage 2: the last parseable answer is final. The stage-1 answer stays final only after an expected
    non-answer exit of stage 2 (a reply without a parseable answer, the stage cap, length): tr["stage2"]["fallback"].
    content_filter, malformed_response and other model-side errors stay failed, as in A0; infra stays infra (re-run)."""
    tr, first = conv.tr, conv.tr["first_answer"]
    rec = conv.end_stage(stage)
    new = tr["status"] == "completed" and answer_checks(tr["final_text"]) is not None
    infra = RC.is_infra(tr)
    fallback = not new and not infra and rec["status"] in FALLBACK_STATUSES
    tr["stage2"] = dict(ran=True, stage=stage, status=rec["status"], terminal_reason=rec["terminal_reason"],
                        n_turns=rec["n_turns"], cap=rec["cap"], new_answer=new, infra=infra, fallback=fallback)
    if fallback:
        tr.update(status="completed", terminal_reason=first["terminal_reason"], final_text=first["text"])
    return new


def run_followups(conv, arm, r):
    """the arm's follow-ups after stage 1 (r = its result). P4 (stage2_turns set): one follow-up with its own cap,
    only after a parseable answer. Other arms: unchanged multi-turn, one cap over the episode."""
    if arm.get("stage2_turns") is None:
        for text in arm.get("followups") or []:
            if r != "answer":
                break
            conv.append_user(text)
            r = conv.run_until_answer()
        return r
    if record_first(conv) is None:
        return r
    conv.append_user(arm["followups"][0], cap=arm["stage2_turns"])
    conv.run_until_answer()
    settle_stage2(conv, "followup")
    return "answer" if conv.tr["status"] == "completed" else "stopped"


class M2State(TypedDict, total=False):
    episode_id: str
    arm: str
    stage1_status: str | None
    stage1_reason: str | None
    first_checks: list | None
    critic_status: str | None
    critic_reason: str | None
    critic_turns: int
    critic_review: dict | None
    critic_error: str | None
    critic_infra: bool
    critic_failed: bool
    revise_cap: int
    final_status: str | None


def build_graph(conv, arm):
    """the compiled M2 graph for one episode; `conv` is the agent's (stage-1) Conversation. LangGraph is imported
    here, so the other arms (and env-check) run without it."""
    from langgraph.graph import END, START, StateGraph

    def answer(s):
        conv.run_until_answer()
        first = record_first(conv)
        return dict(stage1_status=conv.tr["status"], stage1_reason=conv.tr["terminal_reason"],
                    first_checks=first["checks"] if first else None)

    def critic(s):
        c = CV.Conversation(conv.ep, conv.server, conv.arm, role="critic", deadline=conv.deadline, parent=conv,
                            first_user=critic_message(conv.user_prompt, arm["critic_prompt"], s["first_checks"]))
        c.begin_stage(arm["critic_turns"])
        c.run_until_answer()
        rec = c.end_stage("critic")
        infra = RC.is_infra(c.tr)
        if infra:                                    # the episode is infra: archived and re-run
            CV._fail(conv.tr, "error", f"critic:{c.tr['terminal_reason']}", exception_infra=True,
                     **{k: c.tr[k] for k in ("api_error_status", "error_body", "exception") if c.tr.get(k) is not None})
            review, err = None, "infra"
        elif c.tr["status"] == "completed":
            review, err = parse_review(c.tr["final_text"])
        else:
            review, err = None, f"no reply: {c.tr['status']}"
        failed = err is not None and not infra
        conv.tr["critic"] = dict(status=c.tr["status"], terminal_reason=c.tr["terminal_reason"], n_turns=rec["n_turns"],
                                 cap=rec["cap"], text=c.tr.get("final_text"), review=review, error=err,
                                 message=c.messages[1]["content"])
        if failed:                                   # no review: revise is skipped, the stage-1 answer stays final
            conv.tr["stage2"] = dict(ran=True, stage="critic", status=CRITIC_FAILED, terminal_reason=err, n_turns=0,
                                     cap=None, new_answer=False, infra=False, fallback=True)
        return dict(critic_status=c.tr["status"], critic_reason=c.tr["terminal_reason"], critic_turns=rec["n_turns"],
                    critic_review=review, critic_error=err, critic_infra=infra, critic_failed=failed,
                    revise_cap=max(arm["revise_min_turns"], arm["stage2_turns"] - rec["n_turns"]),
                    **(dict(final_status=conv.tr["status"]) if failed else {}))

    def revise(s):
        conv.append_user(revise_message(arm["revise_prompt"], s["critic_review"]), cap=s["revise_cap"])
        conv.run_until_answer()
        settle_stage2(conv, "revise")
        return dict(final_status=conv.tr["status"])

    g = StateGraph(M2State)
    g.add_node("answer", answer)
    g.add_node("critic", critic)
    g.add_node("revise", revise)
    g.add_edge(START, "answer")
    g.add_conditional_edges("answer", lambda s: END if s.get("first_checks") is None else "critic", ["critic", END])
    g.add_conditional_edges("critic", lambda s: END if s.get("critic_infra") or s.get("critic_failed") else "revise",
                            ["revise", END])
    g.add_edge("revise", END)
    return g.compile()


def run_m2(conv, arm):
    ""
    bad = tracing_problem()
    if bad:
        raise RC.RunRefused(bad)
    st = build_graph(conv, arm).invoke(dict(episode_id=conv.ep["episode_id"], arm=arm["arm"]),
                                       {"recursion_limit": 10})
    conv.tr["m2_state"] = json.loads(json.dumps(st))
    return st


# ----------------------------------------------------------------------------- metrics and scoring
STAGE_FIELDS = ["stage1_turns", "stage2_ran", "stage2_new_answer", "stage2_status", "stage2_turns",
                "critic_turns", "critic_status", "critic_review_ok", "critic_error"]


def stage_metrics(tr):
    """metrics.csv columns: whether stage 2 ran and ended with a new answer, the critic's turns and whether its review
    parsed (blank for arms without stage 2)"""
    s2, cr = tr.get("stage2"), tr.get("critic")
    if s2 is None:
        return {k: None for k in STAGE_FIELDS}
    return dict(stage1_turns=(tr["stages"][0]["n_turns"] if tr.get("stages") else None), stage2_ran=s2["ran"],
                stage2_new_answer=s2.get("new_answer"), stage2_status=s2.get("status") or s2.get("skipped_because"),
                stage2_turns=s2.get("n_turns"), critic_turns=cr["n_turns"] if cr else None,
                critic_status=cr["status"] if cr else None,
                critic_review_ok=(cr["error"] is None) if cr else None, critic_error=cr["error"] if cr else None)
