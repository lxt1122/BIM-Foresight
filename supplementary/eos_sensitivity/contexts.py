"""EOS diagnostic inputs: the 25 premature-EOS replies and 25 matched controls as generation contexts; no model call.

  python supplementary/eos_sensitivity/contexts.py [--traces DIR] [--out contexts.json] [--check RELEASE_CONTEXTS]

Per reply: the wire messages of the request that produced it (its role's conversation: the agent's own, or for M2's
critic its own conversation from tr["critic"]["message"]), the tool list (agent.qwen_vllm.episode_tools), the reply's
reasoning text and its token counts.

Control rule (fixed before any scoring): for each failing reply, in the order of premature_eos.turns(), the reply of
the same run and the same role whose completion_tokens is nearest to it, among replies whose reasoning ended normally
(finish_reason tool_calls, or stop with content), not already a control; ties by episode id and turn.

The Release ships this file as traces/eos/contexts.json; --check compares a rebuild with it (every field except the
run label) and exits 1 on any difference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import premature_eos as PE  # noqa: E402
from bimforesight.agent import qwen_runs as CR  # noqa: E402

CV, T = CR.CV, CR.T
PQ = CV.S.PQ
PLANS = ("data/mr48/plan.json", CR.PLAN_HX, CR.PLAN_TWP)
EOS_IDS = (248046, 248044)
ARMS = {a["arm"]: a for a in T.load(T.DATA / "arms" / "qwen_i1_i2.json")}


def plan_eps():
    out = {}
    for p in PLANS:
        out.update(CR.plan_episodes(p))
    return out


def wire_assistant(x):
    m = {"role": "assistant", "content": x.get("content")}
    if x.get("tool_calls"):
        m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in x["tool_calls"]]
    if x.get("reasoning") is not None:
        m["reasoning_content"] = x["reasoning"]
    return m


def messages_for(tr, ep, turn_no):
    """the wire messages of the request that produced turn `turn_no` (its role's conversation), and problems"""
    turns = tr["turns"]
    target = next(x for x in turns if int(x["turn"]) == turn_no)
    role = target.get("role") or "agent"
    arm = dict(tr.get("arm_spec") or {})
    if arm.get("item_suffix"):                          # the candidate list as shipped (data/arms binds it)
        arm["item_suffix"] = ARMS[arm["arm"]]["item_suffix"]
    bad = []
    system = PQ.SYSTEM_PROMPT + (arm.get("system_suffix") or "")
    if role == "critic":
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": tr["critic"]["message"]}]
    else:
        user = T.at(ep["prompt"]).read_text(encoding="utf-8") + (arm.get("user_suffix") or "") + \
            CV.item_suffix(arm, dict(ep, item_episode_id=tr.get("item_episode_id") or ep["episode_id"]))
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        fr = tr.get("first_request") or {}
        if fr and (T.sha(system) != fr.get("system_sha256") or T.sha(user) != fr.get("user_sha256")):
            bad.append("system / user sha256 differs from first_request")
    calls = tr.get("tool_calls") or []
    appends = {int(a["after_turn"]): a["content"] for a in tr.get("user_appends") or []}
    for x in turns:
        k = int(x["turn"])
        if k >= turn_no:
            break
        if (x.get("role") or "agent") == role:
            msgs.append(wire_assistant(x))
            for c in calls:
                if int(c["turn_at_dispatch"]) == k and (c.get("role") or "agent") == role:
                    msgs.append({"role": "tool", "tool_call_id": c.get("tool_use_id"), "content": c.get("result") or ""})
        if role == "agent" and k in appends:              # P4 follow-up / M2 revise (after_turn counts every role)
            msgs.append({"role": "user", "content": appends[k]})
    return msgs, bad


def normal(x):
    return x.get("finish_reason") == "tool_calls" or (x.get("finish_reason") == "stop" and (x.get("content") or "").strip())


def build(root=None):
    eps = plan_eps()
    loaded = {}

    def tr_of(run, eid):
        if (run, eid) not in loaded:
            p = next(p for p in PE.traces(run, root) if p.stem == eid)
            loaded[(run, eid)] = PE.load(p)
        return loaded[(run, eid)]
    fails = PE.turns(root=root)
    pool = []
    for run in PE.RUN_NAMES:
        for p in PE.traces(run, root):
            t = PE.load(p)
            for x in t.get("turns") or []:
                if normal(x) and (x.get("usage") or {}).get("completion_tokens"):
                    pool.append((run, t["episode_id"], int(x["turn"]), x.get("role") or "agent",
                                 x["usage"]["completion_tokens"]))
    used, ctx = set(), []
    for run, eid, arm, x in fails:
        role, n = x.get("role") or "agent", x["usage"]["completion_tokens"]
        cand = sorted((abs(c[4] - n), c[1], c[2], c) for c in pool if c[0] == run and c[3] == role and c[:3] not in used)
        c = cand[0][3]
        used.add(c[:3])
        for kind, (r, e, tn) in (("fail", (run, eid, int(x["turn"]))), ("control", c[:3])):
            tr = tr_of(r, e)
            ep = eps[tr.get("item_episode_id") or e.split("__" + tr.get("arm", ""))[0]]
            turn = next(y for y in tr["turns"] if int(y["turn"]) == tn)
            msgs, bad = messages_for(tr, ep, tn)
            u = turn["usage"]
            log = [m for m in tr.get("max_tokens_log") or [] if int(m["turn"]) == tn]
            ctx.append(dict(id=f"{kind}:{e}:t{tn}", kind=kind, pair=f"{eid}:t{x['turn']}", run=r, arm=tr.get("arm"),
                            family=PE.FAMILY[r], episode_id=e, turn=tn,
                            role=turn.get("role") or "agent", finish_reason=turn.get("finish_reason"),
                            prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"],
                            reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                            max_tokens_sent=log[0]["max_tokens"] if log else (98304 if PE.FAMILY[r] == "TWP" else 65536),
                            reasoning=turn.get("reasoning") or "", content=turn.get("content"),
                            messages=msgs, tools=CV.episode_tools(ep), problems=bad))
    return dict(eos_ids=list(EOS_IDS), n=len(ctx), contexts=ctx)


def compare(new, ref):
    bad = []
    if [c["id"] for c in new["contexts"]] != [c["id"] for c in ref["contexts"]]:
        bad.append("context ids or order differ")
    for a, b in zip(new["contexts"], ref["contexts"]):
        bad += [f"{a['id']}: {k}" for k in b if k != "run" and a.get(k) != b[k]]
    return bad


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default=str(PE.TRACES))
    ap.add_argument("--out")
    ap.add_argument("--check", help="the Release's traces/eos/contexts.json")
    a = ap.parse_args(argv)
    if not Path(a.traces).is_dir():
        print(f"skip: no traces at {a.traces}")
        return 0
    res = build(a.traces)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res) + "\n", encoding="utf-8")
    print(f"{res['n']} contexts ({sum(c['kind'] == 'fail' for c in res['contexts'])} failing)")
    if a.check:
        bad = compare(res, json.loads(Path(a.check).read_text(encoding="utf-8")))
        print(f"contexts: {'same as ' + Path(a.check).name if not bad else str(len(bad)) + ' differences'}")
        for x in bad[:20]:
            print("  ", x)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
