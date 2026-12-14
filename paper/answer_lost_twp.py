"""For every unscoreable episode on a damaging record: the cause (scores status: truncated, context_exhausted, or parse
when the run completed without a parseable answer), the turn where it ended and the completion tokens of its last
answered turn, whether a flipped check's subject id (room for route_distance, corridor for corridor_width, exit for
served_area) occurs as a word in the reasoning text (every turn, every role), and whether the episode had already
been delivered the tools it needed, by trace_pointer.py's tool-delivery rule adapted to the TWP families: the flip
subject, or (for a door exit) its host wall, was returned by get_elements, used as a get_related_elements source, or
returned as a related element by get_related_elements (side column: its id anywhere in a delivered result).
For each genuine miss (scoreable, a truth flip missed): the item, the truth flips and the final answer's list.

Usage (repository root, the analysis environment's python): python -I paper/answer_lost_twp.py <run dir>
       <out.json>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import csv, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
from bimforesight.conditions import rule_map_twp as W  # noqa: E402

T = W.T


def delivered(tr):
    got, src, ret, text = set(), set(), set(), []
    for c in tr.get("tool_calls") or []:
        if not c.get("delivered"):
            continue
        text.append(c.get("result") or "")
        try:
            j = json.loads(c.get("result") or "")
        except ValueError:
            continue
        if not isinstance(j, dict):
            continue
        if c["name"] == "get_elements":
            got |= {e.get("id") for e in j.get("elements") or [] if isinstance(e, dict)}
        elif c["name"] == "get_related_elements":
            src |= set((c.get("args") or {}).get("element_ids") or [])
            ret |= {i.get("id") for i in j.get("items") or [] if isinstance(i, dict)}
    return got, src, ret, "\n".join(text)


def final_list(text):
    """the last changed_checks list in the final text, as written"""
    if not isinstance(text, str):
        return None
    i = text.rfind('"changed_checks"')
    if i < 0:
        return None
    j = text.find("[", i)
    try:
        return json.JSONDecoder().raw_decode(text, j)[0]
    except ValueError:
        return None


def main(run_dir, out, trace_dir):
    run_dir = Path(run_dir)
    bank = {p.stem: T.load(p) for p in (W.TWP_DIR / "bank").glob("*.json")}
    traces = C.trace_index(trace_dir)
    sc = list(csv.DictReader(open(run_dir / "scores.csv", encoding="utf-8", newline="")))
    g = W.TwpGraph()
    lost, genuine = [], []
    for r in sorted(sc, key=lambda x: (x["arm"], x["episode_id"])):
        rec = bank[r["edit"]]
        if rec["role"] != "damaging":
            continue
        tr = json.loads(traces[r["episode_id"]].read_text(encoding="utf-8"))
        flips = rec["status_changes_alias"]
        if r["scoreable"] != "True":
            subj = [c.split(":", 1)[1] for c in flips]
            reasoning = "\n".join(t.get("reasoning") or "" for t in tr.get("turns") or [])
            got, src, ret, text = delivered(tr)
            ids = set(subj) | {j for s in subj for _, rel, j in g.edges.get(s, ()) if rel == "hosted_by"}
            turns = tr.get("turns") or []
            last = next((t for t in reversed(turns) if (t.get("usage") or {}).get("completion_tokens") is not None), {})
            lost.append(dict(arm=r["arm"], episode=r["episode_id"].replace("__REL-Query__R1", ""), cell=f"{rec['cell']['family']} {rec['cell']['hop_class']}",
                             flips=flips, cause={"truncated": "truncated", "context_exhausted": "context_exhausted"}.get(
                                 r["status"], "parse" if r["status"] == "completed" else r["status"]),
                             ended_turn=len(turns), last_turn_role=last.get("role"),
                             last_turn_completion_tokens=(last.get("usage") or {}).get("completion_tokens"),
                             last_turn_finish=last.get("finish_reason"),
                             final_content_empty=not (tr.get("final_text") or "").strip(),
                             flip_id_in_reasoning=any(re.search(rf"\b{re.escape(s)}\b", reasoning) for s in subj),
                             subject_fetched=bool(ids & got), related_source=bool(ids & src),
                             related_returned=bool(ids & ret),
                             tools_delivered=bool(ids & (got | src | ret)),
                             id_in_any_result=any(f'"{i}"' in text for i in ids),
                             stage2=(tr.get("stage2") or {}).get("status") or (tr.get("stage2") or {}).get("skipped_because")))
        elif int(r["misses"] or 0) > 0:
            genuine.append(dict(arm=r["arm"], episode=r["episode_id"].replace("__REL-Query__R1", ""),
                                cell=f"{rec['cell']['family']} {rec['cell']['hop_class']}", flips=flips,
                                missed=r["missed_ids"].split(), final_list=final_list(tr.get("final_text")),
                                false_pos_ids=r["false_pos_ids"].split()))
    summary = {}
    for arm in sorted({x["arm"] for x in lost}):
        L = [x for x in lost if x["arm"] == arm]
        summary[arm] = dict(n=len(L), flip_id_in_reasoning=sum(x["flip_id_in_reasoning"] for x in L),
                            tools_delivered=sum(x["tools_delivered"] for x in L),
                            by_cause={c: sum(x["cause"] == c for x in L) for c in sorted({x["cause"] for x in L})})
    res = dict(note="reasoning text is read only here (as on MR48); unscoreable damaging episodes and genuine misses",
               summary=summary, answer_lost=lost, genuine_misses=genuine)
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
