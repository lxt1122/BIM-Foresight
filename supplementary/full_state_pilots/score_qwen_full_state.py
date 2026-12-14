"""Score Qwen3.5-27B (bf16) on nine three-room prompts from the stored replies; no model call.

  python supplementary/full_state_pilots/score_qwen_full_state.py [--out DIR] [--check]

The nine calls are the three-room pilot's step2_core calls of the damaging edits LD03 (LOCAL), JD01 (JOIN) and RD01
(REMOTE) under GEO, REL and BEH, with the same system prompt and user prompts (data/three_room_calls.json). Scoring is
the three-room scorer (score_three_room.py, pilotkit.scoring) on `response`, the generated text after the `</think>`
token (run_qwen_full_state.py); a reply whose thinking never closed has no answer and is an interface failure
(0 detections, never a substantive miss). The Sonnet reference is the three-room pilot's score of the same nine calls.
The written rule was: a model qualifies when all 9 calls are present, >= 7/9 replies parse and class-flip recall is
>= 0.33 under GEO or REL.

Outputs (with --out): qwen_full_state_scores.csv, qwen_full_state_check_scores.csv, qwen_full_state_summary.json.
--check compares the summary with the shipped qwen_full_state_summary.json. Paper number: 8/8 parseable replies
correct (8 of 9 parse; RD01_GEO's thinking did not close within 16,384 tokens).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotkit import DATA, HERE  # noqa: E402
from pilotkit import scoring as S  # noqa: E402
import same_numbers  # noqa: E402
import score_three_room as TR  # noqa: E402

REPLIES = DATA / "qwen_full_state_replies.jsonl"
EDITS = ("LD03", "JD01", "RD01")
CONDS = ("GEO", "REL", "BEH")
CLASSES = {"LD03": "LOCAL", "JD01": "JOIN", "RD01": "REMOTE"}
PARSE_MIN, RECALL_MIN = 7, 0.33
LABEL = {"Qwen/Qwen3.5-9B": "9B", "Qwen/Qwen3.5-27B": "27B"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def score_line(line, bank, plan):
    """-> (call_row, check_rows). Raises on a prompt-hash / plan mismatch (a wrong input is never scored)."""
    p = plan.get(line["call_id"])
    if p is None or p["prompt_sha256"] != line["prompt_sha256"] or p["edit"] != line["edit"] or p["cond"] != line["cond"]:
        raise ValueError(f"{line['call_id']}: line does not match the three-room plan (prompt sha / edit / cond)")
    e = bank[line["edit"]]
    closed = bool(line.get("think_closed"))
    resp = line.get("response") or ""
    parsed, rows = S.score_call(e, resp if closed else "")
    if not closed:
        parsed = dict(parsed, ok=False, error=f"think_not_closed (cap {line.get('output_tokens')} tokens)")
        rows = [dict(x, pred_after="", pred_before_field="", before_field_mismatch=False, outcome="unparseable",
                     correct=False, error_tag="interface_failure") for x in rows]
    summ = S.call_summary(e, parsed, rows)
    model = LABEL.get(line["model_repo"], line["model_repo"])
    base = dict(model=model, model_repo=line["model_repo"], model_revision=line["model_revision"],
                quantization=line.get("quantization"), decoding=(line.get("decoding") or {}).get("mode"),
                call_id=line["call_id"], seq=line["seq"], edit=e["id"], cls=e["cls"], role=e["role"],
                scene=e["scene"], cond=line["cond"], step=line["step"])
    tele = dict(think_closed=closed, finish=line.get("finish"), retry_16384=line.get("retry_16384"),
                degenerate=line.get("degenerate"), thinking_tokens=line.get("thinking_tokens"),
                output_tokens=line.get("output_tokens"), answer_tokens=line.get("answer_tokens"),
                input_tokens=line.get("input_tokens"), latency_s=line.get("latency_s"),
                batch_size=line.get("batch_size"), batch_peak_vram_gb=line.get("batch_peak_vram_gb"),
                max_repeat_32=line.get("max_repeat_32"))
    return dict(base, **tele, **summ), [dict(base, **x) for x in rows]


def dist(vals):
    v = [float(x) for x in vals if x not in (None, "")]
    if not v:
        return dict(n=0, min=None, median=None, mean=None, max=None)
    return dict(n=len(v), min=min(v), median=statistics.median(v), mean=round(sum(v) / len(v), 1), max=max(v))


def cf_recall(check_rows, cond=None, cls=None):
    rows = [x for x in check_rows if x["class_flip"] and x["role"] == "damaging"
            and (cond is None or x["cond"] == cond) and (cls is None or x["cls"] == cls)]
    return S.prop(sum(x["outcome"] == "hit" for x in rows), len(rows))


def model_summary(call_rows, check_rows):
    n = len(call_rows)
    expected = {f"{e}_{k}" for e in EDITS for k in CONDS}
    got = {r["call_id"] for r in call_rows}
    parse_ok = sum(r["scoreable"] for r in call_rows)
    rec = {k: cf_recall(check_rows, cond=k) for k in CONDS}
    out = dict(calls=n, missing_calls=sorted(expected - got), duplicate_calls=n - len(got),
               parseable=S.prop(parse_ok, len(expected)),
               parse_errors={r["call_id"]: r["parse_error"] for r in call_rows if not r["scoreable"]},
               class_flip_recall=rec,
               class_flip_recall_by_class={CLASSES[e]: {k: cf_recall(check_rows, cond=k, cls=CLASSES[e]) for k in CONDS}
                                           for e in EDITS},
               false_pos_on_unchanged=sum(r["false_pos_unchanged"] for r in call_rows),
               calls_with_false_pos=sum(r["false_pos_unchanged"] > 0 for r in call_rows),
               exact=sum(r["exact"] for r in call_rows), entry_errors=sum(r["n_entry_errors"] for r in call_rows),
               all_unchanged=sum(r["all_unchanged"] for r in call_rows),
               retries_16384=sum(bool(r["retry_16384"]) for r in call_rows),
               degenerate=sum(bool(r["degenerate"]) for r in call_rows),
               thinking_tokens=dist(r["thinking_tokens"] for r in call_rows),
               thinking_tokens_by_cond={k: dist(r["thinking_tokens"] for r in call_rows if r["cond"] == k)
                                        for k in CONDS},
               output_tokens=dist(r["output_tokens"] for r in call_rows),
               input_tokens=dist(r["input_tokens"] for r in call_rows),
               latency_s_batched=dist(r["latency_s"] for r in call_rows),
               peak_vram_gb=max((r["batch_peak_vram_gb"] or 0) for r in call_rows) if call_rows else None,
               quantization=sorted({str(r["quantization"]) for r in call_rows}),
               decoding=sorted({str(r["decoding"]) for r in call_rows}))
    complete = not out["missing_calls"] and not out["duplicate_calls"]
    parse_pass = parse_ok >= PARSE_MIN
    nonfloor = any(rec[k]["value"] is not None and rec[k]["value"] >= RECALL_MIN for k in ("GEO", "REL"))
    floor = all(rec[k]["value"] is None or rec[k]["value"] < RECALL_MIN for k in CONDS)
    out["gate"] = dict(complete=complete, parseable_ge_7_of_9=parse_pass, nonfloor_GEO_or_REL_ge_0_33=nonfloor,
                       floor_all_conditions_lt_0_33=floor, qualifies=complete and parse_pass and nonfloor)
    return out


def sonnet_reference(three_room_calls):
    """the three-room pilot's claude-sonnet-5-5 rows of the same nine calls"""
    rows = [r for r in three_room_calls if r["edit"] in EDITS and r["step"] == TR.CORE]
    out = dict(calls=len(rows), parseable=sum(r["scoreable"] for r in rows),
               per_call={r["call_id"]: dict(class_flip_hits=r["class_flip_hits"], class_flips=r["class_flips"],
                                            false_pos=r["false_pos_unchanged"], exact=r["exact"],
                                            thinking_tokens=r["thinking_tokens"], output_tokens=r["output_tokens"],
                                            latency_s=r["latency_s"])
                         for r in rows})
    out["class_flip_recall"] = {k: S.prop(sum(r["class_flip_hits"] for r in rows if r["cond"] == k),
                                          sum(r["class_flips"] for r in rows if r["cond"] == k)) for k in CONDS}
    out["thinking_tokens"] = dist(r["thinking_tokens"] for r in rows)
    out["output_tokens"] = dist(r["output_tokens"] for r in rows)
    out["latency_s"] = dist(r["latency_s"] for r in rows)
    return out


def decision(by_model):
    """the written rule compared Qwen3.5-9B and 27B; only 27B was run, so the rule reports `incomplete`"""
    g9 = by_model.get("9B", {}).get("gate")
    g27 = by_model.get("27B", {}).get("gate")
    if not g9 or not g27 or not g9["complete"] or not g27["complete"]:
        return dict(branch="incomplete", text="at least one model has missing calls: no gate verdict (an "
                                              "unfinished unit is neither a success nor a negative)")
    if g9["qualifies"] and g27["qualifies"]:
        return dict(branch="both_qualify", text="run the full 9B -> 27B -> Sonnet capability gradient")
    fail9 = g9["floor_all_conditions_lt_0_33"] or not g9["parseable_ge_7_of_9"]
    if fail9 and g27["qualifies"]:
        return dict(branch="27B_only", text="run only 27B")
    return dict(branch="not_covered", text="outcome not covered by a written branch: describe, do not decide")


def run(paths=(REPLIES,)):
    bank = S.load(DATA / "three_room_truth.json")
    calls = S.load(DATA / "three_room_calls.json")["calls"]
    plan = {c["call_id"]: c for c in calls}
    call_rows, check_rows = [], []
    for p in paths:
        for line in load_jsonl(p):
            cr, kr = score_line(line, bank, plan)
            call_rows.append(cr)
            check_rows += kr
    models = sorted({r["model"] for r in call_rows}, key=lambda m: ("9B", "27B").index(m) if m in ("9B", "27B") else 9)
    by_model = {m: model_summary([r for r in call_rows if r["model"] == m], [x for x in check_rows if x["model"] == m])
                for m in models}
    tr_rows, _ = TR.collect(bank, calls)
    summ = dict(inputs=[Path(p).name for p in paths], thresholds=dict(parseable_min=PARSE_MIN, recall_min=RECALL_MIN),
                note="n = 3 damaging edits (1 class flip each) per condition: recall is k/3, descriptive only; "
                     "unparseable = 0 detections and never a substantive miss",
                models=by_model, sonnet_reference=sonnet_reference(tr_rows), decision=decision(by_model),
                per_call=[{k: r[k] for k in ("model", "call_id", "cond", "cls", "scoreable", "parse_error",
                                             "class_flip_hits", "class_flips", "false_pos_unchanged", "exact",
                                             "n_pred_changes", "think_closed", "finish", "retry_16384", "degenerate",
                                             "thinking_tokens", "output_tokens", "latency_s")} for r in call_rows])
    return call_rows, check_rows, summ


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("replies", nargs="*", help="reply JSONL files (default: data/qwen_full_state_replies.jsonl)")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    call_rows, check_rows, summ = run([Path(x) for x in a.replies] or [REPLIES])
    if a.out:
        S.write_csv(Path(a.out) / "qwen_full_state_scores.csv", call_rows)
        S.write_csv(Path(a.out) / "qwen_full_state_check_scores.csv", check_rows)
        S.dump(Path(a.out) / "qwen_full_state_summary.json", summ)
    for m, g in summ["models"].items():
        ok = [r for r in call_rows if r["model"] == m and r["scoreable"]]
        print(f"{m}: {g['parseable']['num']}/{g['parseable']['den']} parseable; "
              f"{sum(r['exact'] for r in ok)}/{len(ok)} parseable replies exact; class-flip recall "
              + ", ".join(f"{k} {v['num']}/{v['den']}" for k, v in g["class_flip_recall"].items())
              + f"; false positives {g['false_pos_on_unchanged']}")
    if a.check:
        return 1 if same_numbers.check(summ, HERE / "qwen_full_state_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
