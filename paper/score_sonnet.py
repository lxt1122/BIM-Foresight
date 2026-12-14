"""Per-arm rates and integrity checks of the finished Sonnet arms (MR48, the 64-item arm subset; CPU only, read only).

      paper/score_sonnet.py [ARM ...]          (default: A0 P2)
  -> paper/score_sonnet.json

Needs each arm's run scored first (claude_sdk.runs.py score, then claude_sdk.stages.py tokens: merged/scores.csv and
merged/token_axes.csv). Rates come from paper/common.load / point, the code that Table 4 and the figures use: ITT miss
on the 32 route_2hop + route_far damaging items (an unscoreable attempt is an empty prediction), control FP at k = 1,
95% item-cluster bootstrap CIs, and tokens per episode = main_loop_total from token_axes.csv (main-model tokens), never scores.csv tokens_total.

Integrity, per arm:
- every scheduled (item, repeat) is in scores.csv exactly once, with no extra rows, and the items are the Qwen arm
- the ledger has exactly one final (non-infra) row per scheduled episode; infra rows, quota-held attempts;
- statuses, terminal and stop reasons, max-turn episodes, refusals (stop_reason "refusal"), unscoreable or
  parse-error rows, empty final predictions on damaging items, answers recovered by the answer extraction rule;
- one complete token_axes row per final attempt.
A check that fails is listed under "problems"; the script exits 1 if there is any. Unscoreable and parse-error rows
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import collections
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import common as C
from bimforesight.stats import frontier as F

ARMS_DIR = C.DATA / "arms"
ARMS_FILE = {"A0": "sonnet_a0.json", "P2": "sonnet_p2.json", "P4": "sonnet_p4_m2.json", "M2": "sonnet_p4_m2.json",
             "I1": "sonnet_i1_i2.json", "I2": "sonnet_i1_i2.json"}
OUT = C.OUT / "score_sonnet.json"


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def repeats(arm):
    return next(a["repeats"] for a in json.loads((ARMS_DIR / ARMS_FILE[arm]).read_text(encoding="utf-8"))
                if a["arm"] == arm)


def integrity(arm):
    run = C.run_dir(C.MODELS["sonnet"]["a0"][0] if arm == "A0" else C.MODELS["sonnet"]["arms"][arm])
    items = [e["episode_id"] for e in json.loads(C.ITEMS_JSON.read_text(encoding="utf-8"))]
    sonnet_items = {e["episode_id"] for e in json.loads((C.DATA / "items" / "sonnet_subset64.json").read_text(encoding="utf-8"))}
    n_rep = repeats(arm)
    sched = {(i, r) for i in items for r in range(1, n_rep + 1)}
    sc = [r for r in rows(run / "scores.csv") if r["arm"] == arm]
    keys = collections.Counter((r["item_episode_id"], int(r["arm_repeat"])) for r in sc)
    led = [r for r in rows(run / "ledger.csv") if f"__{arm}__" in r["episode_id"]]
    fin = [r for r in led if r["infra"] == "False"]
    fin_eps = collections.Counter(r["episode_id"] for r in fin)
    tok = {r["episode_id"]: r for r in rows(run / "token_axes.csv") if r["arm"] == arm}
    dmg = [r for r in sc if r["role"] == "damaging"]
    out = dict(
        run=run.name, repeats=n_rep, n_scheduled=len(sched), n_scored=len(sc),
        items_match_qwen_subset=set(items) == sonnet_items,
        missing=sorted(f"{i} k{r}" for i, r in sched - set(keys)),
        extra=sorted(f"{i} k{r}" for i, r in set(keys) - sched),
        duplicated=sorted(f"{i} k{r}" for (i, r), n in keys.items() if n > 1),
        ledger_rows=len(led), final_rows=len(fin), infra_rows=len(led) - len(fin),
        episodes_with_two_final_rows=sorted(e for e, n in fin_eps.items() if n > 1),
        status=dict(collections.Counter(r["status"] for r in fin)),
        terminal_reason=dict(collections.Counter(r["terminal_reason"] for r in fin)),
        stop_reason=dict(collections.Counter(r["stop_reason"] for r in fin)),
        max_turns=sum(r["status"] == "max_turns" or r["terminal_reason"] == "max_turns" for r in fin),
        refusals=sum(r["stop_reason"] == "refusal" for r in fin),
        unscoreable=sum(r["scoreable"] != "True" for r in sc),
        parse_error=sum(bool(r["parse_error"]) for r in sc),
        empty_prediction_on_damaging=sum(r["n_pred"] in ("", "0") for r in dmg),
        entry_errors=sum(int(r["n_entry_errors"] or 0) > 0 for r in sc),
        answer_extracted_after_prose=sum(r["answer_extracted"] == "True" for r in sc),
        answer_recovered=sum(r["answer_recovered"] == "True" for r in sc),
        token_rows=len(tok), token_rows_incomplete=sum(r["main_loop_complete"] != "True" for r in tok.values()),
        tokens_missing_for_final=sorted(set(fin_eps) - set(tok)),
    )
    problems = [k for k in ("missing", "extra", "duplicated", "episodes_with_two_final_rows",
                            "tokens_missing_for_final") if out[k]]
    problems += [k for k in ("refusals", "token_rows_incomplete") if out[k]]
    if not out["items_match_qwen_subset"]:
        problems.append("items differ from the Qwen arm subset")
    if out["final_rows"] != len(sched) or out["n_scored"] != len(sched):
        problems.append(f"final {out['final_rows']} / scored {out['n_scored']} != scheduled {len(sched)}")
    out["problems"] = problems
    return out


def rate(arm):
    items = C.load("sonnet", arm)
    p = C.point(items)
    eps = [v for it in items.values() for v in it["reps"].values()]
    r = lambda x: None if isinstance(x, float) and math.isnan(x) else round(x, 3)   # noqa: E731
    return dict(itt_miss=r(p["miss"]), itt_miss_ci95=[r(x) for x in p["miss_ci"]], n_primary_items=p["n_primary"],
                control_fp=r(p["fp"]), control_fp_ci95=[r(x) for x in p["fp_ci"]], n_control_items=p["n_ctl"],
                tokens_per_episode=round(p["tokens"]), tokens_ci95=[round(x) for x in p["tok_ci"]],
                tokens_median_episode=round(st.median(v["tokens"] for v in eps)), n_episodes=p["n_eps"],
                n_unscoreable=p["n_unscoreable"], n_unscoreable_primary=p["n_unscoreable_primary"])


if __name__ == "__main__":
    arms = sys.argv[1:] or ["A0", "P2"]
    res = {a: dict(rates=rate(a), integrity=integrity(a)) for a in arms}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    sys.exit(1 if any(v["integrity"]["problems"] for v in res.values()) else 0)
