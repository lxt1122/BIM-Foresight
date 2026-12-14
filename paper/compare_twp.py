"""episode is a miss of every truth flip; an unscoreable control is no false positive.

Per arm: miss rate on the damaging records by cell (served_area d>=3, served_area d=2, route_distance d<=1,
corridor_width d<=1; episode miss = >= 1 truth flip missed); control FP (episode with >= 1 false positive or invalid
entry) for near-miss and zero-shift controls; unscoreable episodes by cause (truncated, context_exhausted, parse,
other); M2: critic_failed, and stage-1 answers changed / fixed / broken by the review; mean seconds (critical_path_s)
and tokens (tokens_total) per episode; max_tokens clamps (max_tokens_log: lowered, not sent), truncated turns
(finish_reason length) and context_exhausted episodes. M2 vs A0 on the damaging records: mean over items of the
per-item difference in miss rate, item-cluster bootstrap CI (frontier.boot) and the within-item permutation p
(compare_arms.perm_p, B = 10,000, the MR48 seeds).

Usage (repo root): python -I paper/compare_twp.py <run dir> <twp bank dir> <out.json>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import csv, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.stats import tests as CA  # noqa: E402
from bimforesight.stats import frontier as F

CELLS = ("served_area d>=3", "served_area d=2", "route_distance d<=1", "corridor_width d<=1")


def rows(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main(run_dir, bank_dir, out, trace_dir):
    run_dir, bank = Path(run_dir), {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in Path(bank_dir).glob("*.json")}
    sc = rows(run_dir / "scores.csv")
    met = {r["episode_id"]: r for r in rows(run_dir / "metrics.csv")}
    traces = C.trace_index(trace_dir)
    res, eps = {}, {}
    for arm in sorted({r["arm"] for r in sc}):
        A = [r for r in sc if r["arm"] == arm]
        out_arm = dict(n_episodes=len(A))
        dmg, dmg_unsc = {c: [] for c in CELLS}, {}
        ctl = dict(near_miss=[], zero_shift=[])
        ctl_unsc = dict(near_miss=0, zero_shift=0)
        un = {}
        clamp = dict(requests=0, lowered=0, not_sent=0)
        trunc_turns = ctx = 0
        critic_err = {}
        for r in A:
            rec = bank[r["edit"]]
            scoreable = r["scoreable"] == "True"
            if not scoreable:
                cause = {"truncated": "truncated", "context_exhausted": "context_exhausted"}.get(
                    r["status"], "parse" if r["status"] == "completed" else r["status"])
                un[cause] = un.get(cause, 0) + 1
            if rec["role"] == "damaging":
                c = f"{rec['cell']['family']} {rec['cell']['hop_class']}"
                miss = (not scoreable) or int(r["misses"] or 0) > 0
                dmg[c].append(miss)
                dmg_unsc.setdefault(c, []).append(not scoreable)
                eps.setdefault(arm, {}).setdefault(r["item_episode_id"], []).append(miss)
            else:
                kind = "zero_shift" if rec.get("zero_shift") else "near_miss"
                ctl[kind].append(scoreable and int(r["false_pos"] or 0) > 0)
                ctl_unsc[kind] += not scoreable
            tr = json.loads(traces[r["episode_id"]].read_text(encoding="utf-8"))
            for x in tr.get("max_tokens_log") or []:
                clamp["requests"] += 1
                clamp["not_sent"] += not x["sent"]
                clamp["lowered"] += bool(x["sent"] and x["max_tokens"] < x["configured"])
            trunc_turns += sum(t.get("finish_reason") == "length" for t in tr.get("turns") or [])
            ctx += "context_exhausted" in json.dumps({k: tr.get(k) for k in ("status", "stage2", "critic")})
            if (tr.get("stage2") or {}).get("status") == "critic_failed":
                e = str((tr.get("critic") or {}).get("error"))
                critic_err[e] = critic_err.get(e, 0) + 1
        out_arm["miss_by_cell"] = {c: dict(n_episodes=len(v), misses=sum(v), rate=round(sum(v) / len(v), 3) if v else None,
                                           of_which_unscoreable=sum(dmg_unsc.get(c, [])),
                                           genuine_misses=sum(v) - sum(dmg_unsc.get(c, [])))
                                   for c, v in dmg.items()}
        allv = [m for v in dmg.values() for m in v]
        out_arm["miss_damaging_all"] = dict(n_episodes=len(allv), misses=sum(allv), rate=round(sum(allv) / len(allv), 3))
        out_arm["control_fp"] = {k: dict(n_episodes=len(v), fp=sum(v), rate=round(sum(v) / len(v), 3) if v else None,
                                        unscoreable=ctl_unsc[k])
                                 for k, v in ctl.items()}
        out_arm["unscoreable"] = dict(n=sum(un.values()), by_cause=un)
        m = [met[r["episode_id"]] for r in A]
        out_arm["seconds_per_episode_mean"] = round(st.mean(float(x["critical_path_s"]) for x in m))
        out_arm["tokens_per_episode_mean"] = round(st.mean(float(r["tokens_total"]) for r in A))
        out_arm["gpu_types"] = sorted({x["gpu_type"] for x in m})
        out_arm.update(max_tokens_clamp=clamp, truncated_turns=trunc_turns, context_exhausted_episodes=ctx)
        if any(x.get("stage2_status") for x in m):
            st2 = [x.get("stage2_status") for x in m]
            out_arm["stage2_status"] = {s: st2.count(s) for s in sorted(set(st2), key=str)}
            out_arm["critic_failed"] = st2.count("critic_failed")
            out_arm["critic_failed_by_error"] = critic_err
            out_arm["review"] = dict(answer_changed=sum(r["answer_changed_by_review"] == "True" for r in A),
                                     episodes_fixed=sum(int(r["n_fixed_by_review"] or 0) > 0 for r in A),
                                     episodes_broken=sum(int(r["n_broken_by_review"] or 0) > 0 for r in A),
                                     flips_fixed=sum(int(r["n_fixed_by_review"] or 0) for r in A),
                                     flips_broken=sum(int(r["n_broken_by_review"] or 0) for r in A),
                                     fp_removed=sum(int(r["fp_removed_by_review"] or 0) for r in A),
                                     fp_added=sum(int(r["fp_added_by_review"] or 0) for r in A))
        res[arm] = out_arm
    cmp = None
    if {"A0", "M2"} <= set(eps):
        a, r = eps["M2"], eps["A0"]
        t, p = CA.perm_p(a, r)
        diffs = [st.mean(a[i]) - st.mean(r[i]) for i in a]
        cmp = dict(n_items=len(a), m2=round(st.mean(st.mean(v) for v in a.values()), 3),
                   a0=round(st.mean(st.mean(v) for v in r.values()), 3), diff=round(t, 3), ci95=F.boot(diffs), p=p,
                   note="descriptive, outside the MR48 Holm family; within-item permutation, item-cluster bootstrap")
    result = dict(run=str(run_dir.name), policy="ITT", arms=res, m2_vs_a0_damaging=cmp)
    Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
