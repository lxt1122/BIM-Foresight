"""Arm contrasts: one Holm family per model and each arm against equal-token re-running (A1).

1. Holm family: every arm vs A0 plus M2 vs P4 (Qwen 7 tests, Sonnet 6: P1 did not run on Sonnet). Test: within-item
   stratified label permutation (the episodes of both arms of an item are pooled and re-split with the same sizes,
   B = 10,000, seed 11, two-sided, p = (1 + #{|T*| >= |T|}) / (B + 1)); T = mean over items of (arm item mean -
   reference item mean). CI: item-cluster bootstrap of the per-item differences (2,000 resamples, seed 7).
   Supported: Holm p < 0.05 and the CI excludes 0.
2. Matched budget: T = the arm's mean tokens per episode, T_k = k x the A0 mean. For T_k <= T <= T_{k+1},
   a = (T - T_k) / (T_{k+1} - T_k) and, per item, A1(T) = (1 - a) x A1_k + a x A1_{k+1}: the expected miss of
   "run k repeats, then one more with probability a". T < T_1: k = 1, a = 0; T > T_5: k = 5, a = 0.
3. Descriptive, outside the Holm family: I2 vs I1.
4. spread=<ARM>:<tokens>: a one-off cost of the arm (I2's compiles) spread over its scheduled episodes.
"""
import math, random, statistics as st
from pathlib import Path

from bimforesight.stats import frontier as F

F.ITT = True
DESCRIPTIVE = [("I2", "I1")]
FAMILY = {"qwen": [(a, "A0") for a in ("P1", "P2", "P4", "M2", "I1", "I2")] + [("M2", "P4")],
          "sonnet": [(a, "A0") for a in ("P2", "P4", "M2", "I1", "I2")] + [("M2", "P4")]}




def axis_tokens(src, arm, col):
    """{(item_episode_id, arm_repeat): tokens} from the token_axes.csv beside each scores.csv (claude_sdk.stages tokens),
    joined by episode_id as paper/common.main_model_tokens does; a blank value is unknown (NaN), never 0"""
    import csv
    out = {}
    for s in src.split(","):
        with open(Path(s).with_name("token_axes.csv"), encoding="utf-8", newline="") as f:
            ax = {x["episode_id"]: float(x[col]) if x[col] not in ("", "None") else math.nan for x in csv.DictReader(f)}
        with open(s, encoding="utf-8", newline="") as f:
            for x in csv.DictReader(f):
                if x["arm"] == arm:
                    out[(x["item_episode_id"], int(x["arm_repeat"]))] = ax[x["episode_id"]]
    return out


def items_of(src, arm, banks, tokens=None):
    items = {iid: it for (_, iid), it in F.load(src, banks, arms=(arm,))[0].items()}
    if tokens:
        tok = axis_tokens(src, arm, tokens)
        for iid, it in items.items():
            for rep, v in it["reps"].items():
                v["tokens"] = tok[(iid, rep)]
    return items


def primary(items):
    return {i: it for i, it in items.items() if it["role"] == "damaging" and it["kind"] in F.BEYOND}


def episodes(items):
    return {i: [bool(it["truth"] - v["pred"]) for v in F.usable_reps(it)] for i, it in primary(items).items()}


def stat(arm_eps, ref_eps):
    return st.mean(st.mean(arm_eps[i]) - st.mean(ref_eps[i]) for i in arm_eps)


def perm_p(arm_eps, ref_eps, n=10_000, seed=11):
    rng = random.Random(seed)
    t = stat(arm_eps, ref_eps)
    pools = {i: (arm_eps[i] + ref_eps[i], len(arm_eps[i])) for i in arm_eps}
    ge = 0
    for _ in range(n):
        a, r = {}, {}
        for i, (pool, na) in pools.items():
            p = pool[:]
            rng.shuffle(p)
            a[i], r[i] = p[:na], p[na:]
        ge += abs(stat(a, r)) >= abs(t) - 1e-12
    return t, (1 + ge) / (n + 1)


def holm(ps):
    order = sorted(ps, key=ps.get)
    m, out, run = len(ps), {}, 0.0
    for j, k in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[k]))
        out[k] = run
    return out


def contrast(A, R):
    assert set(A) == set(R), (len(A), len(R))
    t, p = perm_p(A, R)
    diffs = [st.mean(A[i]) - st.mean(R[i]) for i in A]
    return dict(n_items=len(A), arm=round(st.mean(st.mean(v) for v in A.values()), 3),
                ref=round(st.mean(st.mean(v) for v in R.values()), 3), diff=round(t, 3), p=p, ci95=F.boot(diffs))


def mean_tokens(items):
    return st.mean(F.item_tokens(it) for it in items.values())


def matched_budget(arm_items, a0_items, extra=0.0):
    T, t1 = mean_tokens(arm_items) + extra, mean_tokens(a0_items)
    if math.isnan(T) or math.isnan(t1):
        return dict(note="unknown tokens: no matched-budget comparison")
    ratio = T / t1
    if ratio < 1:
        k, a, note = 1, 0.0, "T < T_1: compared with k = 1"
    elif ratio >= 5:
        k, a, note = 5, 0.0, "T > T_5: compared with k = 5"
    else:
        k = int(ratio)
        a, note = ratio - k, None
    a0p, arp = primary(a0_items), primary(arm_items)
    assert set(a0p) == set(arp)
    a1 = {i: (1 - a) * F.item_values(it, k)[0] + (a * F.item_values(it, k + 1)[0] if a else 0.0) for i, it in a0p.items()}
    arm = {i: F.item_values(it, 1)[0] for i, it in arp.items()}
    diffs = [arm[i] - a1[i] for i in a0p]
    ctrl = [it for it in a0_items.values() if it["role"] == "control"]
    fp = {kk: round(st.mean(F.item_values(it, kk)[2] for it in ctrl), 3) for kk in sorted({k, min(k + 1, 5)})}
    return dict(arm_tokens=round(T), a0_tokens=round(t1), ratio=round(ratio, 3), k=k, a=round(a, 3), note=note,
                arm_miss=round(st.mean(arm.values()), 3), a1_miss=round(st.mean(a1.values()), 3),
                diff=round(st.mean(diffs), 3), ci95=F.boot(diffs), a1_control_fp_by_k=fp)
