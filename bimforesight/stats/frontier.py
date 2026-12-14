"""Equal-token re-running frontier (A1) and the per-item outcome table every analysis reads.

A1 pools k independent A0 runs (k = 1..5): an item's A1_k miss is the union-miss indicator averaged over all C(5, k)
subsets of its five A0 repeats. Primary outcome: ITT share of beyond-1-hop damaging episodes (route_2hop + route_far)
missing at least one flip; an unscoreable episode is an empty prediction (a miss on damaging items, no false positive
on controls). Intervals: 95% item-cluster bootstrap (2,000 resamples, seed 7).
"""
import csv, json, math, sys, itertools, random, statistics as st
from pathlib import Path

HOP = {"route_1hop": "1-hop", "area_1hop": "1-hop", "width_1hop": "1-hop", "opening_conn": "1-hop connected",
       "route_2hop": "2-hop across corridor", "route_far": "remote"}
BEYOND = {"route_2hop", "route_far"}
PRIMARY = "primary (beyond 1 hop: route_2hop + route_far)"
FRONTIER_ARM = "A0"
KS = range(1, 6)


def bank_path(bank_dirs, edit):
    """the one bank record of `edit` among the comma-separated bank dirs (data/mr48/bank, data/hx/bank)"""
    hits = [p for p in (Path(d) / f"{edit}.json" for d in bank_dirs.split(",")) if p.exists()]
    if len(hits) != 1:
        raise SystemExit(f"{edit}: {len(hits)} bank records in {bank_dirs}")
    return hits[0]


ITEMS = None  # optional set of item_episode_ids to keep (--items=<cluster items.json>)


def load(scores, bank_dir, arms=None):
    """-> ({(arm, item_episode_id): item with reps keyed by repeat}, {other arm: n rows ignored}).
    Rows of arms not in `arms` (default: FRONTIER_ARM) are counted and not read further."""
    arms = (FRONTIER_ARM,) if arms is None else arms
    rows = []
    for s in scores.split(","):
        with open(s, encoding="utf-8", newline="") as f:
            rows += list(csv.DictReader(f))
    items, ignored, seen = {}, {}, set()
    for r in rows:
        if ITEMS is not None and r["item_episode_id"] not in ITEMS:
            continue
        arm = r["arm"]
        if arm not in arms:
            ignored[arm] = ignored.get(arm, 0) + 1
            continue
        key = (arm, r["item_episode_id"], int(r["arm_repeat"]))
        if key in seen:
            raise SystemExit(f"duplicate episode {key}")
        seen.add(key)
        rec = json.loads(bank_path(bank_dir, r["edit"]).read_text(encoding="utf-8"))
        truth = set(rec["status_changes_alias"])
        missed = set(r["missed_ids"].split()) if r["missed_ids"] else set()
        fps = set(r["false_pos_ids"].split()) if r["false_pos_ids"] else set()
        pred = (truth - missed) | fps
        it = items.setdefault(key[:2], dict(arm=arm, edit=r["edit"], kind=r["kind"], role=r["role"],
                                            truth=truth, reps={}))
        it["reps"][key[2]] = dict(pred=pred, scoreable=r["scoreable"] == "True",
                                  invalid=int(r["n_entry_errors"] or 0),
                                  tokens=float(r["tokens_total"]) if r["tokens_total"] != "" else math.nan)  # unknown
    return items, ignored


ITT = True    # primary policy: an unscoreable episode counts as an empty prediction; False = --observed sensitivity
POLICY = {True: ("ITT", "ITT (primary): every scheduled attempt counts; an unscoreable attempt is an empty "
                        "contribution (a miss on damaging items, no FP on controls); tokens of all attempts count"),
          False: ("observed", "up to k scoreable observed draws (sensitivity only): unscoreable attempts dropped; "
                              "an item with r < k scoreable repeats uses the union of its r")}


def usable_reps(it):
    reps = [v for _, v in sorted(it["reps"].items()) if v["scoreable"] or ITT]
    if ITT:
        reps = [v if v["scoreable"] else dict(v, pred=set(), invalid=0) for v in reps]
    return reps


def item_values(it, k):
    """mean over all min(k, r)-subsets of the item's r usable repeats:
    (missed_any, missed share of the truth flips, fp_any, tokens, expected number of missed flips); None when r = 0"""
    reps = usable_reps(it)
    out = []
    for sub in itertools.combinations(reps, min(k, len(reps))):
        if not sub:
            continue
        union = set().union(*(v["pred"] for v in sub))
        missed = it["truth"] - union
        fp = (union - it["truth"]) or any(v["invalid"] for v in sub)
        out.append((bool(missed), len(missed) / len(it["truth"]) if it["truth"] else 0.0, bool(fp),
                    sum(v["tokens"] for v in sub), len(missed)))
    if not out:
        return None
    return tuple(st.mean(x[i] for x in out) for i in range(5))


def item_tokens(it):
    """the item's A0 tokens per episode: mean over all its episodes, unscoreable ones included"""
    return st.mean(v["tokens"] for v in it["reps"].values())


def rtok(x):
    """a token value for the report: rounded, or None (unknown) when a cost it needs is unknown (NaN)"""
    return None if math.isnan(x) else round(x)


def n_unknown_tokens(its):
    return sum(math.isnan(v["tokens"]) for i in its for v in i["reps"].values())


def boot(vals, n=2000, seed=7):
    rng = random.Random(seed)
    if not vals:
        return None, None
    ms = sorted(st.mean(rng.choice(vals) for _ in vals) for _ in range(n))
    return round(ms[int(0.025 * n)], 3), round(ms[int(0.975 * n) - 1], 3)


def boot_ratio(pairs, n=2000, seed=7):
    """cluster bootstrap of sum(a) / sum(b) over (a, b) item pairs: each draw resamples items, then forms the ratio"""
    rng = random.Random(seed)
    if not pairs:
        return None, None
    rs = []
    for _ in range(n):
        draw = [rng.choice(pairs) for _ in pairs]
        den = sum(b for _, b in draw)
        rs.append(sum(a for a, _ in draw) / den if den else 0.0)
    rs.sort()
    return round(rs[int(0.025 * n)], 3), round(rs[int(0.975 * n) - 1], 3)


def unanswered_share(it):
    """share of the item's scheduled attempts that were unscoreable (policy-independent)"""
    return st.mean(not v["scoreable"] for v in it["reps"].values())


def summarize(items, k):
    groups = {PRIMARY: [i for i in items.values() if i["role"] == "damaging" and i["kind"] in BEYOND]}
    for kind, label in HOP.items():
        groups.setdefault(label, []).extend(i for i in items.values() if i["role"] == "damaging" and i["kind"] == kind)
    groups["controls"] = [i for i in items.values() if i["role"] == "control"]
    res = {}
    for name, its in groups.items():
        kept = [(i, v) for i, v in ((i, item_values(i, k)) for i in its) if v]
        vals = [v for _, v in kept]
        if not vals:
            continue
        un = [unanswered_share(i) for i in its]
        extra = dict(unanswered_episode_rate=round(st.mean(un), 3), ci95_unanswered=boot(un),
                     n_items_r_lt_k=sum(1 for i in its if 0 < len(usable_reps(i)) < k),
                     x_tokens=rtok(k * st.mean(item_tokens(i) for i in its)), n_unknown_tokens=n_unknown_tokens(its))
        if name == "controls":
            fp = [v[2] for v in vals]
            res[name] = dict(n_items=len(vals), fp_episode_rate=round(st.mean(fp), 3), ci95=boot(fp),
                             **extra, tokens_mean=rtok(st.mean(v[3] for v in vals)))
        else:
            miss = [v[0] for v in vals]
            frac = [v[1] for v in vals]
            pairs = [(v[4], len(i["truth"])) for i, v in kept]
            n_flips = sum(b for _, b in pairs)
            exp_missed = sum(a for a, _ in pairs)
            res[name] = dict(n_items=len(vals), miss_episode_rate=round(st.mean(miss), 3), ci95=boot(miss),
                             item_mean_flip_miss_share=round(st.mean(frac), 3),
                             ci95_item_mean_flip_miss_share=boot(frac),
                             n_truth_flips=n_flips, expected_missed_flips=round(exp_missed, 3),
                             flip_miss_rate_pooled=round(exp_missed / n_flips, 4) if n_flips else None,
                             ci95_flip_pooled=boot_ratio(pairs),
                             tokens_mean=rtok(st.mean(v[3] for v in vals)), **extra)
    return res


def unanswered_block(items):
    """unscoreable share of the scheduled attempts of the arm / repeat set, overall, by role and by repeat"""
    eps = [(i["role"], r, v["scoreable"]) for i in items.values() for r, v in i["reps"].items()]

    def rate(sel):
        sel = list(sel)
        return dict(n_scheduled=len(sel), n_unanswered=sum(not ok for *_, ok in sel),
                    rate=round(sum(not ok for *_, ok in sel) / len(sel), 4) if sel else None)
    return dict(arm=FRONTIER_ARM, repeats=sorted({r for _, r, _ in eps}), **rate(eps),
                by_role={role: rate(e for e in eps if e[0] == role) for role in sorted({e[0] for e in eps})},
                by_repeat={r: rate(e for e in eps if e[1] == r) for r in sorted({e[1] for e in eps})})


def report_of(items, ignored):
    n_unscoreable = sum(1 for i in items.values() for v in i["reps"].values() if not v["scoreable"])
    mean_tok = st.mean(item_tokens(i) for i in items.values())
    policy, label = POLICY[ITT]
    reps_per_item = {}
    for i in items.values():
        reps_per_item[len(i["reps"])] = reps_per_item.get(len(i["reps"]), 0) + 1
    ks = KS if FRONTIER_ARM == "A0" else range(1, max(reps_per_item) + 1)
    return dict(policy=policy, primary=ITT, policy_label=label,
                arm=FRONTIER_ARM, n_items=len(items), n_episodes=sum(len(i["reps"]) for i in items.values()),
                n_items_by_n_repeats=reps_per_item, n_unscoreable=n_unscoreable, unanswered=unanswered_block(items),
                ignored_rows_by_arm=ignored, n_unknown_tokens=n_unknown_tokens(items.values()),
                a0_mean_tokens_per_item=rtok(mean_tok), A1_x_tokens_by_k={k: rtok(k * mean_tok) for k in ks},
                A1_by_k={k: summarize(items, k) for k in ks})


def main(scores, bank_dir, out):
    report = report_of(*load(scores, bank_dir))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    for k in report["A1_by_k"]:
        s = report["A1_by_k"][k]
        p = s[PRIMARY]
        c = s["controls"]
        print(f"k={k}: primary miss {p['miss_episode_rate']} {p['ci95']}  flip-miss pooled {p['flip_miss_rate_pooled']} "
              f"{p['ci95_flip_pooled']} (item mean {p['item_mean_flip_miss_share']})  "
              f"control FP {c['fp_episode_rate']} {c['ci95']}  unanswered {c['unanswered_episode_rate']}  "
              f"x tokens/item {'unknown' if p['x_tokens'] is None else p['x_tokens']} "
              f"(unknown-token episodes {p['n_unknown_tokens']})  "
              f"items r<k {p['n_items_r_lt_k']}/{c['n_items_r_lt_k']}")
    print(json.dumps(report["A1_by_k"][1], indent=1))


if __name__ == "__main__":
    ITT = "--observed" not in sys.argv[4:]
    FRONTIER_ARM = next((a.split("=", 1)[1] for a in sys.argv[4:] if a.startswith("--arm=")), FRONTIER_ARM)
    ITEMS = next(({e["episode_id"] for e in json.load(open(a.split("=", 1)[1], encoding="utf-8"))}
                  for a in sys.argv[4:] if a.startswith("--items=")), None)
    main(*sys.argv[1:4])
