"""Section 4.2 numbers (Probe H) from results/probe_h: miss rates by cell and condition, control false positives,
strict acquisition share of missed flips, median input tokens per episode, the REL - GEO contrasts (strict
acquisition, total and post-acquisition misses; edit-cluster bootstrap) and Cohen's kappa of the two LLM annotators.

  python paper/probe_h.py      -> paper/out/probe_h.json
"""
import os
import csv
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bimforesight import common as T  # noqa: E402
from bimforesight.scoring import score as S  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "results" / "probe_h"
OUT = Path(os.environ.get("BIMFORESIGHT_PAPER_OUT") or HERE / "out")   # make_all.py --out
CONDS = ("GEO-Query", "REL-Query")


def rows(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def truthy(v):
    return v in ("True", "true", "1")


def kappa(a, b):
    """Cohen's kappa of two label lists"""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe)


def conv(v):
    """a scores.csv value as the scorer wrote it (bool, int, float, JSON or text)"""
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    if v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def model_numbers(sc):
    dmg = [r for r in sc if r["role"] == "damaging"]
    out = dict(n_episodes=len(sc))
    cells = {}
    for kind in sorted({r["kind"] for r in dmg}):
        for cond in CONDS:
            xs = [r for r in dmg if r["kind"] == kind and r["cond"] == cond and truthy(r["scoreable"])]
            cells[f"{kind} {cond}"] = dict(misses=sum(truthy(r["genuine_miss"]) for r in xs), of=len(xs),
                                           rate=round(sum(truthy(r["genuine_miss"]) for r in xs) / len(xs), 3)
                                           if xs else None)
    out["miss_by_cell"] = cells
    ctl = [r for r in sc if r["role"] == "control"]
    out["control_fp"] = dict(n_fp=sum(r["control_clean"] == "False" for r in ctl),
                             of_scoreable=sum(truthy(r["scoreable"]) for r in ctl), of=len(ctl))
    missed = sum(int(r["misses"] or 0) for r in dmg if truthy(r["scoreable"]))
    out["missed_flips"] = missed
    out["strict_acquisition_misses"] = sum(int(r["n_strict_acq_miss"] or 0) for r in dmg if truthy(r["scoreable"]))
    out["post_acquisition_misses"] = sum(int(r["n_post_acq_miss"] or 0) for r in dmg if truthy(r["scoreable"]))
    tok = {c: [float(r["tok_new_input"] or 0) + float(r["tok_cache_read"] or 0) for r in sc
               if r["cond"] == c and r.get("tok_new_input") not in (None, "")] for c in CONDS}
    out["median_input_tokens"] = {c: (round(st.median(v)) if v else None) for c, v in tok.items()}
    typed = [{k: conv(v) for k, v in r.items()} for r in sc]
    cells = {r["edit"]: T.load(T.DATA / "mr48" / "bank" / (r["edit"] + ".json"))["cell"] for r in typed}
    bd = next(iter(S.breakdown(typed, cells, 1000).values()))     # paired REL - GEO, edit-cluster bootstrap
    out["rel_minus_geo"] = {k: bd["contrasts"][k] for k in ("acq_strict", "post_acq", "genuine_miss")}
    out["route_2hop_rel_minus_geo"] = {k: bd["route_mechanisms"]["2hop_cross"]["contrasts"][k]
                                       for k in ("acq_strict", "post_acq", "genuine_miss")}
    return out


def stop_before_door(trace_dir):
    """Sonnet REL-Query route_2hop misses whose flipped room's egress door was never fetched although its host wall's
    id had come back in a delivered get_related_elements result (the agent reached the opposite wall and stopped)"""
    from bimforesight.kernel import rules, truth
    from bimforesight.scoring.attribution import acquisition_sets
    idx = {p.stem: p for p in Path(trace_dir).rglob("*.json") if "infra_failed" not in p.parts}
    n = k = k2 = k3 = 0
    for r in rows(R / "sonnet" / "scores.csv"):
        if r["kind"] != "route_2hop" or r["cond"] != "REL-Query" or not truthy(r["genuine_miss"]):
            continue
        rec = T.load(T.DATA / "mr48" / "bank" / (r["edit"] + ".json"))
        g2a = T.load_aliases(rec["alias_file"])
        v = rules.View(truth.open_copy(T.at(rec["baseline"])))
        fetched, observed, related, _ = acquisition_sets(T.load(idx[r["episode_id"]]))
        for room in rec["status_changes"]:
            door = rules.route_registrations(v.f)[room.split(":", 1)[1]][0]
            n += 1
            k += g2a[door] not in fetched and g2a[v.fills[door]["host"]] in related
            k2 += g2a[door] not in fetched and g2a[v.fills[door]["host"]] in (related | observed)
            k3 += g2a[door] not in fetched
    return dict(stopped_before_door=k, wall_seen_any_tool=k2, door_never_fetched=k3, of_misses=n)


def main():
    res = {m: model_numbers(rows(R / m / "scores.csv")) for m in ("sonnet", "qwen")}
    a = R / "annotations"
    k1 = {r["item"]: r["label"] for r in rows(a / "sonnet" / "annotator_1.csv")}
    k2 = {r["item"]: r["label"] for r in rows(a / "sonnet" / "annotator_2.csv")}
    items = sorted(k1)
    res["sonnet"]["annotation"] = dict(n_double_coded=len(items), kappa=round(kappa([k1[i] for i in items],
                                                                                    [k2[i] for i in items]), 2),
                                       labels=dict(Counter(r["label"] for r in rows(a / "sonnet" / "final_labels.csv"))))
    q = rows(a / "qwen" / "final_labels.csv")
    res["qwen"]["annotation"] = dict(n_double_coded=len(q), kappa=round(kappa([r["label_annotator_1"] for r in q],
                                                                             [r["label_annotator_2"] for r in q]), 2),
                                     labels=dict(Counter(r["final"] for r in q)))
    if len(sys.argv) > 2 and sys.argv[1] == "--traces":
        res["sonnet"]["route_2hop_rel_misses"] = stop_before_door(Path(sys.argv[2]) / "probe_h" / "sonnet")
    OUT.mkdir(exist_ok=True)
    (OUT / "probe_h.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
