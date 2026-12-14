"""Per-check scoring of one full-state reply, and the descriptive intervals of the pilot summaries.

Scoring universe per edit = union of pre- and post-edit check ids; a check the reply does not list is predicted
UNCHANGED; '-> absent' is a disappearance, never a fix. Per check: hit | miss | wrong_status | false_pos |
correct_unchanged, or `unparseable` for every check of a call whose reply is missing or unparseable (an interface
failure: zero detections in every end-to-end denominator, never a substantive error). `exact` = every check correct;
`strict_exact` = exact, no malformed entry and no wrong `before` field. Error tag of a real prediction error:
near_threshold if a deciding criterion is within the family's tolerance of its threshold, else substantive.

Intervals (descriptive only): Wilson 95% per proportion; derived intervals use the unrounded Wilson limits, clipped
to [-1, 1]; independent samples = Newcombe (1998a) method 10, paired indicators = Newcombe (1998b) method 10 with the
continuity-corrected phi.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotkit import parse as pr  # noqa: E402
from bimforesight.kernel.rules import NEAR, NEAR_CRITERION  # noqa: E402

ERR = ("miss", "wrong_status", "false_pos")
Z = 1.959963984540054


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- per call
def scoring_key(cid, edit):
    """real check id -> the id the model must use (family:NEW_i for checks of created openings)"""
    inv = {g: a for a, g in (edit.get("new_alias") or {}).items()}
    fam, g = cid.split(":", 1)
    return f"{fam}:{inv[g]}" if g in inv else cid


def near_threshold(t):
    if t["family"] == "egress":
        return False
    crit = t.get("criteria_raw_after") or t.get("criteria_raw_before") or {}
    for name, x in crit.items():
        if not x.get("deciding", True):
            continue
        tol = NEAR_CRITERION.get(name, NEAR.get(t["family"], 0))
        if abs(float(x["value"]) - float(x["threshold"])) <= tol:
            return True
    return False


def score_call(edit, response):
    """-> (parsed, rows); one row per truth check always (unparseable replies -> outcome 'unparseable')."""
    before_ids = {cid for cid, t in edit["truth"].items() if t["before"] != "absent"}
    parsed = pr.parse(response or "", before_ids, edit["actions"])
    if response is None:
        parsed = dict(parsed, ok=False, error="no_response")
    deg = sum((edit.get("edited_ifc_degree") or {}).values())
    rows = []
    for cid, t in sorted(edit["truth"].items()):
        key = scoring_key(cid, edit)
        t_changed = t["before"] != t["after"]
        base = dict(check_id=cid, key=key, category=t["category"], family=t["family"], label=t["label"],
                    label_sub=t["label_sub"], class_flip=cid in edit.get("class_flips", []),
                    primary_flip=cid == edit.get("primary_flip"), truth_before=t["before"], truth_after=t["after"],
                    truth_changed=t_changed, path_len=t.get("path_len"), path_regen_edges=t.get("path_regen_edges"),
                    edited_ifc_degree=deg)
        if not parsed["ok"]:
            rows.append(dict(base, pred_after="", pred_before_field="", before_field_mismatch=False,
                             outcome="unparseable", correct=False, error_tag="interface_failure"))
            continue
        pb_pa = parsed["changes"].get(key)
        pred_after = pb_pa[1] if pb_pa else t["before"]
        p_changed = pred_after != t["before"]
        if t_changed and pred_after == t["after"]:
            outcome = "hit"
        elif t_changed and not p_changed:
            outcome = "miss"
        elif t_changed:
            outcome = "wrong_status"
        elif p_changed:
            outcome = "false_pos"
        else:
            outcome = "correct_unchanged"
        err = outcome in ERR
        rows.append(dict(base, pred_after=pred_after, pred_before_field=pb_pa[0] if pb_pa else "",
                         before_field_mismatch=bool(pb_pa and pb_pa[0] != t["before"]), outcome=outcome,
                         correct=not err,
                         error_tag=("near_threshold" if near_threshold(t) else "substantive") if err else ""))
    return parsed, rows


def call_summary(edit, parsed, rows):
    ok = parsed["ok"]
    cf = [x for x in rows if x["class_flip"]]
    nt = [x for x in rows if x["category"] == "nontarget_existing"]
    r = dict(scoreable=ok, parse_error=parsed["error"], n_entry_errors=len(parsed["entry_errors"]),
             entry_errors=" | ".join(parsed["entry_errors"]), n_pred_changes=len(parsed["changes"]) if ok else 0,
             n_universe=len(edit["truth"]), notes=parsed["notes"],
             exact=ok and all(x["correct"] for x in rows),
             before_field_mismatches=sum(x["before_field_mismatch"] for x in rows),
             class_flips=len(cf), class_flip_hits=sum(x["outcome"] == "hit" for x in cf),
             class_flip_subst_miss=sum(x["error_tag"] == "substantive" for x in cf),
             primary_flip_hit=any(x["primary_flip"] and x["outcome"] == "hit" for x in rows),
             nontarget_all_correct=ok and all(x["correct"] for x in nt),
             false_pos_unchanged=sum(x["outcome"] == "false_pos" for x in rows),
             all_unchanged=ok and len(parsed["changes"]) == 0,
             all_affected=ok and len(parsed["changes"]) >= 0.8 * len(edit["truth"]))
    r["strict_exact"] = r["exact"] and r["n_entry_errors"] == 0 and r["before_field_mismatches"] == 0
    for cat in ("target", "nontarget_existing", "new", "disappeared"):
        sub = [x for x in rows if x["category"] == cat]
        for o in ("hit", "miss", "wrong_status", "false_pos", "unparseable"):
            r[f"{cat}_{o}"] = sum(x["outcome"] == o for x in sub)
    return r


def attempt_totals(rec):
    """final-attempt telemetry + sums over attempts (cost, latency)"""
    att = rec.get("attempts") or []
    last = att[-1] if att else {}
    models = sorted({m for a in att for m in (a.get("models") or "").split()})
    return dict(n_attempts=len(att), input_tokens_total=last.get("input_tokens_total"),
                output_tokens=last.get("output_tokens"), thinking_tokens=last.get("thinking_tokens"),
                latency_s=round(sum(float(a.get("latency_s") or 0) for a in att), 2),
                cost_usd=round(sum(float(a.get("cost_usd") or 0) for a in att), 6), models=" ".join(models))


# ----------------------------------------------------------------------------- intervals
def wilson_raw(k, n):
    """unrounded Wilson 95% score interval, clipped to [0, 1]; used for every derived interval"""
    if not n:
        return None
    p = k / n
    d = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, mid - h), min(1.0, mid + h)]


def wilson(k, n):
    w = wilson_raw(k, n)
    return None if w is None else [round(w[0], 4), round(w[1], 4)]


def prop(k, n):
    return dict(num=k, den=n, value=round(k / n, 4) if n else None, wilson95=wilson(k, n))


def _newcombe10(ka, na, kb, nb, rho=0.0):
    """a - b with Newcombe's method-10 hybrid score interval from the unrounded Wilson limits; rho = phi correlation
    of the paired indicators (0 for independent samples). Clipped to [-1, 1]."""
    pa, pb = ka / na, kb / nb
    (la, ua), (lb, ub) = wilson_raw(ka, na), wilson_raw(kb, nb)
    d = pa - pb

    def radius(x, y):
        return math.sqrt(max(0.0, x * x + y * y - 2 * rho * x * y))
    lo = d - radius(pa - la, ub - pb)
    hi = d + radius(ua - pa, pb - lb)
    return d, [max(-1.0, lo), min(1.0, hi)]


def diff(a, b):
    """unpaired a - b (independent samples), Newcombe (1998a) method 10, descriptive"""
    if not a["den"] or not b["den"]:
        return dict(a=a, b=b, diff=None, newcombe95=None, method="newcombe10_unpaired")
    d, ci = _newcombe10(a["num"], a["den"], b["num"], b["den"])
    return dict(a=a, b=b, diff=round(d, 4), newcombe95=[round(x, 4) for x in ci], method="newcombe10_unpaired")


def phi(e, f, g, h, cc=True):
    """correlation term of Newcombe (1998b) for the paired 2x2 table e=(1,1), f=(1,0), g=(0,1), h=(0,0).
    cc=False: plain phi; cc=True: method 10, numerator replaced by max(eh-fg-n/2, 0) when eh > fg.
    0 when any marginal is 0."""
    den = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    if den == 0:
        return 0.0
    num = e * h - f * g
    if cc and num > 0:
        num = max(num - (e + f + g + h) / 2, 0.0)
    return num / den


def paired_diff(xs, ys, uncorrected=True):
    """paired a - b on aligned 0/1 indicators, Newcombe (1998b) method 10; `rho_uncorrected` is the plain phi."""
    assert len(xs) == len(ys)
    xs, ys = [int(bool(x)) for x in xs], [int(bool(y)) for y in ys]
    n = len(xs)
    a, b = prop(sum(xs), n), prop(sum(ys), n)
    if not n:
        return dict(a=a, b=b, n_pairs=0, diff=None, rho=None, newcombe95=None, method="newcombe10_paired")
    e = sum(x and y for x, y in zip(xs, ys))
    f = sum(x and not y for x, y in zip(xs, ys))
    g = sum(y and not x for x, y in zip(xs, ys))
    h = n - e - f - g
    r = phi(e, f, g, h)
    d, ci = _newcombe10(sum(xs), n, sum(ys), n, rho=r)
    out = dict(a=a, b=b, n_pairs=n, discordant=dict(a_only=f, b_only=g), diff=round(d, 4), rho=round(r, 4))
    if uncorrected:
        out["rho_uncorrected"] = round(phi(e, f, g, h, cc=False), 4)
    out.update(newcombe95=[round(x, 4) for x in ci], method="newcombe10_paired")
    return out


def dist(vals, digits=4, with_sum=True):
    v = [float(x) for x in vals if x is not None]
    if not v:
        return dict(n=0, sum=None, mean=None, median=None) if with_sum else dict(n=0, mean=None, median=None)
    out = dict(n=len(v))
    if with_sum:
        out["sum"] = round(sum(v), digits)
    out.update(mean=round(sum(v) / len(v), digits), median=round(statistics.median(v), digits))
    return out
