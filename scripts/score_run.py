"""Score (or re-score) a run from its traces.

  python scripts/score_run.py RUN --traces DIR [--out scores.csv] [--check]

RUN is a results folder (for example results/mr48/qwen/a0). The run's final episodes are the rows of its
scores.csv; each one is scored from its trace (DIR is searched recursively for <episode_id>.json; infrastructure
archives are skipped) and its bank record. Probe H runs score the raw final text; intervention runs apply the answer
extraction rule and add the stage-2 and candidate-list columns. --out writes the re-scored rows as a CSV; --check
compares every outcome column with the shipped scores.csv (and, for Sonnet runs, token_axes.csv). The exit code is 1
when the traces folder does not exist, when a row has no trace, or (with --check) on any difference.
New runs are scored by scripts/run_agent.py qwen|sonnet score.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.scoring import score as S  # noqa: E402

META = {"cost_usd", "cost_missing", "billing", "runner", "n_infra_attempts", "excluded"}
SKIP_DIRS = {"infra_failed", "quota_held"}


def suite_of(edit):
    if edit.startswith("TWP"):
        return "twp"
    return "hx" if int(edit[1:3]) >= 17 else "mr48"


def bank_record(edit, _cache={}):
    if edit not in _cache:
        _cache[edit] = T.load(T.DATA / suite_of(edit) / "bank" / f"{edit}.json")
    return _cache[edit]


def trace_index(trace_dir):
    out = {}
    for p in Path(trace_dir).rglob("*.json"):
        if SKIP_DIRS & set(p.parts) or p.stem.count("__") < 2:
            continue
        if p.stem in out:
            raise SystemExit(f"two traces for {p.stem}: {out[p.stem]} and {p}")
        out[p.stem] = p
    return out


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def is_probe_h(run):
    return Path(run).resolve().parent.name == "probe_h"


def score_rows(run, trace_dir):
    from bimforesight.conditions import candidates_io as CI
    shipped = rows_of(Path(run) / "scores.csv")
    idx = trace_index(trace_dir)
    out, missing = [], []
    for r in shipped:
        p = idx.get(r["episode_id"])
        if p is None:
            missing.append(r["episode_id"])
            continue
        tr = T.load(p)
        rec = bank_record(r["edit"])
        prof = S.profile_of(rec)
        if is_probe_h(run):
            row = S.score_episode(rec, tr if r.get("excluded") in (None, "") else dict(tr, status="excluded"), **prof)
        else:
            row = dict(S.score_row(rec, tr, **prof), item_episode_id=r["item_episode_id"], arm=r["arm"],
                       arm_repeat=r["arm_repeat"])
            row.update(CI.candidate_columns(rec, tr, row, prof.get("families")))
        out.append(row)
    return shipped, out, missing


def norm(v):
    if v is None or v == "":
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    if isinstance(v, float):
        return repr(round(v, 9))
    s = str(v)
    try:
        f = float(s)
        if s not in ("True", "False") and "." in s:
            return repr(round(f, 9))
    except ValueError:
        pass
    if s.startswith(("{", "[")):
        try:
            return json.dumps(json.loads(s.replace("'", '"').replace("True", "true").replace("False", "false")
                                         .replace("None", "null")), sort_keys=True)
        except ValueError:
            return s
    return s


def compare(shipped, new):
    bad = []
    by = {r["episode_id"]: r for r in new}
    for r in shipped:
        n = by.get(r["episode_id"])
        if n is None:
            continue
        cols = [c for c in r if c not in META]
        for c in cols:
            if c not in n:
                if r[c] not in ("", None):
                    bad.append(f"{r['episode_id']}: column {c} not produced")
                continue
            if norm(r[c]) != norm(S.csv_value(n[c])):
                bad.append(f"{r['episode_id']}: {c} {r[c]!r} != {S.csv_value(n[c])!r}")
    return bad


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.traces).is_dir():
        print(f"no traces folder at {a.traces}")
        return 1
    shipped, new, missing = score_rows(a.run, a.traces)
    if a.out:
        S.write_csv(Path(a.out), new)
    rep = dict(run=a.run, n_shipped=len(shipped), n_scored=len(new), n_missing_traces=len(missing),
               missing=missing[:10])
    if a.check:
        bad = compare(shipped, new)
        tok = Path(a.run) / "token_axes.csv"
        if tok.exists():
            from bimforesight.agent.claude_sdk import stages as SS
            idx = trace_index(a.traces)
            want = rows_of(tok)
            got = {x["episode_id"]: x for x in SS.token_axes_rows([T.load(idx[w["episode_id"]]) for w in want
                                                                    if w["episode_id"] in idx])}
            for w in want:
                g = got.get(w["episode_id"], {})
                for c in w:
                    if c != "attempt_id" and norm(w[c]) != norm(S.csv_value(g.get(c))):
                        bad.append(f"token_axes {w['episode_id']}: {c} {w[c]!r} != {g.get(c)!r}")
        rep.update(n_problems=len(bad), problems=bad[:20])
        print(json.dumps(rep, indent=1))
        return 1 if bad or missing else 0
    print(json.dumps(rep, indent=1))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
