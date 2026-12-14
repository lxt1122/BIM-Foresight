"""never by the builder), for I2 (the Qwen TWP compiles), N (the full universe) and, as a reference, the hand-made
the truth flips; controls: the near-miss target checks); precision = flips in the list / list size (damaging)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent              # repository root: bank paths are relative to it
from bimforesight.conditions import rule_map_twp as W  # noqa: E402

T = W.T


def main(out_path):
    bank = {p.stem: T.load(p) for p in sorted((W.TWP_DIR / "bank").glob("*.json"))}
    lists = {a: T.load(p)["items"] for a, p in (("I2", W.LIST_I2), ("N", W.LIST_N)) if p.is_file()}
    feas = C.summary("twp_i2_feasibility.json")
    oracle = None
    if feas.is_file():
        g = W.TwpGraph()
        tb = T.load(feas)["oracle_tables"]["5 steps (reaches the rooms)"]
        oracle = {ep["episode_id"]: dict(candidates=W.candidates(g, W.C.actions_from_prompt(W.prompt_text(ep)), [tb]))
                  for ep in W.plan_episodes()}
        lists["oracle (5-step, reference)"] = oracle
    by = {}
    for ep in W.plan_episodes():
        r = bank[ep["edit"]]
        cell = f"{'control ' if r['role'] == 'control' else ''}{r['cell']['family']} {r['cell']['hop_class']}"
        tg = set(r["status_changes_alias"]) if r["role"] == "damaging" else set(r["target_checks"])
        for arm, L in lists.items():
            cand = set(L[ep["episode_id"]]["candidates"])
            by.setdefault(arm, {}).setdefault(cell, []).append((len(cand), len(tg & cand), len(tg), r["role"]))
    out = {arm: {c: dict(n_records=len(v), size_mean=round(st.mean(x[0] for x in v), 1),
                         size_median=st.median(x[0] for x in v), size_min=min(x[0] for x in v),
                         size_max=max(x[0] for x in v), targets_in_list=sum(x[1] for x in v),
                         targets=sum(x[2] for x in v), recall=round(sum(x[1] for x in v) / sum(x[2] for x in v), 3),
                         **(dict(precision_pooled=round(sum(x[1] for x in v) / sum(x[0] for x in v), 4))
                            if v[0][3] == "damaging" else {}))
                 for c, v in sorted(cells.items())} for arm, cells in by.items()}
    fr = T.load(W.TABLES) if W.TABLES.is_file() else {}
    res = dict(tables_sha256=fr.get("tables_sha256"), n_valid=fr.get("n_valid"), status=fr.get("status"), lists=out)
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
