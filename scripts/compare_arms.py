"""Arm contrasts for one model -> JSON on stdout (bimforesight.stats.tests).

  python scripts/compare_arms.py <qwen|sonnet> <items.json> <bank dir[,bank dir]> A0=<scores.csv[,...]>
         <ARM>=<scores.csv[,...]> ... [--tokens=token_axes:<column>] [--spread=<ARM>:<tokens>] [--out=FILE]

paper/make_all.py calls it on the shipped results (Qwen: --spread=I2:167161; Sonnet: --tokens=token_axes:main_loop_total
--spread=I2:95252: the retained prompt + completion tokens of each model's I2 compiles).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bimforesight.stats import frontier as F  # noqa: E402
from bimforesight.stats.tests import (DESCRIPTIVE, FAMILY, contrast, episodes, holm, items_of,  # noqa: E402
                                      matched_budget)


def compare(model, items_json, banks, src, tokens=None, spread=None):
    F.ITEMS = {e["episode_id"] for e in json.load(open(items_json, encoding="utf-8"))}
    items = {arm: items_of(s, arm, banks, tokens) for arm, s in src.items()}
    F.ITEMS = None
    fam = FAMILY[model]
    have = [(a, r) for a, r in fam if a in items and r in items]
    res = {f"{a} vs {r}": contrast(episodes(items[a]), episodes(items[r])) for a, r in have}
    hp = holm({k: v["p"] for k, v in res.items()})
    interim = len(have) < len(fam)
    for k, v in res.items():
        v["p_holm"] = hp[k]
        v["supported"] = hp[k] < 0.05 and (v["ci95"][1] < 0 or v["ci95"][0] > 0)
    out = dict(model=model, family=[f"{a} vs {r}" for a, r in fam], missing=[f"{a} vs {r}" for a, r in fam
               if (a, r) not in have], holm_interim=interim, holm_over=len(have), contrasts=res,
               matched_budget={arm: matched_budget(items[arm], items["A0"]) for arm in items if arm != "A0"},
               descriptive={f"{a} vs {r}": contrast(episodes(items[a]), episodes(items[r])) for a, r in DESCRIPTIVE
                            if a in items and r in items})
    for arm, tok in (spread or {}).items():
        n_eps = sum(len(it["reps"]) for it in items[arm].values())
        out.setdefault("matched_budget_spread", {})[arm] = dict(
            spread_tokens=round(tok), n_episodes=n_eps, per_episode=round(tok / n_eps),
            **matched_budget(items[arm], items["A0"], tok / n_eps))
    return out


def main(argv):
    model, items_json, banks = argv[:3]
    spread = {a.split("=", 1)[1].split(":")[0]: float(a.split(":")[1]) for a in argv[3:] if a.startswith("--spread=")}
    src = dict(a.split("=", 1) for a in argv[3:] if not a.startswith("--"))
    tokens = next((a.split("=", 1)[1].split(":", 1)[1] for a in argv[3:] if a.startswith("--tokens=")), None)
    out = next((a.split("=", 1)[1] for a in argv[3:] if a.startswith("--out=")), None)
    text = json.dumps(compare(model, items_json, banks, src, tokens, spread), indent=1)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
