"""I1 / I2 candidate lists of the 64-item intervention subset (data/candidate_lists/).

  python scripts/build_benchmark.py lists --out OUT      # rebuild every list into OUT and compare with the shipped ones

I1: every check instance whose subject is within 2 native hops of an edited element. I2: the model's fixed rule map
(data/rule_maps/<model>.json, status ok) matched on the pre-edit model. Each item's entry is built from its plan
episode only (pre-edit IFC, alias map, the prompt's EDIT line; sha256 checked) and rendered with the shared template
prompts/I_candidates.txt. Each shipped list also holds one entry for the development edit on which the rule maps were
checked before the runs (status ok needs a non-empty list there); its building is not shipped, so that entry is carried
over from the shipped list unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bimforesight.agent import qwen_runs as CR
from bimforesight.conditions import relation_list as IC

T = CR.T
TEMPLATE = T.PROMPTS_DIR / "I_candidates.txt"
LISTS = T.DATA / "candidate_lists"
RULE_MAPS = T.DATA / "rule_maps"
P12_ITEMS = T.DATA / "items" / "mr48_subset64.json"
MADE_BY = "bimforesight.conditions.list_arms"


def tables_path(model):
    return RULE_MAPS / f"{model}.json"


def list_name(arm, model=None):
    return "candidates_I1.json" if arm == "I1" else f"candidates_I2_{model}.json"


def list_items():
    return json.loads(P12_ITEMS.read_text(encoding="utf-8"))


def entry(ep, template, tables=None):
    """one item's list from its plan episode only (pre-edit IFC, alias map, the prompt's EDIT line)"""
    if T.sha_file(T.at(ep["baseline"])) != ep["baseline_sha256"]:
        raise SystemExit(f"{ep['episode_id']}: baseline sha256 mismatch")
    prompt = T.at(ep["prompt"]).read_text(encoding="utf-8")
    if T.sha(prompt) != ep["prompt_sha256"]:
        raise SystemExit(f"{ep['episode_id']}: prompt sha256 mismatch")
    acts = IC.actions_from_prompt(prompt)
    cands = IC.build_candidates(ep["baseline"], ep["alias_file"], acts, tables)
    suffix = IC.render_suffix(template, cands)
    return dict(baseline=ep["baseline"], baseline_sha256=ep["baseline_sha256"], alias_file=ep["alias_file"],
                alias_sha256=T.sha_file(T.at(ep["alias_file"])), prompt=ep["prompt"], prompt_sha256=ep["prompt_sha256"],
                actions=acts, n_candidates=len(cands), candidates=cands, suffix=suffix, suffix_sha256=T.sha(suffix))


def development_entries(shipped, items, template):
    """the shipped entries that are not run items (the development edit), checked for internal consistency: the
    suffix is the candidate list rendered with the template and hashes to suffix_sha256"""
    run = {it["episode_id"] for it in items}
    out = {k: v for k, v in shipped["items"].items() if k not in run}
    for k, v in out.items():
        if v["suffix"] != IC.render_suffix(template, v["candidates"]) or T.sha(v["suffix"]) != v["suffix_sha256"] \
                or v["n_candidates"] != len(v["candidates"]):
            raise SystemExit(f"{k}: the shipped development entry is not its candidate list in the template")
    return out


def build_list(arm, model=None, items=None):
    """-> the candidate file content for I1, or for I2 from the model's rule map (status ok required)"""
    template = TEMPLATE.read_text(encoding="utf-8")
    items = items or list_items()
    tables, bind = None, None
    if arm == "I2":
        fr_path = tables_path(model)
        if not fr_path.is_file():
            raise SystemExit(f"no rule map for {model}: {T.rel(fr_path)}")
        fr = T.load(fr_path)
        if fr.get("model") != model:                        # each model's list from its own compile only
            raise SystemExit(f"{T.rel(fr_path)} was compiled for {fr.get('model')!r}, not {model!r}")
        if fr.get("status") != "ok":
            raise SystemExit(f"{T.rel(fr_path)}: status {fr.get('status')}: no I2 list")
        tables = fr["tables"]
        bind = dict(file=T.rel(fr_path), sha256=T.sha_file(fr_path), tables_sha256=fr["tables_sha256"], model=model)
    out = dict(arm=arm, made_by=MADE_BY,
               method="I1: subject within 2 native hops of an edited element" if arm == "I1" else
               "I2: compiled tables, relation-path matcher on the pre-edit model",
               radius=IC.RADIUS if arm == "I1" else None, tables=bind, template_file=T.rel(TEMPLATE),
               template=template, template_sha256=T.sha(template), items={})
    for it in items:
        ep = CR.item_episode(it)
        out["items"][ep["episode_id"]] = entry(ep, template, tables)
    shipped = LISTS / list_name(arm, model)
    if shipped.is_file():
        out["items"].update(development_entries(T.load(shipped), items, template))
    return out


def write_lists(out_dir, compare=True):
    """I1, I2 Qwen and I2 Sonnet (and N for TWP when the prepared TU Wien IFC is present) into out_dir; with compare,
    every rebuilt file is compared byte for byte with data/candidate_lists/ -> (rc, report)"""
    out_dir = Path(out_dir)
    built = []
    for arm, model in (("I1", None), ("I2", "qwen"), ("I2", "sonnet")):
        p = out_dir / list_name(arm, model)
        T.dump(p, build_list(arm, model), compact=True)
        built.append(p)
    from bimforesight.benchmark.twp import tuwien_engine as TE
    skipped = []
    try:
        TE.prepared_path()
    except (FileNotFoundError, RuntimeError) as ex:
        skipped.append(f"candidates_N_twp.json: {ex} (python scripts/download_models.py tuwien-prepared)")
    else:
        from bimforesight.conditions import rule_map_twp as W
        p = out_dir / W.LIST_N.name
        T.dump(p, W.build_list("N"), compact=True)
        built.append(p)
    rep = dict(built=[p.name for p in built], skipped=skipped)
    if not compare:
        return 0, rep
    rep["differ"] = [p.name for p in built if p.read_bytes() != (LISTS / p.name).read_bytes()]
    return (1 if rep["differ"] else 0), rep


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rc, rep = write_lists(a.out)
    print(json.dumps(rep, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
