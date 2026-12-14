"""Build the benchmark from the fixed generator seed and compare a build with the shipped data.

  python scripts/build_benchmark.py mr48 --out OUT [--only H02]    # 12 Probe H buildings -> OUT/{scenes,aliases,bank,prompts}
  python scripts/build_benchmark.py hx --out OUT                    # 16 extension buildings (needs mr48 built in OUT/../)
  python scripts/build_benchmark.py lists --out OUT                 # I1 / I2 (and TWP N) candidate lists, compared
                                                                    # byte for byte with data/candidate_lists/
  python scripts/build_benchmark.py compare NEW REF                 # scientific comparison of two suite folders
  python scripts/build_benchmark.py replay [--suite mr48|hx]        # recompute every shipped record from its IFC

IFC headers carry a timestamp and GlobalIds are random per build, so `compare` maps every GlobalId to its element
name (W36, S47 aliases are seeded and compared too) and compares, per item: the flipped checks, the before / after
status and unrounded criteria of every check (|diff| <= 1e-9), the decisive direct / transitive inputs, the cone,
the flip and control margins, that controls flip nothing, and the rendered task prompts byte for byte.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.benchmark import bank as B  # noqa: E402

TOL = 1e-9


def guid_names(suite_root, sid):
    tab = T.load(Path(suite_root) / "aliases" / f"{sid}.json")
    return {v["guid"]: v["name"] for v in tab.values()}, {a: v["name"] for a, v in tab.items()}


def _cid(cid, g2n):
    fam, g = cid.split(":", 1)
    return f"{fam}:{g2n.get(g, g)}"


ALIAS_RE = re.compile(r"\b[WDGS]\d{2,3}\b")


def record_view(rec, suite_root):
    """a bank record with every GlobalId and every alias replaced by the element name"""
    g2n, a2n = guid_names(suite_root, rec["scene"])
    nm = lambda xs: sorted(g2n.get(g, g) for g in xs)  # noqa: E731
    an = lambda xs: sorted(a2n.get(x, x) for x in xs)  # noqa: E731
    truth = {_cid(c, g2n): t for c, t in rec["truth"].items()}
    return dict(
        flips=sorted(_cid(c, g2n) for c in rec["status_changes"]),
        flips_alias=sorted(_cid(c, a2n) for c in rec["status_changes_alias"]),
        actions=[dict(a, guid=g2n.get(a.get("guid"), a.get("guid"))) for a in rec["actions"]],
        actions_alias=[dict(a, element=a2n.get(a.get("element"), a.get("element"))) for a in rec["actions_alias"]],
        decisive={_cid(c, g2n): dict(direct=nm(d["direct_inputs"]), transitive=nm(d["transitive_inputs"]),
                                     direct_alias=an(d["direct_inputs_alias"]),
                                     transitive_alias=an(d["transitive_inputs_alias"]))
                  for c, d in rec["decisive_inputs"].items()},
        cone=nm(rec["transitive_cone"]), cone_alias=an(rec["transitive_cone_alias"]),
        margin_scope=sorted(_cid(c, g2n) for c in rec["margin_scope"]),
        flip_margins={_cid(c, a2n): v for c, v in (rec.get("flip_margins") or {}).items()},
        control_margins={_cid(c, g2n): v for c, v in (rec.get("control_margins") or {}).items()},
        target_checks=sorted(_cid(c, g2n) for c in rec.get("target_checks") or []),
        native_hops={_cid(c, a2n): sorted(v, key=str) for c, v in (rec.get("native_hops") or {}).items()},
        role=rec["role"], kind=rec["kind"], n_checks=rec["n_checks"], n_elements=rec["n_elements"], truth=truth)


def prompt_view(text, suite_root, sid):
    """a rendered prompt with every alias replaced by the element name (the template's example id is neutral)"""
    a2n = guid_names(suite_root, sid)[1]
    text = re.sub(r"element ids such as \S+ are arbitrary labels", "element ids such as <example> are arbitrary labels", text)
    return ALIAS_RE.sub(lambda m: a2n.get(m.group(0), m.group(0)), text)


def _close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= TOL
    return a == b


def compare(new_root, ref_root, ids=None):
    """-> (n items compared, [problems])"""
    new_root, ref_root = Path(new_root), Path(ref_root)
    bad, n = [], 0
    for p in sorted((ref_root / "bank").glob("*.json")):
        if ids and p.stem.split("_")[0] not in ids:
            continue
        q = new_root / "bank" / p.name
        if not q.exists():
            bad.append(f"{p.stem}: missing in the new build")
            continue
        a, b = record_view(T.load(p), ref_root), record_view(T.load(q), new_root)
        n += 1
        for k in a:
            if k == "truth":
                continue
            if not _close(a[k], b[k]):
                bad.append(f"{p.stem}: {k} differs")
        if set(a["truth"]) != set(b["truth"]):
            bad.append(f"{p.stem}: check universe differs")
        for c, t in a["truth"].items():
            u = b["truth"].get(c)
            if u is None:
                continue
            for k in ("before", "after", "changed", "category", "family", "label", "label_sub", "value_before",
                      "value_after", "threshold", "criteria_raw_before", "criteria_raw_after", "path_len"):
                if not _close(t.get(k), u.get(k)):
                    bad.append(f"{p.stem}: {c} {k} differs")
        if a["role"] == "control" and a["flips"]:
            bad.append(f"{p.stem}: control flips {a['flips']}")
        ref, new = T.load(p), T.load(q)
        for cond, meta in ref["prompts"].items():
            pa = ref_root / "prompts" / Path(meta["file"]).name
            pb = new_root / "prompts" / Path(new["prompts"][cond]["file"]).name
            if prompt_view(pa.read_text(encoding="utf-8"), ref_root, ref["scene"]) != \
                    prompt_view(pb.read_text(encoding="utf-8"), new_root, new["scene"]):
                bad.append(f"{p.stem}: prompt {cond} differs")
    return n, bad


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("mr48", "hx", "lists", "compare", "replay"))
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--only", default="")
    ap.add_argument("--suite", default="mr48")
    a = ap.parse_args(argv)
    if a.cmd == "mr48":
        from bimforesight.benchmark import mr48_items as H
        suite = B.Suite(Path(a.out).resolve())
        if a.only:
            sysmeta = B.write_system_prompt(suite)
            for sid in a.only.split(","):
                H.build_building(suite, sid, sysmeta)
        else:
            H.build(suite)
            # the episode schedule is drawn over the bank in file-name order
            T.dump(suite.root / "schedule.json", H.make_schedule(suite, B.load_bank(suite)))
        return 0
    if a.cmd == "hx":
        from bimforesight.benchmark import hx
        return hx.build(B.Suite(Path(a.out).resolve()))
    if a.cmd == "lists":
        from bimforesight.conditions import list_arms
        rc, rep = list_arms.write_lists(Path(a.out).resolve())
        print(json.dumps(rep, indent=1))
        return rc
    if a.cmd == "compare":
        n, bad = compare(a.paths[0], a.paths[1], set(a.only.split(",")) - {""})
        print(json.dumps(dict(n_items=n, n_problems=len(bad), problems=bad[:50]), indent=1))
        return 1 if bad or not n else 0
    suite = B.Suite(T.DATA / a.suite)
    recs = B.load_bank(suite)
    rep = {r["id"]: B.replay(suite, r) for r in recs}
    n_bad = sum(1 for v in rep.values() if v)
    print(json.dumps(dict(n=len(recs), n_bad=n_bad, bad={k: v for k, v in rep.items() if v}), indent=1))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
