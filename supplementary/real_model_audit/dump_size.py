"""Size of a full model dump through the query tools; no model call, no network.

  python supplementary/real_model_audit/dump_size.py --models DIR [--only NAME ...] [--mr96 IFC ALIASES]
         [--out FILE] [--check]

"Full dump" = what an agent needs to pull every queryable element's full record through the GEO-Query tools
(bimforesight.agent.tools.QueryEngine): get_building_summary (1 call) + list_elements pages until hasMore = false +
get_elements in batches of 50 (re-requesting the ids reported in not_returned when the 20,000-character cap truncates
a response). REL extra = get_related_elements for every element (paged). Per building: calls, JSON characters,
estimated tokens (characters / 4) and the share of the context windows (claude-sonnet-5-5: 1M input tokens;
Qwen3.5-27B: max_position_embeddings 262,144 in its config.json at revision 81a287ca).
Buildings: MR18 and MR48 (supplementary/probe_t/data), MR96 when --mr96 is given (supplementary/probe_t/build.py
--with-mr96), RWTH DigitalHub v2 (ARC + HZG + LFT + SAN, IFC4) and DURAARK DCR LOD200 (Arch + Eng-CON-1 + Eng-HVAC,
IFC2X3; Eng-CON-2 is misaligned and skipped); DIR holds the models as listed in models.json. Also: native IFC2X3 /
IFC4 read counts of ports and space boundaries. --check compares every number except load times with the shipped
dump_size.json, building by building. Paper number: RWTH DigitalHub, 4,892 elements, 11,540,018 characters (about
2.9 M tokens).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import tools as P  # noqa: E402
import same_numbers  # noqa: E402

import ifcopenshell  # noqa: E402
import ifcopenshell.util.system as usys  # noqa: E402

SONNET_CONTEXT, SONNET_MAX_OUT = 1_000_000, 128_000
QWEN_CONTEXT = 262_144
PT = HERE.parent / "probe_t" / "data"
PROCEDURAL = {"MR18": (PT / "scenes" / "MR18.ifc", PT / "aliases" / "MR18.json"),
              "MR48": (PT / "scenes" / "MR48.ifc", PT / "aliases" / "MR48.json")}
REAL = {"RWTH DigitalHub v2": ["rwth/DigitalHub_FM-ARC_v2.ifc", "rwth/DigitalHub_FM-HZG_v2.ifc",
                               "rwth/DigitalHub_FM-LFT_v2.ifc", "rwth/DigitalHub_FM-SAN_v2.ifc"],
        "DURAARK DCR LOD200": ["dcr/NVW_DCR-LOD200_Arch.ifc", "dcr/NVW_DCR-LOD200_Eng-CON-1.ifc",
                               "dcr/NVW_DCR-LOD200_Eng-HVAC.ifc"]}
REL_COUNT = ["IfcDistributionPort", "IfcRelConnectsPorts", "IfcRelConnectsPortToElement", "IfcRelNests",
             "IfcRelSpaceBoundary", "IfcSpace", "IfcRelVoidsElement", "IfcRelFillsElement",
             "IfcRelConnectsPathElements", "IfcRelContainedInSpatialStructure", "IfcRelAggregates"]
TIMES = ("load_s", "geometry_s")


def model_path(models, rel):
    """a model file of models.json under DIR, sha256-checked (members of a zip are checked through the zip)"""
    p = Path(models) / rel
    man = T.load(HERE / "models.json")["files"]
    if not p.exists():
        raise SystemExit(f"missing model {p} (see models.json)")
    if rel in man and hashlib.sha256(p.read_bytes()).hexdigest() != man[rel]["sha256"]:
        raise SystemExit(f"{p}: sha256 differs from models.json")
    return p


def tok(chars):
    return math.ceil(chars / 4)


def full_dump(eng):
    calls, chars, n_trunc = 0, 0, 0
    s = eng.call("get_building_summary")
    calls, chars = calls + 1, chars + len(s)
    off = 0
    while off is not None:
        s = eng.call("list_elements", {"offset": off})
        o = json.loads(s)
        calls, chars, n_trunc = calls + 1, chars + len(s), n_trunc + bool(o["truncated"])
        off = o["nextOffset"]
    ids = sorted(eng.elements)
    k, pending, got = 0, [], 0
    while k < len(ids) or pending:
        batch = pending[:P.GET_MAX] if pending else ids[k:k + P.GET_MAX]
        if pending:
            pending = pending[P.GET_MAX:]
        else:
            k += P.GET_MAX
        s = eng.call("get_elements", {"element_ids": batch})
        o = json.loads(s)
        calls, chars = calls + 1, chars + len(s)
        got += o["returned"]
        if o["truncated"]:
            n_trunc += 1
            pending = o["not_returned"] + pending
    return dict(calls=calls, chars=chars, est_tokens=tok(chars), truncated_responses=n_trunc, elements_returned=got)


def rel_dump(eng):
    calls, chars, n_items = 0, 0, 0
    for i in sorted(eng.elements):
        off = 0
        while off is not None:
            s = eng.call("get_related_elements", {"element_id": i, "offset": off})
            o = json.loads(s)
            calls, chars, n_items = calls + 1, chars + len(s), n_items + o["returned"]
            off = o["nextOffset"]
    return dict(calls=calls, chars=chars, est_tokens=tok(chars), relation_items=n_items)


def compat(paths):
    out = {}
    for p in paths:
        f = ifcopenshell.open(str(p))
        c = {cls: len(f.by_type(cls)) for cls in REL_COUNT}
        c["IfcRelSpaceBoundary_with_element"] = sum(1 for r in f.by_type("IfcRelSpaceBoundary")
                                                    if r.RelatedBuildingElement is not None)
        c["IfcRelNests_with_ports"] = sum(1 for r in f.by_type("IfcRelNests")
                                          if any(o.is_a("IfcDistributionPort") for o in r.RelatedObjects))
        ports = f.by_type("IfcDistributionPort")
        els = [e for e in f.by_type("IfcElement") if not e.is_a("IfcFeatureElement")]
        c["elements_with_ports_util_system"] = sum(1 for e in els if usys.get_ports(e))
        c["ports_with_owner_element"] = sum(1 for pt in ports if usys.get_port_element(pt) is not None)
        c["ports_connected"] = sum(1 for pt in ports if usys.get_connected_port(pt) is not None)
        out[Path(p).name] = dict(schema=f.schema, counts=c)
    return out


def shares(row):
    t = row["dump"]["est_tokens"]
    t2 = t + row["rel_dump"]["est_tokens"]
    row.update(dump_share_sonnet_context=round(t / SONNET_CONTEXT, 4), dump_share_qwen_context=round(t / QWEN_CONTEXT, 4),
               dump_plus_rel_share_sonnet_context=round(t2 / SONNET_CONTEXT, 4),
               dump_plus_rel_share_qwen_context=round(t2 / QWEN_CONTEXT, 4))
    return row


def procedural(sid, path, alias_file):
    t0 = time.time()
    aliases = {v["guid"]: a for a, v in T.load(alias_file).items()}
    geo = P.QueryEngine(path, "GEO-Query", aliases=aliases)
    relq = P.QueryEngine(path, "REL-Query", aliases=aliases)
    d, r = full_dump(geo), rel_dump(relq)
    return shares(dict(building=sid, kind="procedural IFC4 (alias overlay)", files=1, n_elements=len(geo.elements),
                       n_storeys=len(geo.storeys), dump=d, rel_dump=r, load_s=round(time.time() - t0, 1)))


def real(name, paths):
    t0 = time.time()
    geo = P.QueryEngine(paths, "GEO-Query", kind="real", geometry=True)
    t_load = time.time() - t0
    relq = P.QueryEngine(paths, "REL-Query", kind="real", geometry=False)
    d, r = full_dump(geo), rel_dump(relq)
    return shares(dict(building=name, kind=f"real federated ({', '.join(sorted({m['schema'] for m in geo.models}))})",
                       files=len(paths), models=geo.models, n_elements=len(geo.elements), n_storeys=len(geo.storeys),
                       elements_without_bbox=sum(1 for e in geo.elements.values() if e["bbox"] is None),
                       ports_in_get_elements=sum(len(geo.record(i).get("ports", [])) for i in geo.elements),
                       duplicate_guids=geo.dup_guids, dump=d, rel_dump=r, load_s=round(t_load, 1),
                       geometry_s=round(geo.geometry_seconds, 1)))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", help="folder with the third-party models (models.json layout)")
    ap.add_argument("--only", nargs="*", help="building names to measure (default: all)")
    ap.add_argument("--mr96", nargs=2, metavar=("IFC", "ALIASES"))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    want = lambda name: not a.only or any(x.lower() in name.lower() for x in a.only)  # noqa: E731
    out = dict(context_windows=dict(
        sonnet_5_5=dict(model="claude-sonnet-5-5", context_tokens=SONNET_CONTEXT, max_output_tokens=SONNET_MAX_OUT),
        qwen3_5_27b=dict(model="Qwen/Qwen3.5-27B @ 81a287ca", max_position_embeddings=QWEN_CONTEXT,
                         source="config.json at the pinned revision")), buildings=[])
    procs = dict(PROCEDURAL, **({"MR96": tuple(Path(x) for x in a.mr96)} if a.mr96 else {}))
    for sid, (path, af) in procs.items():
        if want(sid):
            out["buildings"].append(procedural(sid, path, af))
    for name, files in REAL.items():
        if want(name):
            if not a.models:
                raise SystemExit(f"{name} needs --models")
            out["buildings"].append(real(name, [model_path(a.models, x) for x in files]))
    if a.models and (not a.only or want("compat")):
        out["compat"] = dict(dcr_lod200=compat([model_path(a.models, x) for x in REAL["DURAARK DCR LOD200"]]),
                             rwth_v2=compat([model_path(a.models, x) for x in REAL["RWTH DigitalHub v2"]]),
                             dcr_con2="NVW_DCR-LOD200_Eng-CON-2.ifc skipped (misaligned)")
    out["tokenizer"] = "estimate only: characters / 4"
    out["model_calls"] = 0
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for r in out["buildings"]:
        print(f"{r['building']}: {r['n_elements']:,} elements, full dump {r['dump']['calls']} calls, "
              f"{r['dump']['chars']:,} characters (~{r['dump']['est_tokens']:,} tokens); REL extra "
              f"{r['rel_dump']['chars']:,} characters", flush=True)
    if a.check:
        ref = T.load(HERE / "dump_size.json")
        rows = {r["building"]: r for r in ref["buildings"]}
        n_bad = sum(same_numbers.check(r, None, label=r["building"], ignore=TIMES, ref=rows[r["building"]])
                    for r in out["buildings"])
        if "compat" in out:
            n_bad += same_numbers.check(out["compat"], None, label="compat", ref=ref["compat"])
        n_bad += same_numbers.check(out["context_windows"], None, label="context windows", ref=ref["context_windows"])
        return 1 if n_bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
