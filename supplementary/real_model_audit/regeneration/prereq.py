"""Do real models carry the standard-wall prerequisites regenerate_wall_representation needs? (read-only)

  python supplementary/real_model_audit/regeneration/prereq.py     # -> AUDIT_OUT/prereq.csv, AUDIT_OUT/prereq.json

Each model is opened into memory and never saved. Per model: walls (IfcWall incl. subtypes), share with an
IfcMaterialLayerSetUsage (direct or inherited from the type), with a Plan/Axis/GRAPH_VIEW representation (what the
regenerator reads) and with any representation named "Axis", with >= 1 IfcRelConnectsPathElements (and the connection
types). Then regenerate_wall_representation on 3 walls (walls with all three prerequisites first) in memory.
"""
import collections
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import ifcopenshell
import ifcopenshell.api.geometry
import ifcopenshell.util.element as uel
import ifcopenshell.util.representation as urep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.OUT
MD = C._M
MODELS = (("TU Wien escape-route test model", MD / "tuwien" / "RealWorldTestModel-EscapeRouteAnalysis-ZDB-v2.ifc"),
          ("RWTH DigitalHub (ARC, with space boundaries)", MD / "rwth" / "FM_ARC_DigitalHub_with_SB_v1.ifc"),
          ("NVW DCR LOD300 Arch", MD / "dcr" / "NVW_DCR-LOD300_Arch.ifc"))


def survey(name, path):
    t0 = time.time()
    f = ifcopenshell.open(str(path))
    walls = f.by_type("IfcWall")
    usage, axis, axis_any, conn = set(), set(), set(), set()
    types = collections.Counter()
    for w in walls:
        m = uel.get_material(w)
        if m is not None and m.is_a("IfcMaterialLayerSetUsage"):
            usage.add(w.id())
        if urep.get_representation(w, "Plan", "Axis", "GRAPH_VIEW"):
            axis.add(w.id())
        if w.Representation and any(r.RepresentationIdentifier == "Axis" for r in w.Representation.Representations):
            axis_any.add(w.id())
        rels = [r for r in list(w.ConnectedTo) + list(w.ConnectedFrom) if r.is_a("IfcRelConnectsPathElements")]
        if rels:
            conn.add(w.id())
        for r in w.ConnectedTo:
            if r.is_a("IfcRelConnectsPathElements"):
                types[(r.RelatingConnectionType, r.RelatedConnectionType)] += 1
    mats = collections.Counter((m.is_a() if (m := uel.get_material(w)) else "none") for w in walls)
    axis_ctx = collections.Counter(
        "/".join(str(getattr(r.ContextOfItems, a, None)) for a in ("ContextType", "ContextIdentifier", "TargetView"))
        for w in walls if w.Representation for r in w.Representation.Representations
        if r.RepresentationIdentifier == "Axis")
    body_ctx = urep.get_context(f, "Model", "Body", "MODEL_VIEW") is not None
    full = [w for w in walls if w.id() in usage and w.id() in axis and w.id() in conn]
    trial = (full + [w for w in walls if w not in full])[:3]
    tries = []
    for w in trial:
        try:
            rep = ifcopenshell.api.geometry.regenerate_wall_representation(f, w)
            msg = "returned None (no IfcMaterialLayerSet: nothing regenerated)" if rep is None else \
                f"ok: new body {rep.RepresentationType} with {len(rep.Items)} item(s)"
        except Exception as ex:
            msg = f"{type(ex).__name__}: {ex}".splitlines()[0][:300]
            msg += " @ " + traceback.extract_tb(ex.__traceback__)[-1].name
        tries.append(dict(wall=f"#{w.id()} {w.is_a()} {w.Name}", prerequisites=dict(
            usage=w.id() in usage, axis=w.id() in axis, path_connection=w.id() in conn), result=msg))
    n = len(walls)
    share = lambda s: f"{len(s)}/{n} ({len(s) / n:.0%})" if n else "0/0"  # noqa: E731
    return dict(model=name, file=path.name, schema=f.schema, authoring=[a.ApplicationFullName for a in
                                                                        f.by_type("IfcApplication")][:2],
                walls=n, wall_classes=dict(collections.Counter(w.is_a() for w in walls)),
                layer_set_usage=share(usage), axis_plan_graph_view=share(axis), axis_any_context=share(axis_any),
                path_connection=share(conn), all_three=share({w.id() for w in full}),
                wall_material_types=dict(mats), axis_rep_contexts=dict(axis_ctx), model_body_model_view_context=body_ctx,
                connection_types={f"{a}/{b}": v for (a, b), v in types.most_common()},
                spaces=len(f.by_type("IfcSpace")), regenerate_trials=tries, seconds=round(time.time() - t0, 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for name, path in MODELS:
        r = survey(name, path)
        print(json.dumps(r, default=str), flush=True)
        res.append(r)
    (OUT / "prereq.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    keys = ("model", "file", "schema", "walls", "layer_set_usage", "axis_plan_graph_view", "axis_any_context",
            "path_connection", "all_three", "spaces")
    with open(OUT / "prereq.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(keys) + ["regenerate_trials"])
        for r in res:
            w.writerow([r[k] for k in keys] + [" | ".join(f"{t['wall']}: {t['result']}" for t in r["regenerate_trials"])])
    return 0


if __name__ == "__main__":
    sys.exit(main())
