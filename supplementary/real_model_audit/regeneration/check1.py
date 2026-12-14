"""Correctness check 1 (no edit): re-derive every IfcSpace from the delivered model and compare with the model's own
footprint and area Qto.

  python supplementary/real_model_audit/regeneration/check1.py [rwth dcr tuwien schep]  # -> AUDIT_OUT/check1_<key>_<variant>.{csv,json}
"""
from __future__ import annotations

import collections
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import rooms as R  # noqa: E402


def classify(r, ar, af, d, iou_off, merged):
    if r is None:
        return "no closed face around the seed (room open to the exterior / missing boundary)"
    x = ar / af
    if abs(x - 1) <= 0.01:
        return "match <=1%"
    if abs(x - 1) <= 0.05:
        return "match <=5%"
    if iou_off is not None and iou_off >= 0.97 and abs(d) <= 0.15:
        return f"constant boundary offset d={d:+.3f} m (convention)"
    if x > 1.05:
        return f"larger: merged with {merged} other space seed(s) (open plan / virtual boundary)" if merged else \
            "larger: leak through a gap or missing bounding element"
    return "smaller: an extra element cuts the space or the space footprint overlaps walls"


VARIANTS = ("A_bonsai", "B_gap_closure", "C_gap_closure+doors_windows", "D_C+proxies+closing0.55")


def deriver(f, meshes, variant):
    """A: Bonsai bounding classes (+ wall parts); B: + host-clipped openings; C: B + door/window bodies;
    D: C + IfcBuildingElementProxy bodies + morphological closing r = 0.55 m (bridges gaps < 1.1 m)"""
    bounding, parent = C.bounding_elements(f)
    ids = [e.id() for e in bounding]
    openings = []
    if variant != "A_bonsai":
        kids = {}
        for p, a in parent.items():
            kids.setdefault(a, []).append(p)
        for o in f.by_type("IfcOpeningElement"):
            for v in o.VoidsElements:
                h = v.RelatingBuildingElement
                if h.is_a("IfcWall"):
                    openings.append((o.id(), [h.id()] + kids.get(h.id(), [])))
    if variant[0] in "CD":
        ids += [e.id() for e in f.by_type("IfcDoor") + f.by_type("IfcWindow")]
    if variant[0] == "D":
        ids += [e.id() for e in f.by_type("IfcBuildingElementProxy")]
    return R.Deriver(meshes, ids, openings, close_r=0.55 if variant[0] == "D" else 0.0)


def opening_meshes(key, f):
    m = C.load(f"mesh_open_{key}.pkl")
    if m is None:
        t0 = time.time()
        m = C.tessellate(f, f.by_type("IfcOpeningElement") + f.by_type("IfcDoor") + f.by_type("IfcWindow")
                        + f.by_type("IfcBuildingElementProxy"))
        C.dump(m, f"mesh_open_{key}.pkl")
        print(f"{key}: tessellated {len(m)} openings/doors/windows/proxies in {time.time() - t0:.1f} s", flush=True)
    return m


def run(key, variant="B_gap_closure", f=None):
    t0 = time.time()
    t_open = 0.0
    if f is None:
        f, t_open = C.open_model(key)
    sc = C.scale(f)
    meshes = dict(C.load(f"mesh_{key}.pkl"))
    if variant != "A_bonsai":
        meshes.update(opening_meshes(key, f))
    D = deriver(f, meshes, variant)
    spaces = f.by_type("IfcSpace")
    rows, feet = [], {}
    for sp in spaces:
        fp, z0, src = C.space_footprint(sp, sc, meshes.get(sp.id()))
        feet[sp.id()] = (fp, z0, src)
    # which face each space's seed falls in (to detect several spaces merged into one face)
    found = {}
    for sp in spaces:
        fp, z0, _ = feet[sp.id()]
        if fp is None:
            continue
        found[sp.id()] = D.room(fp, z0)
    face_of = collections.Counter(id(r) for r, _ in found.values() if r is not None)
    for sp in spaces:
        fp, z0, src = feet[sp.id()]
        aq, qsrc = C.qto_area(sp)
        r, seed = found.get(sp.id(), (None, None))
        ar = r.area if r is not None else None
        af = fp.area if fp is not None else None
        d, iou_off = R.boundary_offset(r, fp)
        merged = face_of[id(r)] - 1 if r is not None else 0
        cls = classify(r, ar, af, d, iou_off, merged) if af else "no footprint"
        st = C.storey_of(sp)
        rows.append(dict(
            guid=sp.GlobalId, name=f"{sp.Name or ''} {sp.LongName or ''}".strip(), storey=st.Name if st else None,
            z0=round(z0, 3) if z0 is not None else None, footprint_src=src, area_footprint=af and round(af, 4),
            area_qto=aq, area_rederived=ar and round(ar, 4),
            err_vs_footprint=(ar / af - 1) if ar and af else None, err_vs_qto=(ar / aq - 1) if ar and aq else None,
            footprint_vs_qto=(af / aq - 1) if af and aq else None, iou=R.iou(r, fp),
            offset_d=d, iou_after_offset=iou_off, merged_with=merged, rect=C.rect_share(fp),
            vertices=C.n_vertices(fp), cls=cls))
    elapsed = time.time() - t0

    def share(key_, lim):
        v = [x[key_] for x in rows if x[key_] is not None]
        return f"{sum(abs(e) <= lim for e in v)}/{len(rows)}"

    S = dict(model=C.LABEL[key], variant=variant, spaces=len(rows), open_s=round(t_open, 1), check1_s=round(elapsed, 1),
             vs_footprint_1pct=share("err_vs_footprint", 0.01), vs_footprint_5pct=share("err_vs_footprint", 0.05),
             vs_qto_1pct=share("err_vs_qto", 0.01), vs_qto_5pct=share("err_vs_qto", 0.05),
             footprint_vs_qto_1pct=share("footprint_vs_qto", 0.01),
             classes=dict(collections.Counter(x["cls"].split(" d=")[0].split(":")[0] for x in rows).most_common()),
             offsets_convention=sorted(round(x["offset_d"], 3) for x in rows if x["cls"].startswith("constant")),
             rect_split={k: share_by(rows, k) for k in ("rect", "nonrect")})
    worst = sorted([x for x in rows if x["err_vs_footprint"] is not None],
                   key=lambda x: -abs(x["err_vs_footprint"]))[:10]
    worst += [x for x in rows if x["area_rederived"] is None][:10]
    S["worst"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()
                   if k in ("name", "storey", "area_footprint", "area_qto", "area_rederived", "err_vs_footprint",
                            "offset_d", "iou_after_offset", "cls")} for x in worst]
    C.OUT.mkdir(parents=True, exist_ok=True)
    with open(C.OUT / f"check1_{key}_{variant[0]}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for x in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})
    (C.OUT / f"check1_{key}_{variant[0]}.json").write_text(json.dumps(S, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in S.items() if k != "worst"}, default=str), flush=True)
    return S


def share_by(rows, kind):
    sel = [x for x in rows if x["rect"] is not None and ((x["rect"] > 0.98) == (kind == "rect"))]
    ok = sum(1 for x in sel if x["err_vs_footprint"] is not None and abs(x["err_vs_footprint"]) <= 0.05)
    return f"{ok}/{len(sel)} within 5%"


if __name__ == "__main__":
    for k in sys.argv[1:] or list(C.MODELS):
        model = C.open_model(k)[0]
        for v in VARIANTS:
            run(k, v, model)
