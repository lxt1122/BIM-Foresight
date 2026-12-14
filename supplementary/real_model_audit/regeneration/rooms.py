"""Room re-derivation by polygon (minimal reimplementation of Bonsai's slice-and-polygonize; shapely + geom iterator).

For a space: z = space base + CUT; slice the bodies (openings not subtracted) of every bounding element whose
z-range covers z; extend each section polyline by 0.05 m at its ends (Bonsai); polygonize the noded union; the room
is the face containing a seed point inside the space's own footprint (seed = representative point of the footprint
shrunk by 0.2 m, so it does not sit on a boundary).
"""
from __future__ import annotations

from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

import common as C


class Deriver:
    """openings: [(opening id, [host element ids])]. Exporters that bake openings into the wall body (Archicad
    BRep / parts) leave door and window gaps at the cut height. Gap closure: the opening's section clipped to the
    minimum rotated rectangle of its host wall's section is added as boundary geometry (no effect where the body
    is solid: the clipped box then lies inside the wall)."""

    def __init__(self, meshes, bounding_ids, openings=(), close_r=0.0):
        self.close_r = close_r   # > 0: morphological closing of the section linework (bridges gaps < 2r)
        self.meshes = meshes
        self.ids = [i for i in bounding_ids if i in meshes]
        self.zr = {i: C.zrange(meshes[i]) for i in self.ids}
        self.openings = [(o, h) for o, h in openings if o in meshes]
        self.lines = {}          # (id, zkey) -> [LineString]
        self.faces = {}          # zkey -> (faces, tree)

    def closure_lines(self, z):
        out = []
        for o, hosts in self.openings:
            lo, hi = C.zrange(self.meshes[o])
            if not lo < z < hi:
                continue
            host = unary_union([C.section_polygon(self.meshes[h], z) for h in hosts if h in self.meshes
                                and self.zr.get(h, (1e9, -1e9))[0] < z < self.zr.get(h, (1e9, -1e9))[1]])
            if host.is_empty:
                continue
            g = C.section_polygon(self.meshes[o], z).intersection(host.minimum_rotated_rectangle)
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon" and p.area > 1e-6:
                    out.append(p.exterior)
        return out

    def zkey(self, z):
        return round(z + C.CUT, 2) + 1.37e-4          # jitter: no mesh vertex sits exactly on the plane

    def element_lines(self, i, z):
        k = (i, z)
        if k not in self.lines:
            self.lines[k] = C.section_lines(self.meshes[i], z)
        return self.lines[k]

    def faces_at(self, z):
        if z not in self.faces:
            lines = [ln for i in self.ids if self.zr[i][0] < z < self.zr[i][1] for ln in self.element_lines(i, z)]
            lines += self.closure_lines(z)
            if lines and self.close_r:
                r = self.close_r
                polys = []
                for i in self.ids:
                    if self.zr[i][0] < z < self.zr[i][1]:
                        p = C.section_polygon(self.meshes[i], z)
                        polys.append(p if not p.is_empty else
                                     unary_union(self.element_lines(i, z)).buffer(0.005))
                polys += [Polygon(e) for e in self.closure_lines(z)]
                mass = unary_union(polys).buffer(r, join_style="mitre").buffer(-r, join_style="mitre")
                lines = [mass.boundary]
            faces = list(polygonize(unary_union(lines))) if lines else []
            self.faces[z] = (faces, STRtree(faces) if faces else None)
        return self.faces[z]

    def invalidate(self, ids, meshes):
        """element meshes changed (regenerated walls): drop their lines and every face set"""
        for i in ids:
            self.meshes[i] = meshes[i]
            if i in self.zr:
                self.zr[i] = C.zrange(meshes[i])
        self.lines = {k: v for k, v in self.lines.items() if k[0] not in set(ids)}
        self.faces = {}

    def add_ids(self, ids):
        for i in ids:
            if i not in self.ids and i in self.meshes:
                self.ids.append(i)
                self.zr[i] = C.zrange(self.meshes[i])
        self.faces = {}

    def room(self, footprint, z0):
        z = self.zkey(z0)
        faces, tree = self.faces_at(z)
        if tree is None:
            return None, None
        inner = footprint.buffer(-0.2)
        seed = (inner if not inner.is_empty else footprint).representative_point()
        for j in tree.query(seed):
            if faces[j].contains(seed):
                return faces[j], seed
        return None, seed



def boundary_offset(room, ref):
    """mean offset d with room ~ ref.buffer(d) (d = dA / perimeter) and the IoU after that offset"""
    if room is None or ref is None or ref.is_empty:
        return None, None
    d = (room.area - ref.area) / max(ref.length, 1e-9)
    adj = ref.buffer(d, join_style="mitre")
    iou = room.intersection(adj).area / max(room.union(adj).area, 1e-9)
    return d, iou


def iou(a, b):
    if a is None or b is None or a.is_empty or b.is_empty:
        return None
    return a.intersection(b).area / max(a.union(b).area, 1e-9)


