"""Room polygons of the real models, derived at the cut height from bounding elements."""
from __future__ import annotations

from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from bimforesight.benchmark.twp import geom as G


class Deriver:
    def __init__(self, meshes, bounding_ids, openings=(), vbounds=()):
        self.meshes = meshes
        self.ids = [i for i in bounding_ids if i in meshes]
        self.zr = {i: G.zrange(meshes[i]) for i in self.ids}
        self.openings = [(o, h) for o, h in openings if o in meshes]
        self.vbounds = vbounds
        self.lines = {}
        self.faces = {}

    def closure_lines(self, z):
        out = []
        for o, hosts in self.openings:
            lo, hi = G.zrange(self.meshes[o])
            if not lo < z < hi:
                continue
            host = unary_union([G.section_polygon(self.meshes[h], z) for h in hosts if h in self.meshes
                                and self.zr.get(h, (1e9, -1e9))[0] < z < self.zr.get(h, (1e9, -1e9))[1]])
            if host.is_empty:
                continue
            g = G.section_polygon(self.meshes[o], z).intersection(host.minimum_rotated_rectangle)
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon" and p.area > 1e-6:
                    out.append(p.exterior)
        return out

    def zkey(self, z):
        return round(z + G.CUT, 2) + 1.37e-4          # jitter: no mesh vertex sits exactly on the plane

    def element_lines(self, i, z):
        k = (i, z)
        if k not in self.lines:
            self.lines[k] = G.section_lines(self.meshes[i], z)
        return self.lines[k]

    def faces_at(self, z):
        if z not in self.faces:
            lines = [ln for i in self.ids if self.zr[i][0] < z < self.zr[i][1] for ln in self.element_lines(i, z)]
            lines += self.closure_lines(z) + G.virtual_lines_at(self.vbounds, z)
            faces = list(polygonize(unary_union(lines))) if lines else []
            self.faces[z] = (faces, STRtree(faces) if faces else None)
        return self.faces[z]

    def invalidate(self, ids, meshes):
        """element meshes changed (regenerated walls): drop their lines and every face set"""
        for i in ids:
            self.meshes[i] = meshes[i]
            if i in self.zr:
                self.zr[i] = G.zrange(meshes[i])
        self.lines = {k: v for k, v in self.lines.items() if k[0] not in set(ids)}
        self.faces = {}

    def room(self, footprint, z0, seed=None):
        z = self.zkey(z0)
        faces, tree = self.faces_at(z)
        if tree is None:
            return None, None
        if seed is None:
            inner = footprint.buffer(-0.2)
            seed = (inner if not inner.is_empty else footprint).representative_point()
        for j in tree.query(seed):
            if faces[j].contains(seed):
                return faces[j], seed
        return None, seed


def deriver(f, meshes, variant="B"):
    """A: Bonsai bounding classes (+ parts of them); B: A + host-clipped opening sections"""
    bounding, parent = G.bounding_elements(f)
    openings = []
    if variant == "B":
        kids = {}
        for p, a in parent.items():
            kids.setdefault(a, []).append(p)
        for o in f.by_type("IfcOpeningElement"):
            for v in o.VoidsElements:
                h = v.RelatingBuildingElement
                if h.is_a("IfcWall"):
                    openings.append((o.id(), [h.id()] + kids.get(h.id(), [])))
    return Deriver(meshes, [e.id() for e in bounding], openings, G.virtual_boundaries(f, G.scale(f)))


def boundary_offset(room, ref):
    """mean offset d with room ~ ref.buffer(d) (d = dA / perimeter) and the IoU after that offset"""
    if room is None or ref is None or ref.is_empty:
        return None, None
    d = (room.area - ref.area) / max(ref.length, 1e-9)
    adj = ref.buffer(d, join_style="mitre")
    return d, room.intersection(adj).area / max(room.union(adj).area, 1e-9)


def iou(a, b):
    if a is None or b is None or a.is_empty or b.is_empty:
        return None
    return a.intersection(b).area / max(a.union(b).area, 1e-9)
