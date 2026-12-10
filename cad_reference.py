"""
CAD B-Rep reference cache and viewport tessellation for CADOrigami.

Stores authoritative OCP TopoDS shapes and derives display/picking data
(triangulated face batches + sampled edge polylines + BVH) without creating
Blender NURBS/mesh datablocks.
"""
import math
import json
from dataclasses import dataclass, field

from mathutils import Vector
from mathutils.bvhtree import BVHTree

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except Exception:
    gpu = None
    batch_for_shader = None


@dataclass
class CadEdgeDisplay:
    edge_id: int
    patch_ids: list
    role: str
    points: list  # list[tuple(x,y,z)] in Blender units


@dataclass
class CadFaceRecord:
    patch_id: int
    patch_type: str
    surface_type: str
    face: object
    center: tuple
    normal: tuple
    tangent: tuple
    adj_patch_ids: list = field(default_factory=list)
    edge_ids: list = field(default_factory=list)
    radius_mm: float = 0.0
    area_mm2: float = 0.0
    tri_coords: list = field(default_factory=list)
    tri_indices: list = field(default_factory=list)
    edge_polylines: list = field(default_factory=list)  # list[list[tuple]]
    bbox_min: tuple = (0.0, 0.0, 0.0)
    bbox_max: tuple = (0.0, 0.0, 0.0)


class CadReferenceCache:
    def __init__(self):
        self.shape = None
        self.filepath = ""
        self.scale_factor = 0.001
        self.faces = {}      # patch_id -> CadFaceRecord
        self.edges = {}      # edge_id -> CadEdgeDisplay
        self.bvh = None
        self.bvh_face_ids = []  # per triangle
        self.batches_dirty = True
        self.face_batches = {}  # patch_id -> batch
        self.edge_batches = {}  # patch_id/edge_id -> coords list
        self.deflection = 0.2

    def clear(self):
        self.shape = None
        self.filepath = ""
        self.faces.clear()
        self.edges.clear()
        self.bvh = None
        self.bvh_face_ids = []
        self.face_batches.clear()
        self.edge_batches.clear()
        self.batches_dirty = True

    def build_bvh(self):
        tris = []
        face_ids = []
        for pid, rec in self.faces.items():
            coords = rec.tri_coords
            for tri in rec.tri_indices:
                a, b, c = tri
                if a >= len(coords) or b >= len(coords) or c >= len(coords):
                    continue
                tris.append((Vector(coords[a]), Vector(coords[b]), Vector(coords[c])))
                face_ids.append(int(pid))
        if tris:
            poly_verts = []
            poly_indices = []
            for i, (a, b, c) in enumerate(tris):
                base = len(poly_verts)
                poly_verts.extend([a, b, c])
                poly_indices.append([base, base + 1, base + 2])
            self.bvh = BVHTree.FromPolygons(poly_verts, poly_indices, epsilon=1e-6)
        else:
            self.bvh = None
        self.bvh_face_ids = face_ids

    def raycast(self, origin, direction, max_dist=1e9):
        if self.bvh is None:
            return None
        loc, normal, index, dist = self.bvh.ray_cast(Vector(origin), Vector(direction), max_dist)
        if loc is None or index is None or index >= len(self.bvh_face_ids):
            return None
        return {
            "location": loc,
            "normal": normal,
            "face_id": int(self.bvh_face_ids[index]),
            "distance": float(dist),
        }

    def get_face(self, patch_id):
        return self.faces.get(int(patch_id))

    def raycast_edge(self, origin, direction, max_dist=1e9, radius=0.01):
        """Pick nearest CAD edge polyline to a view ray (world units)."""
        o = Vector(origin); d = Vector(direction)
        if d.length < 1e-12:
            return None
        d.normalize()
        best = None
        for eid, ed in self.edges.items():
            pts = ed.points
            if not pts or len(pts) < 2:
                continue
            for i in range(len(pts)-1):
                a = Vector(pts[i]); b = Vector(pts[i+1])
                ab = b-a
                ab2 = ab.length_squared
                if ab2 < 1e-12:
                    continue
                w0 = o-a
                A = d.dot(d); B = d.dot(ab); C = ab.dot(ab)
                Dd = d.dot(w0); E = ab.dot(w0)
                denom = A*C - B*B
                if abs(denom) < 1e-10:
                    t = 0.0
                    u = E/C if C>1e-12 else 0.0
                else:
                    t = (B*E - C*Dd) / denom
                    u = (A*E - B*Dd) / denom
                if t < 0 or t > max_dist:
                    continue
                u = max(0.0, min(1.0, u))
                pr = o + d*t
                ps = a + ab*u
                dist3 = (pr-ps).length
                tol = max(radius, t*0.01)
                if dist3 <= tol and (best is None or t < best["distance"]):
                    best = {
                        "edge_id": int(eid),
                        "location": (float(ps.x), float(ps.y), float(ps.z)),
                        "distance": float(t),
                        "hit_distance": float(dist3),
                        "role": ed.role,
                        "patch_ids": list(ed.patch_ids),
                    }
        return best


_CACHE = CadReferenceCache()


def get_cache():
    return _CACHE
