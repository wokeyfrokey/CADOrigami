"""
Global CAD Edge Discretization, Curve Role & Ownership Registry for CADOrigami.

Tracks every unique topological `TopoDS_Edge` across the imported STEP model:
  - Canonical edge ID (`eid`) and curve semantic role:
      'BOUNDARY_CURVE', 'FEATURE_CURVE', 'FILLET_TANGENT_CURVE', 'GUIDE_CURVE'
  - Adjacent patch IDs (`adj_patch_ids`)
  - Synchronized segment count (`n_segs`) across shared boundaries
  - Sampled 3D points (in Blender units) and created native NURBS curve object name
"""

from dataclasses import dataclass, field


@dataclass
class EdgeRecord:
    """Canonical model-level record for one unique topological CAD edge."""
    eid: int
    bucket_key: tuple
    edge: object                 # TopoDS_Edge
    adj_faces: list              # list of adjacent TopoDS_Face
    adj_patch_ids: list = field(default_factory=list)
    curve_role: str = "FEATURE_CURVE"
    n_segs: int = 4
    is_line: bool = False
    is_seam: bool = False
    is_cad_open_boundary: bool = False
    is_cad_non_manifold: bool = False
    curve_object_name: str = ""
    sampled_points: list = field(default_factory=list)  # list[(x, y, z)] in Blender units


class GlobalEdgeRegistry:
    """Model-level owner of all CAD edges, curve roles, and synchronized segment counts."""

    def __init__(self):
        self.records = []            # list[EdgeRecord]
        self.key_to_ids = {}         # midpoint_key -> list[(TopoDS_Edge, eid)]
        self.degenerated_count = 0
        self.seam_edge_count = 0
        self.cad_open_edge_count = 0
        self.cad_non_manifold_edge_count = 0

    def register_edge(
        self,
        key,
        edge,
        adj_faces,
        adj_patch_ids,
        n_segs,
        is_line,
        curve_role="FEATURE_CURVE",
    ):
        """Registers a unique non-degenerated CAD edge and detects seam/open status."""
        from OCP.BRep import BRep_Tool

        is_closed_fn = getattr(BRep_Tool, "IsClosed_s", None) or BRep_Tool.IsClosed

        is_seam = False
        if len(adj_faces) == 1:
            try:
                is_seam = bool(is_closed_fn(edge, adj_faces[0]))
            except Exception:
                is_seam = False

        is_open = (len(adj_faces) == 1 and not is_seam)
        is_non_man = (len(adj_faces) > 2)

        eid = len(self.records)
        rec = EdgeRecord(
            eid=eid,
            bucket_key=key,
            edge=edge,
            adj_faces=list(adj_faces),
            adj_patch_ids=list(adj_patch_ids),
            curve_role=curve_role,
            n_segs=max(1, int(n_segs)),
            is_line=bool(is_line),
            is_seam=is_seam,
            is_cad_open_boundary=is_open,
            is_cad_non_manifold=is_non_man,
        )
        self.records.append(rec)
        self.key_to_ids.setdefault(key, []).append((edge, eid))

        if is_seam:
            self.seam_edge_count += 1
        elif is_open:
            self.cad_open_edge_count += 1
        elif is_non_man:
            self.cad_non_manifold_edge_count += 1

        return eid

    def find_edge_id(self, edge, midpoint_key_fn):
        """Returns canonical `eid` for `edge`, or -1 if not registered."""
        k = midpoint_key_fn(edge)
        if k is None or k not in self.key_to_ids:
            return -1
        for existing_edge, eid in self.key_to_ids[k]:
            if existing_edge.IsSame(edge):
                return eid
        return -1

    def sample_all_points(self, scale_factor):
        """Samples every registered edge into Blender-scaled 3D coordinates."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        for rec in self.records:
            try:
                curve = BRepAdaptor_Curve(rec.edge)
                u0 = curve.FirstParameter()
                u1 = curve.LastParameter()
            except Exception:
                continue

            n = max(1, rec.n_segs)
            pts = []
            for i in range(n + 1):
                u = u0 + (u1 - u0) * (i / n)
                p = curve.Value(u)
                pts.append((p.X() * scale_factor, p.Y() * scale_factor, p.Z() * scale_factor))
            rec.sampled_points = pts

    def get_oriented_points(self, eid, edge):
        """Returns sampled points for `eid` oriented to match `edge.Orientation()`."""
        from OCP.TopAbs import TopAbs_REVERSED

        if eid < 0 or eid >= len(self.records):
            return []
        pts = self.records[eid].sampled_points
        if edge.Orientation() == TopAbs_REVERSED:
            return list(reversed(pts))
        return list(pts)

    def summary_dict(self):
        return {
            "unique_cad_edges": len(self.records),
            "degenerated_cad_edges": self.degenerated_count,
            "seam_cad_edges": self.seam_edge_count,
            "intentional_open_cad_edges": self.cad_open_edge_count,
            "non_manifold_cad_edges": self.cad_non_manifold_edge_count,
        }
