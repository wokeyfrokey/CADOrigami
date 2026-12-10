"""
B-Rep Face & Edge Semantic Classifier for CADOrigami.

Classifies B-Rep faces into:
  - 'PLANAR_FACE' : planar surface (not identified as a chamfer bevel)
  - 'CURVED_FACE' : general curved surface (cylinders, cones, spheres, B-splines)
  - 'FILLET'      : tangent-bounded blend surface within fillet_max_radius
  - 'CHAMFER'     : narrow planar bevel strip connecting two faces at bevel angles

Classifies B-Rep edges into:
  - 'BOUNDARY_CURVE'       : open CAD shell boundary (1 adjacent face, non-seam)
  - 'FILLET_TANGENT_CURVE' : G1 tangent seam between a fillet and adjacent face
  - 'FEATURE_CURVE'        : sharp crease / hard edge between faces
  - 'GUIDE_CURVE'          : periodic seam or internal guide edge

Lazy-imports `OCP` inside functions so Blender UI/property registration works
cleanly even if OCP is unavailable.
"""

import math


def _ocp_converters():
    from OCP.TopoDS import TopoDS
    to_face = getattr(TopoDS, "Face", None) or TopoDS.Face_s
    to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s
    return to_face, to_edge


def _edge_midpoint_key(edge):
    """Returns a rounded 3D midpoint tuple to bucket shared B-Rep edges quickly."""
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        c = BRepAdaptor_Curve(edge)
        mid = 0.5 * (c.FirstParameter() + c.LastParameter())
        p = c.Value(mid)
        return (round(p.X(), 3), round(p.Y(), 3), round(p.Z(), 3))
    except Exception:
        return None


def _build_edge_face_map(shape):
    """Maps each B-Rep edge to its adjacent faces using pure Python (OCCT 7 & 8 safe)."""
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE

    to_face, to_edge = _ocp_converters()
    buckets = {}
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        face = to_face(exp_f.Current())
        exp_e = TopExp_Explorer(face, TopAbs_EDGE)
        while exp_e.More():
            edge = to_edge(exp_e.Current())
            key = _edge_midpoint_key(edge)
            if key is not None:
                entry = buckets.setdefault(key, [])
                matched = False
                for existing_edge, faces in entry:
                    if existing_edge.IsSame(edge):
                        if not any(f.IsSame(face) for f in faces):
                            faces.append(face)
                        matched = True
                        break
                if not matched:
                    entry.append((edge, [face]))
            exp_e.Next()
        exp_f.Next()
    return buckets


def _get_adjacent_faces(edge, buckets):
    key = _edge_midpoint_key(edge)
    if key is None or key not in buckets:
        return []
    for existing_edge, faces in buckets[key]:
        if existing_edge.IsSame(edge):
            return faces
    return []


def _face_normal_at_edge_mid(edge, face):
    """Returns the unit outward normal of `face` at the midpoint of `edge`."""
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve2d
        from OCP.BRepGProp import BRepGProp_Face
        from OCP.gp import gp_Pnt, gp_Vec

        c2d = BRepAdaptor_Curve2d(edge, face)
        mid = 0.5 * (c2d.FirstParameter() + c2d.LastParameter())
        uv = c2d.Value(mid)
        p = gp_Pnt()
        v = gp_Vec()
        BRepGProp_Face(face).Normal(uv.X(), uv.Y(), p, v)
        if v.Magnitude() > 1e-9:
            v.Normalize()
            return v
    except Exception:
        pass
    return None


# Single source for the G1 (tangent-continuous) cosine threshold used by face
# classification and by chain selection in `remesher.py`. 0.985 is ~= 10 deg.
G1_COS_TOL = 0.985


def _count_tangent_edges(face, edge_face_buckets, cos_tol=G1_COS_TOL):
    """Counts how many boundary edges of `face` meet an adjacent face smoothly (G1)."""
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE

    _to_face, to_edge = _ocp_converters()
    tangent_count = 0
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = to_edge(exp.Current())
        adj_faces = _get_adjacent_faces(edge, edge_face_buckets)
        if len(adj_faces) == 2:
            n1 = _face_normal_at_edge_mid(edge, adj_faces[0])
            n2 = _face_normal_at_edge_mid(edge, adj_faces[1])
            if n1 and n2 and abs(n1.Dot(n2)) >= cos_tol:
                tangent_count += 1
        exp.Next()
    return tangent_count


def _estimate_planar_chamfer(face, edge_face_buckets, chamfer_max_width=10.0):
    """
    Heuristically detects a planar chamfer bevel:
      - 4-edge (or narrow elongated) planar face
      - Narrow width <= chamfer_max_width and aspect ratio >= 2.0
      - At least 2 edges meeting neighbors at bevel angles (~20° to ~70°).
    """
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    if chamfer_max_width <= 0.0:
        return False

    _to_face, to_edge = _ocp_converters()
    edge_lengths = []
    bevel_edges = 0
    seen = []

    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = to_edge(exp.Current())
        if any(e.IsSame(edge) for e in seen):
            exp.Next()
            continue
        seen.append(edge)

        try:
            c = BRepAdaptor_Curve(edge)
            p0 = c.Value(c.FirstParameter())
            p1 = c.Value(c.LastParameter())
            length = p0.Distance(p1)
            edge_lengths.append(length)
        except Exception:
            pass

        adj = _get_adjacent_faces(edge, edge_face_buckets)
        if len(adj) == 2:
            n1 = _face_normal_at_edge_mid(edge, adj[0])
            n2 = _face_normal_at_edge_mid(edge, adj[1])
            if n1 and n2:
                dot = max(-1.0, min(1.0, abs(n1.Dot(n2))))
                ang_deg = math.degrees(math.acos(dot))
                if 20.0 <= ang_deg <= 70.0:
                    bevel_edges += 1
        exp.Next()

    if bevel_edges < 2 or len(edge_lengths) < 3 or len(edge_lengths) > 6:
        return False

    try:
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = float(props.Mass())
        max_len = max(edge_lengths)
        if max_len <= 1e-6:
            return False
        est_width = area / max_len
        return est_width <= chamfer_max_width and (max_len / max(est_width, 1e-6)) >= 2.0
    except Exception:
        return False


def classify_edge_role(edge, adj_faces, patch_type_by_face_idx, face_index_lookup, cos_tol=G1_COS_TOL):
    """
    Classifies a `TopoDS_Edge` into:
      'BOUNDARY_CURVE', 'FILLET_TANGENT_CURVE', 'FEATURE_CURVE', or 'GUIDE_CURVE'.
    """
    from OCP.BRep import BRep_Tool

    is_closed_fn = getattr(BRep_Tool, "IsClosed_s", None) or BRep_Tool.IsClosed

    if len(adj_faces) == 1:
        try:
            if is_closed_fn(edge, adj_faces[0]):
                return "GUIDE_CURVE"
        except Exception:
            pass
        return "BOUNDARY_CURVE"

    if len(adj_faces) == 2:
        n1 = _face_normal_at_edge_mid(edge, adj_faces[0])
        n2 = _face_normal_at_edge_mid(edge, adj_faces[1])
        is_tangent = bool(n1 and n2 and abs(n1.Dot(n2)) >= cos_tol)

        types = []
        for f in adj_faces:
            idx = face_index_lookup(f)
            if idx is not None and idx in patch_type_by_face_idx:
                types.append(patch_type_by_face_idx[idx])

        if is_tangent and any(t == "FILLET" for t in types):
            return "FILLET_TANGENT_CURVE"
        if is_tangent:
            return "GUIDE_CURVE"
        return "FEATURE_CURVE"

    return "FEATURE_CURVE"


def classify_shape_with_map(shape, fillet_max_radius=10.0, chamfer_max_width=10.0):
    """
    Classifies every B-Rep face in `shape` as 'PLANAR_FACE', 'CURVED_FACE',
    'FILLET', or 'CHAMFER', and returns `(results, edge_face_buckets)`.
    """
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import (
        GeomAbs_Plane,
        GeomAbs_Cylinder,
        GeomAbs_Sphere,
        GeomAbs_Torus,
        GeomAbs_BSplineSurface,
    )

    to_face, _to_edge = _ocp_converters()
    edge_face_buckets = _build_edge_face_map(shape)

    results = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = to_face(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()

        if stype == GeomAbs_Plane:
            if _estimate_planar_chamfer(face, edge_face_buckets, chamfer_max_width=chamfer_max_width):
                category = "CHAMFER"
            else:
                category = "PLANAR_FACE"
        else:
            tangent_edges = _count_tangent_edges(face, edge_face_buckets)
            is_fillet = False

            if stype == GeomAbs_Cylinder:
                radius = surf.Cylinder().Radius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_Torus:
                radius = surf.Torus().MinorRadius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_Sphere:
                radius = surf.Sphere().Radius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_BSplineSurface:
                if tangent_edges >= 2:
                    is_fillet = True

            category = "FILLET" if is_fillet else "CURVED_FACE"

        results.append((face, category))
        exp.Next()

    return results, edge_face_buckets


def classify_shape(shape, fillet_max_radius=10.0, chamfer_max_width=10.0):
    """Classifies every B-Rep face in `shape`."""
    results, _ = classify_shape_with_map(
        shape,
        fillet_max_radius=fillet_max_radius,
        chamfer_max_width=chamfer_max_width,
    )
    return results


def classify_step_faces(shape, fillet_max_radius=10.0, chamfer_max_width=10.0):
    """
    CADOrigami import API.
    Returns (classified_faces, brep_hints, edge_face_buckets, model_diag_mm).
    classified_faces: list[(TopoDS_Face, category)]
    """
    # model diag for mm hints
    model_diag_mm = 100.0
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box)
        xmin,ymin,zmin,xmax,ymax,zmax = box.Get()
        dx=xmax-xmin; dy=ymax-ymin; dz=zmax-zmin
        model_diag_mm = math.sqrt(dx*dx+dy*dy+dz*dz)
    except Exception:
        pass
    results, edge_face_buckets = classify_shape_with_map(shape, fillet_max_radius=fillet_max_radius, chamfer_max_width=chamfer_max_width)
    brep_hints = {"model_diag_mm": model_diag_mm}
    return results, brep_hints, edge_face_buckets, model_diag_mm

