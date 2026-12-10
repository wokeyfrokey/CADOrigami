"""
STEP CAD reference importer/cache bridge for CADOrigami.

Loads `.STEP` B-Rep via OCP, classifies faces/edges, stores authoritative shape
and display/picking tessellation in `cad_reference` cache. No Blender NURBS
objects are created.
"""
import json
import math
import os

import bpy
from mathutils import Vector

from . import analysis
from . import classifier
from . import edge_registry
from . import cad_reference


def check_ocp_available():
    try:
        from OCP.STEPControl import STEPControl_Reader  # noqa: F401
        return True, ""
    except Exception as exc:
        return False, (
            "OpenCASCADE (OCP) Python bindings are not available in this Blender environment. "
            f"Ensure cadquery_ocp_novtk wheels are installed ({exc})."
        )


def _ocp_shorthand():
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_WIRE
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRep import BRep_Tool
    from OCP.TopoDS import TopoDS
    from OCP.BRepTools import BRepTools

    def _pick(obj, *names):
        for n in names:
            if hasattr(obj, n):
                return getattr(obj, n)
        raise AttributeError(f"{obj} missing {names}")

    return {
        "TopExp_Explorer": TopExp_Explorer,
        "TopAbs_FACE": TopAbs_FACE,
        "TopAbs_EDGE": TopAbs_EDGE,
        "TopAbs_WIRE": TopAbs_WIRE,
        "TopLoc_Location": TopLoc_Location,
        "BRep_Tool": BRep_Tool,
        "TopoDS": TopoDS,
        "BRepTools": BRepTools,
        "to_face": _pick(TopoDS, "Face", "Face_s"),
        "to_edge": _pick(TopoDS, "Edge", "Edge_s"),
        "to_wire": _pick(TopoDS, "Wire", "Wire_s"),
        "surface": _pick(BRep_Tool, "Surface", "Surface_s"),
        "curve": _pick(BRep_Tool, "Curve", "Curve_s"),
        "is_closed": _pick(BRep_Tool, "IsClosed", "IsClosed_s"),
        "degenerated": _pick(BRep_Tool, "Degenerated", "Degenerated_s"),
    }


def _get_or_create_collection(parent_collection, name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if parent_collection is not None and col.name not in parent_collection.children:
        try:
            parent_collection.children.link(col)
        except RuntimeError:
            pass
    return col


def _find_face_index(face, all_faces):
    for idx, f in enumerate(all_faces):
        try:
            if f.IsSame(face):
                return idx
        except Exception:
            if f == face:
                return idx
    return None


def _shape_to_blender_units(shape, scale=0.001):
    from OCP.gp import gp_Trsf, gp_Pnt
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

    trsf = gp_Trsf()
    trsf.SetScale(gp_Pnt(0, 0, 0), scale)
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _sample_edge_points(edge, deflection=0.1):
    """Sample a TopoDS_Edge into list[(x,y,z)] in model units (mm)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    try:
        c = BRepAdaptor_Curve(edge)
        u0 = c.FirstParameter()
        u1 = c.LastParameter()
        # Lines/circles can be sampled coarsely but uniformly; deflection sampler handles general case.
        disc = GCPnts_QuasiUniformDeflection(c, max(0.01, deflection), u0, u1)
        if disc.IsDone() and disc.NbPoints() >= 2:
            pts = []
            for i in range(1, disc.NbPoints() + 1):
                p = disc.Value(i)
                pts.append((float(p.X()), float(p.Y()), float(p.Z())))
            return pts
    except Exception:
        pass
    # Fallback uniform parameter sampling
    try:
        c = BRepAdaptor_Curve(edge)
        u0 = c.FirstParameter(); u1 = c.LastParameter()
        n = 24
        pts = []
        for i in range(n + 1):
            u = u0 + (u1-u0)*(i/n)
            p = c.Value(u)
            pts.append((float(p.X()), float(p.Y()), float(p.Z())))
        return pts
    except Exception:
        return []


def _tessellate_face(face, deflection=0.2, scale=0.001):
    """Return (tri_coords, tri_indices, edge_polylines) in Blender units."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(face, float(deflection), False, 0.5, True)
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    coords = []
    indices = []
    if tri is not None:
        trsf = loc.Transformation()
        n_nodes = tri.NbNodes()
        # OCCT node indices are 1-based
        for i in range(1, n_nodes + 1):
            p = tri.Node(i)
            p.Transform(trsf)
            coords.append((float(p.X()) * scale, float(p.Y()) * scale, float(p.Z()) * scale))
        n_tris = tri.NbTriangles()
        for i in range(1, n_tris + 1):
            t = tri.Triangle(i)
            a, b, c = t.Get()
            # ensure 0-based and in range
            a -= 1; b -= 1; c -= 1
            if min(a,b,c) >= 0 and max(a,b,c) < len(coords):
                # Orient? keep as-is; normals not critical for overlay
                indices.append((int(a), int(b), int(c)))

    # Boundary/feature edge polylines (actual CAD edges, not mesh silhouette)
    edge_polys = []
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    to_edge = getattr(TopoDS, "Edge", None) or (getattr(TopoDS, "Edge_s", None))
    if to_edge is None:
        # fallback: try calling cast
        def to_edge(x): return x
    seen = set()
    while exp.More():
        e = to_edge(exp.Current()) if callable(to_edge) else exp.Current()
        # avoid duplicates by hashing sampled midpoint
        try:
            pts = _sample_edge_points(e, deflection=deflection)
        except Exception:
            pts = []
        if len(pts) >= 2:
            key = (round(pts[0][0],4), round(pts[0][1],4), round(pts[0][2],4), round(pts[-1][0],4), round(pts[-1][1],4), round(pts[-1][2],4), len(pts))
            if key not in seen:
                seen.add(key)
                edge_polys.append([(p[0]*scale, p[1]*scale, p[2]*scale) for p in pts])
        exp.Next()

    if not coords:
        # fallback: try to sample a small UV grid (rare)
        pass
    return coords, indices, edge_polys


def import_step_reference(context, filepath, settings):
    """Import STEP as authoritative CAD reference (no NURBS objects)."""
    ok, msg = check_ocp_available()
    if not ok:
        raise RuntimeError(msg)

    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_WIRE
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Line

    sh = _ocp_shorthand()
    reader = STEPControl_Reader()
    if reader.ReadFile(filepath) != IFSelect_RetDone:
        raise RuntimeError(f"Could not read STEP file: {filepath}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        raise RuntimeError("STEP file contains no valid shape.")

    scale = float(settings.scale_factor)
    classified_faces, _brep_hints, edge_face_buckets, model_diag_mm = classifier.classify_step_faces(shape)
    if not classified_faces:
        raise RuntimeError("STEP file contains no B-Rep faces.")

    faces_only = [f for f, _cat in classified_faces]
    patch_type_by_idx = {idx: cat for idx, (_f, cat) in enumerate(classified_faces)}

    cache = cad_reference.get_cache()
    cache.clear()
    cache.shape = shape
    cache.filepath = filepath
    cache.scale_factor = scale
    cache.deflection = float(getattr(settings, "cad_display_deflection", 0.2))

    # Build edge registry for adjacency/roles (no curve objects)
    reg = edge_registry.GlobalEdgeRegistry()
    face_edge_ids = {idx: [] for idx in range(len(faces_only))}
    face_adj_ids = {idx: set() for idx in range(len(faces_only))}

    BRepTools = sh["BRepTools"]
    for f_idx, face in enumerate(faces_only):
        outer_w = None
        try:
            outer_w_fn = getattr(BRepTools, "OuterWire_s", None) or getattr(BRepTools, "OuterWire", None)
            if outer_w_fn:
                outer_w = outer_w_fn(face)
        except Exception:
            outer_w = None
        exp_w = TopExp_Explorer(face, TopAbs_WIRE)
        while exp_w.More():
            wire = sh["to_wire"](exp_w.Current())
            is_outer = False
            try:
                is_outer = outer_w is not None and wire.IsSame(outer_w)
            except Exception:
                pass
            exp_e = TopExp_Explorer(wire, TopAbs_EDGE)
            while exp_e.More():
                edge = sh["to_edge"](exp_e.Current())
                if sh["degenerated"](edge):
                    reg.degenerated_count += 1
                    exp_e.Next(); continue
                key = classifier._edge_midpoint_key(edge)
                if key is None:
                    exp_e.Next(); continue
                eid = reg.find_edge_id(edge, classifier._edge_midpoint_key)
                if eid < 0:
                    adj_faces = classifier._get_adjacent_faces(edge, edge_face_buckets)
                    adj_pids = []
                    for af in adj_faces:
                        af_idx = _find_face_index(af, faces_only)
                        if af_idx is not None and af_idx not in adj_pids:
                            adj_pids.append(af_idx)
                    role = classifier.classify_edge_role(edge, adj_faces, patch_type_by_idx, lambda f: _find_face_index(f, faces_only))
                    try:
                        is_line = (BRepAdaptor_Curve(edge).GetType() == GeomAbs_Line)
                    except Exception:
                        is_line = False
                    n_segs = 8
                    eid = reg.register_edge(key=key, edge=edge, adj_faces=adj_faces, adj_patch_ids=adj_pids, n_segs=n_segs, is_line=is_line, curve_role=role)
                if eid not in face_edge_ids[f_idx]:
                    face_edge_ids[f_idx].append(eid)
                rec = reg.records[eid]
                for apid in rec.adj_patch_ids:
                    if apid != f_idx:
                        face_adj_ids[f_idx].add(apid)
                exp_e.Next()
            exp_w.Next()

    reg.sample_all_points(scale)
    for rec in reg.records:
        # rec.sampled_points are already in Blender units (scale applied)
        cache.edges[rec.eid] = cad_reference.CadEdgeDisplay(
            edge_id=rec.eid,
            patch_ids=list(rec.adj_patch_ids),
            role=rec.curve_role,
            points=[(float(p[0]), float(p[1]), float(p[2])) for p in rec.sampled_points],
        )

    # Populate patches (no Blender objects)
    settings.patches.clear()
    counts = {"PLANAR_FACE": 0, "CURVED_FACE": 0, "FILLET": 0, "CHAMFER": 0, "CURVE": 0}

    for f_idx, (face, category) in enumerate(classified_faces):
        desc = analysis.analyze_ocp_face(
            patch_id=f_idx, face=face, category=category,
            outer_edge_count=0, inner_wire_count=0, has_seam=False,
            model_diag_mm=model_diag_mm,
        )
        desc.adj_patch_ids = sorted(face_adj_ids[f_idx])
        desc.edge_ids = list(face_edge_ids[f_idx])

        tri_coords, tri_indices, edge_polys = _tessellate_face(face, deflection=cache.deflection, scale=scale)
        rec = cad_reference.CadFaceRecord(
            patch_id=f_idx,
            patch_type=category,
            surface_type=desc.surface_type,
            face=face,
            center=(desc.center_mm[0]*scale, desc.center_mm[1]*scale, desc.center_mm[2]*scale),
            normal=desc.normal,
            tangent=desc.tangent,
            adj_patch_ids=list(desc.adj_patch_ids),
            edge_ids=list(desc.edge_ids),
            radius_mm=float(desc.radius_mm),
            area_mm2=float(desc.area_mm2),
            tri_coords=tri_coords,
            tri_indices=tri_indices,
            edge_polylines=edge_polys,
        )
        if tri_coords:
            xs = [p[0] for p in tri_coords]; ys=[p[1] for p in tri_coords]; zs=[p[2] for p in tri_coords]
            rec.bbox_min=(min(xs),min(ys),min(zs)); rec.bbox_max=(max(xs),max(ys),max(zs))
        cache.faces[f_idx] = rec

        item = settings.patches.add()
        item.patch_id = f_idx
        item.name = f"Face_{f_idx:03d}_{category}_{desc.surface_type}"
        item.patch_type = category
        item.auto_patch_type = category
        item.surface_type = desc.surface_type
        item.radius_mm = desc.radius_mm
        item.area_mm2 = desc.area_mm2
        item.surface_object = None
        item.curve_object = None
        item.visible = True
        item.locked = False
        item.adj_patch_ids = json.dumps(desc.adj_patch_ids)
        item.edge_ids = json.dumps(desc.edge_ids)
        item.center = rec.center
        item.normal = desc.normal
        item.tangent = desc.tangent
        counts[category] = counts.get(category, 0) + 1

    # Add curve/edge metadata entries (no Blender curve objects) for selection/filtering
    next_curve_patch_id = len(classified_faces)
    for rec_e in reg.records:
        mid_pt = (0.0,0.0,0.0); tan_vec=(1.0,0.0,0.0)
        pts = rec_e.sampled_points
        if pts:
            mid_pt = (pts[len(pts)//2][0]*scale, pts[len(pts)//2][1]*scale, pts[len(pts)//2][2]*scale)
            if len(pts) >= 2:
                dx=(pts[-1][0]-pts[0][0]); dy=(pts[-1][1]-pts[0][1]); dz=(pts[-1][2]-pts[0][2])
                l=math.sqrt(dx*dx+dy*dy+dz*dz)
                if l>1e-9: tan_vec=(dx/l,dy/l,dz/l)
        citem = settings.patches.add()
        citem.patch_id = next_curve_patch_id
        citem.name = f"Edge_{rec_e.eid:03d}_{rec_e.curve_role}"
        citem.patch_type = 'CURVE'
        citem.auto_patch_type = 'CURVE'
        citem.surface_type = rec_e.curve_role
        citem.curve_object = None
        citem.surface_object = None
        citem.visible = True
        citem.adj_patch_ids = json.dumps(rec_e.adj_patch_ids)
        citem.edge_ids = json.dumps([rec_e.eid])
        citem.center = mid_pt
        citem.tangent = tan_vec
        citem.normal = (0.0,0.0,1.0)
        counts["CURVE"] += 1
        next_curve_patch_id += 1

    cache.build_bvh()
    cache.batches_dirty = True

    # Make a lightweight root collection for retopo organization (no NURBS objects)
    stem = os.path.splitext(os.path.basename(filepath))[0] or "CADOrigami"
    root_col = _get_or_create_collection(context.scene.collection, f"CADOrigami_{stem}_Reference")
    settings.nurbs_collection = root_col
    settings.step_filepath = filepath
    settings.step_filename = os.path.basename(filepath)
    if len(settings.patches) > 0:
        settings.active_patch_index = 0

    settings.stat_patch_planar = counts["PLANAR_FACE"]
    settings.stat_patch_curved = counts["CURVED_FACE"]
    settings.stat_patch_fillet = counts["FILLET"] + counts["CHAMFER"]
    settings.stat_patch_curve = counts["CURVE"]

    return {
        "total_surfaces": len(classified_faces),
        "total_curves": len(reg.records),
        "counts": counts,
        "collection_name": root_col.name,
        "edge_summary": reg.summary_dict(),
    }


# Backward-compatible alias
import_step_to_nurbs = import_step_reference


def project_point_ocp(patch_id, world_co, scale_factor=0.001):
    """Exact OCCT projection onto cached face by patch_id."""
    cache = cad_reference.get_cache()
    rec = cache.get_face(patch_id)
    if rec is None or rec.face is None:
        return None
    try:
        from OCP.gp import gp_Pnt, gp_Vec
        from OCP.ShapeAnalysis import ShapeAnalysis_Surface
        from OCP.BRepGProp import BRepGProp_Face
        from OCP.BRepAdaptor import BRepAdaptor_Surface

        # Use surface from face
        sh = _ocp_shorthand()
        geom_surf = sh["surface"](rec.face)
        if geom_surf is None:
            return None
        inv_s = 1.0 / max(1e-9, float(scale_factor))
        p_mm = gp_Pnt(world_co[0] * inv_s, world_co[1] * inv_s, world_co[2] * inv_s)
        sas = ShapeAnalysis_Surface(geom_surf)
        uv = sas.ValueOfUV(p_mm, 1e-4)
        proj = sas.Value(uv)

        pn = gp_Pnt(); vn = gp_Vec()
        BRepGProp_Face(rec.face).Normal(uv.X(), uv.Y(), pn, vn)
        if vn.Magnitude() > 1e-9:
            vn.Normalize(); norm = Vector((float(vn.X()), float(vn.Y()), float(vn.Z())))
        else:
            norm = Vector((0.0, 0.0, 1.0))
        snapped = Vector((float(proj.X()) * scale_factor, float(proj.Y()) * scale_factor, float(proj.Z()) * scale_factor))
        dist_mm = float(p_mm.Distance(proj))
        return snapped, norm, dist_mm
    except Exception:
        return None
