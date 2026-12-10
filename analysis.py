"""
B-Rep Patch Inspection & Normalized Geometric Metadata for CADOrigami.

Separates OpenCASCADE B-Rep inspection from Blender NURBS conversion and
patch-aware quad remeshing. Uses OCCT 7/8 compatibility shims and lazy OCP imports.
"""

import math
from dataclasses import dataclass, field


@dataclass
class PatchDescriptor:
    """Normalized geometric and topological descriptor for a single B-Rep patch."""
    patch_id: int
    category: str                  # 'PLANAR_FACE', 'CURVED_FACE', 'FILLET', 'CHAMFER'
    surface_type: str              # 'Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus', 'BSplineSurface', ...
    radius_mm: float = 0.0         # Cylinder/Sphere radius or Torus minor radius
    major_radius_mm: float = 0.0   # Torus major radius
    area_mm2: float = 0.0
    u_min: float = 0.0
    u_max: float = 1.0
    v_min: float = 0.0
    v_max: float = 1.0
    is_u_periodic: bool = False
    is_v_periodic: bool = False
    has_singularity: bool = False
    has_seam: bool = False
    outer_edge_count: int = 0
    inner_wire_count: int = 0
    feature_size_mm: float = 1.0
    model_diag_mm: float = 100.0
    center_mm: tuple = (0.0, 0.0, 0.0)
    normal: tuple = (0.0, 0.0, 1.0)
    tangent: tuple = (1.0, 0.0, 0.0)
    adj_patch_ids: list = field(default_factory=list)
    edge_ids: list = field(default_factory=list)


def _normalize_v3(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / l, v[1] / l, v[2] / l)


def _fallback_tangent(normal):
    nx, ny, nz = normal
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    tx = ref[1] * nz - ref[2] * ny
    ty = ref[2] * nx - ref[0] * nz
    tz = ref[0] * ny - ref[1] * nx
    return _normalize_v3((tx, ty, tz))


def analyze_ocp_face(
    patch_id,
    face,
    category,
    outer_edge_count=0,
    inner_wire_count=0,
    has_seam=False,
    model_diag_mm=100.0,
):
    """Inspects an OCCT `TopoDS_Face` and returns a `PatchDescriptor`."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp, BRepGProp_Face
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.GeomAbs import (
        GeomAbs_Cylinder,
        GeomAbs_Cone,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.gp import gp_Pnt, gp_Vec

    _to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s
    _degenerated = getattr(BRep_Tool, "Degenerated_s", None) or BRep_Tool.Degenerated

    surf = BRepAdaptor_Surface(face, True)
    stype = surf.GetType()
    stype_name = str(stype).split(".")[-1].replace("GeomAbs_", "")

    rad_mm = 0.0
    maj_rad_mm = 0.0
    if stype == GeomAbs_Cylinder:
        rad_mm = float(surf.Cylinder().Radius())
    elif stype == GeomAbs_Torus:
        rad_mm = float(surf.Torus().MinorRadius())
        maj_rad_mm = float(surf.Torus().MajorRadius())
    elif stype == GeomAbs_Sphere:
        rad_mm = float(surf.Sphere().Radius())
    elif stype == GeomAbs_Cone:
        rad_mm = float(surf.Cone().RefRadius())

    u_min, u_max = float(surf.FirstUParameter()), float(surf.LastUParameter())
    v_min, v_max = float(surf.FirstVParameter()), float(surf.LastVParameter())
    is_u_per = bool(surf.IsUPeriodic())
    is_v_per = bool(surf.IsVPeriodic())

    has_degen = False
    exp_e = TopExp_Explorer(face, TopAbs_EDGE)
    while exp_e.More():
        e = _to_edge(exp_e.Current())
        if _degenerated(e):
            has_degen = True
            break
        exp_e.Next()

    has_singularity = has_degen or (stype in (GeomAbs_Sphere, GeomAbs_Cone))

    area_mm2 = 0.0
    center_mm = (0.0, 0.0, 0.0)
    try:
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area_mm2 = float(props.Mass())
        cm = props.CentreOfMass()
        center_mm = (float(cm.X()), float(cm.Y()), float(cm.Z()))
    except Exception:
        try:
            u_mid = 0.5 * (u_min + u_max)
            v_mid = 0.5 * (v_min + v_max)
            p = surf.Value(u_mid, v_mid)
            center_mm = (float(p.X()), float(p.Y()), float(p.Z()))
        except Exception:
            pass

    normal = (0.0, 0.0, 1.0)
    tangent = (1.0, 0.0, 0.0)
    try:
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)
        p = gp_Pnt()
        d1u = gp_Vec()
        d1v = gp_Vec()
        surf.D1(u_mid, v_mid, p, d1u, d1v)
        if d1u.Magnitude() > 1e-9:
            tangent = _normalize_v3((d1u.X(), d1u.Y(), d1u.Z()))

        pn = gp_Pnt()
        vn = gp_Vec()
        BRepGProp_Face(face).Normal(u_mid, v_mid, pn, vn)
        if vn.Magnitude() > 1e-9:
            vn.Normalize()
            normal = (float(vn.X()), float(vn.Y()), float(vn.Z()))
        elif d1u.Magnitude() > 1e-9 and d1v.Magnitude() > 1e-9:
            cr = d1u.Crossed(d1v)
            if cr.Magnitude() > 1e-9:
                cr.Normalize()
                n_vec = (cr.X(), cr.Y(), cr.Z())
                if face.Orientation() == TopAbs_REVERSED:
                    n_vec = (-n_vec[0], -n_vec[1], -n_vec[2])
                normal = n_vec
    except Exception:
        pass

    if abs(tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2]) > 0.98:
        tangent = _fallback_tangent(normal)

    feat_mm = max(rad_mm, math.sqrt(max(area_mm2, 1e-6)))

    return PatchDescriptor(
        patch_id=patch_id,
        category=category,
        surface_type=stype_name,
        radius_mm=round(rad_mm, 4),
        major_radius_mm=round(maj_rad_mm, 4),
        area_mm2=round(area_mm2, 4),
        u_min=u_min,
        u_max=u_max,
        v_min=v_min,
        v_max=v_max,
        is_u_periodic=is_u_per,
        is_v_periodic=is_v_per,
        has_singularity=has_singularity,
        has_seam=has_seam,
        outer_edge_count=outer_edge_count,
        inner_wire_count=inner_wire_count,
        feature_size_mm=round(feat_mm, 4),
        model_diag_mm=round(model_diag_mm, 4),
        center_mm=center_mm,
        normal=normal,
        tangent=_normalize_v3(tangent),
    )
