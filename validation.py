"""
Hard-Surface Retopology & NURBS Surface Deviation Validation for CADOrigami.

Validates any active/target retopology mesh against the scene's native Blender
NURBS patch surfaces (via `PatchTargetCache`, with optional OCCT fallback):
  - Polygon breakdown: quads, tris, N-gons, quad ratio
  - Pole topology: high-valence poles (valence > max_pole_valence)
  - Manifold integrity: non-manifold edges (> 2 faces), open boundary edges,
    loose edges, degenerate faces
  - Normal consistency against NURBS patch surface normals (flipped normals)
  - 3D quad quality: min/max interior angles, min scaled Jacobian, worst aspect ratio
  - NURBS surface deviation (mm): max & average distance from retopo vertices &
    face centroids to their owning NURBS patch surfaces
  - Structured CSV report export
"""

import csv
import datetime
import math
from dataclasses import dataclass, field
import bmesh
from mathutils import Vector

from . import rf_core


@dataclass
class ValidationReport:
    status: str = "PASS"  # PASS, WARN_TOPOLOGY, WARN_DEVIATION, FAIL_INCOMPLETE, FAIL_INTEGRITY
    verts: int = 0
    edges: int = 0
    faces: int = 0
    quads: int = 0
    tris: int = 0
    ngons: int = 0
    quad_ratio: float = 1.0
    high_valence_poles: int = 0
    non_manifold_edges: int = 0
    open_edges: int = 0
    loose_edges: int = 0
    unbuilt_patches: int = 0
    flipped_normals: int = 0
    degenerate_faces: int = 0
    min_angle_deg: float = 90.0
    max_angle_deg: float = 90.0
    min_scaled_jacobian: float = 1.0
    worst_aspect: float = 1.0
    max_dev_mm: float = 0.0
    avg_dev_mm: float = 0.0
    ngon_face_indices: list = field(default_factory=list)
    tri_face_indices: list = field(default_factory=list)
    high_pole_vert_indices: list = field(default_factory=list)
    non_manifold_edge_indices: list = field(default_factory=list)
    flipped_face_indices: list = field(default_factory=list)
    high_dev_face_indices: list = field(default_factory=list)


def _quad_quality(verts_co):
    """Returns `(min_angle_deg, max_angle_deg, min_scaled_jacobian, aspect)` for a 4-vert face."""
    n = len(verts_co)
    if n < 3:
        return 0.0, 0.0, -1.0, 999.0

    edge_lens = []
    angles = []
    for i in range(n):
        p_prev = verts_co[(i - 1) % n]
        p_cur = verts_co[i]
        p_next = verts_co[(i + 1) % n]
        e1 = p_prev - p_cur
        e2 = p_next - p_cur
        l1 = e1.length
        l2 = e2.length
        edge_lens.append((p_next - p_cur).length)
        if l1 < 1e-9 or l2 < 1e-9:
            angles.append(0.0)
        else:
            dot = max(-1.0, min(1.0, (e1 / l1).dot(e2 / l2)))
            angles.append(math.degrees(math.acos(dot)))

    min_e = min(edge_lens) if edge_lens else 0.0
    max_e = max(edge_lens) if edge_lens else 0.0
    aspect = (max_e / min_e) if min_e > 1e-9 else 999.0

    # 3D Scaled Jacobian at each corner for quads
    min_sj = 1.0
    if n == 4:
        face_n = Vector((0.0, 0.0, 0.0))
        for i in range(4):
            e1 = verts_co[(i + 1) % 4] - verts_co[i]
            e2 = verts_co[(i - 1) % 4] - verts_co[i]
            face_n += e1.cross(e2)
        if face_n.length > 1e-12:
            face_n.normalize()
            for i in range(4):
                e_next = verts_co[(i + 1) % 4] - verts_co[i]
                e_prev = verts_co[(i - 1) % 4] - verts_co[i]
                ln = e_next.length
                lp = e_prev.length
                if ln < 1e-9 or lp < 1e-9:
                    min_sj = min(min_sj, 0.0)
                else:
                    sj = (e_next / ln).cross(e_prev / lp).dot(face_n)
                    min_sj = min(min_sj, sj)

    return min(angles), max(angles), min_sj, aspect


def validate_retopo_mesh(context, obj, settings, target_cache=None):
    """
    Runs comprehensive hard-surface topology & NURBS surface deviation checks
    on `obj` and returns a `ValidationReport`.
    """
    if obj is None or obj.type != 'MESH' or obj.data is None:
        raise RuntimeError("No valid retopology mesh object selected.")

    if target_cache is None:
        target_cache = rf_core.PatchTargetCache()
        target_cache.build_from_scene(context, visible_only=False)

    bm = bmesh.new()
    if context.mode == 'EDIT_MESH' and context.active_object == obj:
        bm_src = bmesh.from_edit_mesh(obj.data)
        bm = bm_src.copy()
    else:
        bm.from_mesh(obj.data)

    try:
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
        mw = obj.matrix_world
        nmat = mw.inverted_safe().transposed().to_3x3()
        scale_mm = 1.0 / max(1e-9, float(settings.scale_factor))
        dev_tol_mm = float(settings.validation_dev_tol_mm)
        max_pole = int(settings.flow_max_pole_valence)

        rep = ValidationReport(
            verts=len(bm.verts),
            edges=len(bm.edges),
            faces=len(bm.faces),
        )

        # Edge checks
        for e in bm.edges:
            lf = len(e.link_faces)
            if lf == 0:
                rep.loose_edges += 1
            elif lf == 1:
                rep.open_edges += 1
            elif lf > 2:
                rep.non_manifold_edges += 1
                rep.non_manifold_edge_indices.append(e.index)

        # Pole checks
        for v in bm.verts:
            if len(v.link_edges) > max_pole:
                rep.high_valence_poles += 1
                rep.high_pole_vert_indices.append(v.index)

        # Face topology, quality, normals, and NURBS deviation
        devs_mm = []
        min_ang = 180.0
        max_ang = 0.0
        min_sj = 1.0
        worst_asp = 1.0
        has_targets = len(target_cache.patch_ids) > 0

        for f in bm.faces:
            nv = len(f.verts)
            if nv == 4:
                rep.quads += 1
            elif nv == 3:
                rep.tris += 1
                rep.tri_face_indices.append(f.index)
            elif nv > 4:
                rep.ngons += 1
                rep.ngon_face_indices.append(f.index)

            if f.calc_area() <= 1e-12:
                rep.degenerate_faces += 1

            pts_w = [mw @ v.co for v in f.verts]
            a0, a1, sj, asp = _quad_quality(pts_w)
            min_ang = min(min_ang, a0)
            max_ang = max(max_ang, a1)
            min_sj = min(min_sj, sj)
            worst_asp = max(worst_asp, asp)

            if has_targets:
                pid = f[patch_layer] if (patch_layer is not None and f[patch_layer] >= 0) else None
                f_cent = mw @ f.calc_center_median()
                f_norm = (nmat @ f.normal).normalized()
                max_f_dev_mm = 0.0
                res_c = target_cache.project_point(f_cent, patch_id=pid)
                if res_c is not None:
                    _loc, surf_n, dist, _mpid = res_c
                    d_mm = dist * scale_mm
                    devs_mm.append(d_mm)
                    max_f_dev_mm = max(max_f_dev_mm, d_mm)
                    if f_norm.dot(surf_n) < -0.1:
                        rep.flipped_normals += 1
                        rep.flipped_face_indices.append(f.index)

                for pw in pts_w:
                    res_v = target_cache.project_point(pw, patch_id=pid)
                    if res_v is not None:
                        d_mm = res_v[2] * scale_mm
                        devs_mm.append(d_mm)
                        max_f_dev_mm = max(max_f_dev_mm, d_mm)

                if max_f_dev_mm > dev_tol_mm:
                    rep.high_dev_face_indices.append(f.index)

        rep.quad_ratio = (rep.quads / rep.faces) if rep.faces > 0 else 1.0
        rep.min_angle_deg = round(min_ang if rep.faces > 0 else 90.0, 2)
        rep.max_angle_deg = round(max_ang if rep.faces > 0 else 90.0, 2)
        rep.min_scaled_jacobian = round(min_sj if rep.faces > 0 else 1.0, 4)
        rep.worst_aspect = round(worst_asp if rep.faces > 0 else 1.0, 3)

        if devs_mm:
            rep.max_dev_mm = round(max(devs_mm), 4)
            rep.avg_dev_mm = round(sum(devs_mm) / len(devs_mm), 4)

        # A patch whose last remesh committed no geometry (FAILED or REJECTED)
        # is an unresolved hole. Count it here so the status ladder can
        # reconcile mesh truth (open edges) with remesh truth (per-patch rows).
        # CURVE rows are edge metadata, not surfaces, and carry a default
        # REJECTED status.
        rep.unbuilt_patches = sum(
            1 for p in settings.patches
            if p.patch_type != 'CURVE' and p.resolve_status in ('FAILED', 'REJECTED')
        )

        if rep.non_manifold_edges > 0 or rep.degenerate_faces > 0 or rep.flipped_normals > 0:
            rep.status = "FAIL_INTEGRITY"
        elif rep.unbuilt_patches > 0 and rep.open_edges > 0:
            # Conjunction: an unbuilt patch alone may be a legitimate surface
            # workflow (intentional open boundary), and an open edge alone may
            # be a hole validation did not cause. Together they mean a patch
            # failed to build and the mesh shows the hole it left.
            rep.status = "FAIL_INCOMPLETE"
        elif rep.max_dev_mm > dev_tol_mm:
            rep.status = "WARN_DEVIATION"
        elif rep.ngons > 0 or rep.high_valence_poles > 0 or rep.tris > 0:
            rep.status = "WARN_TOPOLOGY"
        else:
            rep.status = "PASS"

        return rep
    finally:
        bm.free()


def store_report_on_settings(settings, rep):
    settings.stat_verts = rep.verts
    settings.stat_quads = rep.quads
    settings.stat_tris = rep.tris
    settings.stat_ngons = rep.ngons
    settings.stat_high_poles = rep.high_valence_poles
    settings.stat_non_manifold = rep.non_manifold_edges
    settings.stat_open_edges = rep.open_edges
    settings.stat_resolve_unbuilt = rep.unbuilt_patches
    settings.stat_flipped_normals = rep.flipped_normals
    settings.stat_max_dev_mm = rep.max_dev_mm
    settings.stat_avg_dev_mm = rep.avg_dev_mm
    settings.stat_status = rep.status


def write_validation_csv(out_path, settings, rep):
    """Exports validation summary & patch breakdown to a CSV file."""
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["# CADOrigami Validation Report"])
        w.writerow(["timestamp", datetime.datetime.now().isoformat(timespec="seconds")])
        w.writerow(["step_file", settings.step_filepath])
        w.writerow([])
        w.writerow(["# Summary"])
        for k in (
            "status", "verts", "edges", "faces", "quads", "tris", "ngons",
            "quad_ratio", "high_valence_poles", "non_manifold_edges",
            "open_edges", "loose_edges", "flipped_normals", "degenerate_faces",
            "min_angle_deg", "max_angle_deg", "min_scaled_jacobian",
            "worst_aspect", "max_dev_mm", "avg_dev_mm",
        ):
            w.writerow([k, getattr(rep, k)])
        # Read-only: derived from the last remesh pass, not recomputed here.
        w.writerow(["resolve_unbuilt_patches", rep.unbuilt_patches])
        w.writerow([])
        w.writerow(["# Patches"])
        w.writerow([
            "patch_id", "name", "patch_type", "auto_type", "surface_type",
            "radius_mm", "area_mm2", "visible", "resolve_status",
            "resolve_strategy", "resolve_score", "resolve_reason",
        ])
        for p in settings.patches:
            w.writerow([
                p.patch_id,
                p.name,
                p.patch_type,
                p.auto_patch_type,
                p.surface_type,
                round(p.radius_mm, 4),
                round(p.area_mm2, 4),
                p.visible,
                p.resolve_status,
                p.resolve_strategy,
                round(p.resolve_score, 4),
                p.resolve_reason,
            ])
    return out_path
