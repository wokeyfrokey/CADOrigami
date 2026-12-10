"""
Patch-Aware Quad Remesher for CADOrigami.

Generates clean hard-surface quad meshes constrained to classified NURBS patches
and boundary curves:
  - Resolves target patches from explicit selection, curve adjacency, or all visible patches.
  - Respects fillet segment resolution (and per-patch overrides) across fillet/chamfer arcs.
  - Uses `topology.py` for planar multi-edge and holed patches.
  - Builds boundary-matched Coons/UV quad grids on curved & fillet patches.
  - Snaps interior vertices onto the underlying CAD surfaces via `PatchTargetCache`
    (with optional exact OCCT projection when cached), welds shared borders,
    tags `cad_origami_patch_id` / `cad_origami_patch_type` face layers, and assigns
    semantic materials.
"""

import json
import math
import os
import bpy
import bmesh
from mathutils import Vector

from . import rf_core
from . import topology
from . import cad_step
from . import diagnostics


PATCH_TYPE_TO_INT = {
    'PLANAR_FACE': 0,
    'CURVED_FACE': 1,
    'FILLET': 2,
    'CHAMFER': 3,
    'CURVE': 4,
}

INT_TO_PATCH_TYPE = {v: k for k, v in PATCH_TYPE_TO_INT.items()}

# Coordinate contract (M1, load-bearing for M2):
# Mesh vertices are authored in CAD-world coordinates and written into local
# `vert.co`; `retopo_obj.matrix_world` is a display offset applied on top.
# Remesh is therefore placement-stable: it regenerates at CAD coordinates, so a
# moved object stays moved. Do NOT "bake" the object transform on entry -- the
# next remesh would regenerate at CAD coordinates with an identity matrix and
# jump the geometry by -T, and the undo session snapshots the bmesh, not the
# object matrix. The two sites that measure the mesh against the CAD reference
# (the normal-fix tail and _recount_patch_diags) convert local -> world instead.


def get_or_create_semantic_materials(settings):
    """Returns 4 semantic materials `[Planar, Curved, Fillet, Chamfer]`."""
    specs = [
        ("CADOrigami_Mat_Planar", tuple(settings.color_planar)),
        ("CADOrigami_Mat_Curved", tuple(settings.color_curved)),
        ("CADOrigami_Mat_Fillet", tuple(settings.color_fillet)),
        ("CADOrigami_Mat_Chamfer", (0.95, 0.65, 0.20, 1.0)),
    ]
    mats = []
    for name, rgba in specs:
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name=name)
            mat.use_nodes = True
        mat.diffuse_color = (rgba[0], rgba[1], rgba[2], 1.0)
        if mat.use_nodes and mat.node_tree:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
                bsdf.inputs["Roughness"].default_value = 0.42
        mats.append(mat)
    return mats


def _build_curve_lookup(settings):
    """Maps `edge_id -> CADOrigamiPatchItem` for curve/edge items."""
    by_eid = {}
    for item in settings.patches:
        if item.patch_type != 'CURVE':
            continue
        try:
            eids = json.loads(item.edge_ids)
        except Exception:
            eids = []
        for eid in eids:
            by_eid[int(eid)] = item
    return by_eid


def _sample_curve_object_points(curve_obj, n_segs, depsgraph):
    """Samples `n_segs + 1` points along a Blender NURBS curve object in world space."""
    if curve_obj is None or curve_obj.type != 'CURVE':
        return []

    eval_obj = curve_obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    if me is None:
        return []

    try:
        if len(me.vertices) < 2:
            return []
        mw = curve_obj.matrix_world
        raw = [mw @ v.co for v in me.vertices]
        is_closed = bool(curve_obj.data.splines and curve_obj.data.splines[0].use_cyclic_u)
        if is_closed and len(raw) >= 3:
            raw.append(raw[0].copy())

        # Arc-length resample to `n_segs + 1` points
        cum = [0.0]
        for i in range(1, len(raw)):
            cum.append(cum[-1] + (raw[i] - raw[i - 1]).length)
        total_len = cum[-1]
        if total_len < 1e-9:
            return [raw[0].copy() for _ in range(n_segs + 1)]

        out = []
        j = 0
        for k in range(n_segs + 1):
            target = total_len * (k / max(1, n_segs))
            while j + 1 < len(cum) - 1 and cum[j + 1] < target:
                j += 1
            seg_len = cum[j + 1] - cum[j]
            t = (target - cum[j]) / seg_len if seg_len > 1e-12 else 0.0
            out.append(raw[j].lerp(raw[j + 1], max(0.0, min(1.0, t))))
        return out
    finally:
        eval_obj.to_mesh_clear()


def _curve_is_curved_obj(curve_obj, depsgraph):
    if curve_obj is None or curve_obj.type != 'CURVE':
        return False
    pts = _sample_curve_object_points(curve_obj, 8, depsgraph)
    if len(pts) < 3:
        return False
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    clen = chord.length
    if clen < 1e-7:
        return True  # Closed loop
    cdir = chord / clen
    max_dev = 0.0
    for p in pts[1:-1]:
        v = p - p0
        perp = v - cdir * v.dot(cdir)
        max_dev = max(max_dev, perp.length)
    return max_dev > max(1e-5, clen * 0.01)


def _sample_curve_item_points(curve_item, n_segs, depsgraph):
    """Sample curve points from CAD reference cache (preferred) or legacy curve object."""
    try:
        from . import cad_reference
        cache = cad_reference.get_cache()
        eids = json.loads(curve_item.edge_ids) if getattr(curve_item, 'edge_ids', '[]') else []
        if eids:
            ed = cache.edges.get(int(eids[0]))
            if ed and ed.points and len(ed.points) >= 2:
                raw = [Vector(p) for p in ed.points]
                cum=[0.0]
                for i in range(1,len(raw)): cum.append(cum[-1]+(raw[i]-raw[i-1]).length)
                total=cum[-1]
                if total < 1e-9:
                    return [raw[0].copy() for _ in range(n_segs+1)]
                out=[]; j=0
                for k in range(n_segs+1):
                    target=total*(k/max(1,n_segs))
                    while j+1 < len(cum)-1 and cum[j+1] < target: j+=1
                    seg=cum[j+1]-cum[j]; t=(target-cum[j])/seg if seg>1e-12 else 0.0
                    out.append(raw[j].lerp(raw[j+1], max(0.0,min(1.0,t))))
                return out
    except Exception:
        pass
    obj = getattr(curve_item, 'curve_object', None)
    if obj is not None and getattr(obj, 'type', '') == 'CURVE':
        return _sample_curve_object_points(obj, n_segs, depsgraph)
    c = Vector(getattr(curve_item, 'center', (0,0,0)))
    t = Vector(getattr(curve_item, 'tangent', (1,0,0)))
    if t.length < 1e-9: t = Vector((1,0,0))
    t.normalize(); l=0.001
    return [c - t*l + (t*l*2.0)*(i/max(1,n_segs)) for i in range(n_segs+1)]


def _curve_points_for_item(curve_item, depsgraph, n=8):
    # Prefer CAD reference cache
    try:
        from . import cad_reference
        cache = cad_reference.get_cache()
        eids = json.loads(curve_item.edge_ids) if getattr(curve_item,'edge_ids','[]') else []
        if eids:
            ed = cache.edges.get(int(eids[0]))
            if ed and len(ed.points) >= 2:
                pts = [Vector(p) for p in ed.points]
                # downsample
                if len(pts) > n+1:
                    step = max(1, (len(pts)-1)//n)
                    pts = pts[::step]
                    if pts[-1] != Vector(ed.points[-1]):
                        pts.append(Vector(ed.points[-1]))
                return pts
    except Exception:
        pass
    obj = getattr(curve_item,'curve_object',None)
    if obj is not None and getattr(obj,'type','') == 'CURVE':
        return _sample_curve_object_points(obj, n, depsgraph)
    return []


def _curve_is_curved(curve_item_or_obj, depsgraph):
    # Accept item or object
    if hasattr(curve_item_or_obj, 'curve_object') or hasattr(curve_item_or_obj, 'edge_ids'):
        pts = _curve_points_for_item(curve_item_or_obj, depsgraph, 8)
    else:
        pts = _sample_curve_object_points(curve_item_or_obj, 8, depsgraph)
    if len(pts) < 3:
        return False
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    clen = chord.length
    if clen < 1e-7:
        return True
    cdir = chord / clen
    max_dev = 0.0
    for p in pts[1:-1]:
        v = p - p0
        perp = v - cdir * v.dot(cdir)
        max_dev = max(max_dev, perp.length)
    return max_dev > max(1e-5, clen * 0.01)


def _desired_edge_segments(curve_item, owner_patch, settings, depsgraph):
    """Computes synchronized segment count for a boundary curve."""
    c_obj = getattr(curve_item,'curve_object',None)
    has_ref = False
    try:
        eids = json.loads(curve_item.edge_ids) if getattr(curve_item,'edge_ids','[]') else []
        has_ref = bool(eids)
    except Exception:
        pass
    if c_obj is None and not has_ref:
        return max(1, settings.quad_density)

    role = curve_item.surface_type
    if role == 'FILLET_TANGENT_CURVE':
        if not _curve_is_curved(curve_item, depsgraph):
            return max(1, settings.quad_density)
        return max(4, int(settings.curve_segments // 4))

    # Check if this curve spans a fillet/chamfer arc
    if owner_patch.patch_type in ('FILLET', 'CHAMFER') and _curve_is_curved(curve_item, depsgraph):
        base_f = owner_patch.fillet_segments_override if owner_patch.fillet_segments_override > 0 else settings.fillet_segments
        return max(1, int(base_f))

    if _curve_is_curved(curve_item, depsgraph):
        n_default = int(getattr(c_obj,'get',lambda k,d=None:d)("cad_origami_n_segs", settings.curve_segments // 2) if c_obj is not None else settings.curve_segments//2)
        return max(4, min(settings.curve_segments, max(n_default, settings.quad_density)))

    return max(1, int(settings.quad_density))


def _chain_edge_polylines(edge_polys, tol=1e-4):
    """Chains unordered edge polylines into closed loops of `[(pts, is_curved), ...]`."""
    remaining = list(edge_polys)
    loops = []

    while remaining:
        pts0, curved0 = remaining.pop(0)
        if len(pts0) < 2:
            continue
        chain = [(pts0, curved0)]
        start_pt = pts0[0]
        end_pt = pts0[-1]

        changed = True
        while changed and (end_pt - start_pt).length > tol:
            changed = False
            best_idx = -1
            best_rev = False
            best_dist = tol * 5.0
            for idx, (pts, _c) in enumerate(remaining):
                if len(pts) < 2:
                    continue
                d_fwd = (pts[0] - end_pt).length
                d_rev = (pts[-1] - end_pt).length
                if d_fwd < best_dist:
                    best_dist = d_fwd
                    best_idx = idx
                    best_rev = False
                if d_rev < best_dist:
                    best_dist = d_rev
                    best_idx = idx
                    best_rev = True
            if best_idx >= 0:
                pts_next, curved_next = remaining.pop(best_idx)
                if best_rev:
                    pts_next = list(reversed(pts_next))
                chain.append((pts_next, curved_next))
                end_pt = pts_next[-1]
                changed = True

        loops.append(chain)
    return loops


def _chain_is_closed(chain, tol=1e-4):
    """True when a chained polyline returns to its start within `tol`."""
    if not chain:
        return False
    first = chain[0][0]
    last = chain[-1][0]
    if len(first) < 2 or len(last) < 2:
        return False
    return (Vector(first[0]) - Vector(last[-1])).length <= tol


def _patch_rejects_fallback(loops, patch_type, tol=1e-4):
    """True when no lower-priority route can fill this patch without a hole.

    Only the planar route understands holes (multiple closed chains). A planar
    patch with more than one chain, or with an open chain, must be rejected
    rather than filled by the NURBS UV grid, which would cover the hole.
    Curved/fillet patches never carry hole information, so their UV grid stays
    a valid primary route.
    """
    if not loops or patch_type != 'PLANAR_FACE':
        return False
    if len(loops) != 1:
        return True
    return not _chain_is_closed(loops[0], tol)


def _planar_topology_rejection(loops, patch_item, tol=1e-4):
    """Returns a reason string when a planar patch's loops are unusable.

    Checks (a) every chain is closed and (b) every non-outer chain lies inside
    the outer chain. Returns None when the patch can be built.
    """
    if not loops or patch_item.patch_type != 'PLANAR_FACE':
        return None
    for chain in loops:
        if not _chain_is_closed(chain, tol):
            return "open boundary chain; refusing to build an open patch"
    if len(loops) == 1:
        return None

    origin = Vector(patch_item.center)
    u_axis, v_axis, _n = _make_patch_frame(patch_item.normal, patch_item.tangent)

    def to_2d(p):
        d = Vector(p) - origin
        return (d.dot(u_axis), d.dot(v_axis))

    loops_2d = []
    for chain in loops:
        pts3 = []
        for seg_pts, _curved in chain:
            pts3.extend(seg_pts[:-1])
        if len(pts3) < 3:
            return "boundary chain has fewer than three points"
        loops_2d.append([to_2d(p) for p in pts3])

    areas = [abs(topology.signed_area_2d(p)) for p in loops_2d]
    outer_i = max(range(len(areas)), key=lambda i: areas[i])
    outer = loops_2d[outer_i]
    for i, pts in enumerate(loops_2d):
        if i == outer_i:
            continue
        if not all(topology.point_in_polygon_2d(p, outer) for p in pts):
            return "inner boundary loop lies outside the outer boundary"
    return None


def _make_patch_frame(normal_vec, tangent_vec):
    n = Vector(normal_vec)
    if n.length < 1e-6:
        n = Vector((0.0, 0.0, 1.0))
    n.normalize()
    t = Vector(tangent_vec)
    t = t - n * t.dot(n)
    if t.length < 1e-6:
        ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        t = ref.cross(n)
    t.normalize()
    b = n.cross(t).normalized()
    return t, b, n


def _project_pt_to_patch(patch_id, co_world, target_cache, strength, scale_factor):
    if strength <= 1e-4:
        return Vector(co_world)
    res_ocp = cad_step.project_point_ocp(patch_id, co_world, scale_factor=scale_factor)
    if res_ocp is not None:
        snapped = res_ocp[0]
        return Vector(co_world).lerp(snapped, strength)
    if target_cache is not None:
        snapped, _norm, _dist = target_cache.sample_patch_surface(patch_id, co_world, strength=strength)
        return snapped
    return Vector(co_world)


def _remesh_planar_patch(bm, patch_item, loops, target_cache, settings, patch_layer, ptype_layer, mat_idx):
    """Builds clean quad topology for a `PLANAR_FACE` using `topology.py`."""
    if not loops:
        return 0

    origin = Vector(patch_item.center)
    u_axis, v_axis, n_axis = _make_patch_frame(patch_item.normal, patch_item.tangent)

    def to_2d(p):
        d = p - origin
        return (d.dot(u_axis), d.dot(v_axis))

    def to_3d(xy):
        return origin + u_axis * xy[0] + v_axis * xy[1]

    # Convert chained loops into vertex sequences (outer loop = largest area)
    loop_verts_3d = []
    loop_areas = []
    for chain in loops:
        pts3 = []
        for seg_pts, _curved in chain:
            pts3.extend(seg_pts[:-1])
        if len(pts3) < 3:
            continue
        pts2 = [to_2d(p) for p in pts3]
        area = abs(topology.signed_area_2d(pts2))
        loop_verts_3d.append((pts3, pts2, chain))
        loop_areas.append(area)

    if not loop_verts_3d:
        return 0

    outer_idx = max(range(len(loop_areas)), key=lambda i: loop_areas[i])
    outer_pts3, outer_pts2, _outer_chain = loop_verts_3d[outer_idx]

    # Ensure outer loop is CCW in 2D
    if topology.signed_area_2d(outer_pts2) < 0.0:
        outer_pts3 = list(reversed(outer_pts3))
        outer_pts2 = list(reversed(outer_pts2))

    # Ensure even perimeter count if odd (by splitting longest edge once)
    if len(outer_pts3) % 2 == 1 and len(outer_pts3) >= 3:
        best_i = max(range(len(outer_pts3)), key=lambda i: (outer_pts3[(i + 1) % len(outer_pts3)] - outer_pts3[i]).length)
        nxt = (best_i + 1) % len(outer_pts3)
        mid3 = outer_pts3[best_i].lerp(outer_pts3[nxt], 0.5)
        outer_pts3.insert(best_i + 1, mid3)
        outer_pts2.insert(best_i + 1, to_2d(mid3))

    inner_loops_3d = []
    inner_loops_2d = []
    for i, (pts3, pts2, _c) in enumerate(loop_verts_3d):
        if i == outer_idx:
            continue
        if topology.signed_area_2d(pts2) > 0.0:
            pts3 = list(reversed(pts3))
            pts2 = list(reversed(pts2))
        if len(pts3) % 2 == 1 and len(pts3) >= 3:
            mid3 = pts3[0].lerp(pts3[1], 0.5)
            pts3.insert(1, mid3)
            pts2.insert(1, to_2d(mid3))
        inner_loops_3d.append(pts3)
        inner_loops_2d.append(pts2)

    # Run topology.select_and_build_planar_topology in mm-normalized 2D coords
    inv_scale = 1.0 / max(1e-9, float(settings.scale_factor))
    outer_mm = [(p[0] * inv_scale, p[1] * inv_scale) for p in outer_pts2]
    holes_mm = [[(p[0] * inv_scale, p[1] * inv_scale) for p in hl] for hl in inner_loops_2d]

    faces_created = 0
    plan = topology.select_and_build_planar_topology(
        outer_mm,
        holes_mm,
        collar_width=2.0 if settings.hole_collar else 0.0,
        collar_rings=1,
        enable_stepdown=True,
        relax_iters=int(settings.relax_iterations),
    )
    patch2d = plan.patch if plan is not None else None
    if patch2d is None or not patch2d.faces:
        raise RuntimeError(
            "planar topology planner produced no faces for patch %s"
            % patch_item.patch_id
        )

    # Projection-integrity bound: the planner's interior grid points are
    # projected onto the CAD patch. If a projection moves farther than 5% of
    # the patch diagonal, the projection is not a local snap and building it
    # would distort the patch. Raise so _attempt_route rolls back; the dispatch
    # can still fall back to a UV grid for a hole-free patch, or reject a holed
    # one (where a UV fill would cover the hole).
    xs = [p[0] for p in outer_pts2]
    ys = [p[1] for p in outer_pts2]
    patch_diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    max_proj_drift = 0.05 * patch_diag

    outer_bm = [bm.verts.new(p) for p in outer_pts3]
    inner_bm = [[bm.verts.new(p) for p in il3] for il3 in inner_loops_3d]
    all_bm = list(outer_bm)
    for ilb in inner_bm:
        all_bm.extend(ilb)

    n_boundary = len(all_bm)
    for idx in range(n_boundary, len(patch2d.points)):
        px, py = patch2d.points[idx]
        p2_m = (px * settings.scale_factor, py * settings.scale_factor)
        base3 = to_3d(p2_m)
        p3 = _project_pt_to_patch(
            patch_item.patch_id,
            base3,
            target_cache,
            settings.surface_snap_strength,
            settings.scale_factor,
        )
        drift = (p3 - base3).length
        if max_proj_drift > 0.0 and drift > max_proj_drift:
            raise RuntimeError(
                "projection integrity: interior point moved %.5f > %.5f "
                "(5%% of patch diagonal)" % (drift, max_proj_drift)
            )
        all_bm.append(bm.verts.new(p3))

    for poly_indices in patch2d.faces:
        fverts = [all_bm[vi] for vi in poly_indices if 0 <= vi < len(all_bm)]
        if len(fverts) < 3 or len(set(fverts)) != len(fverts):
            continue
        try:
            f = bm.faces.new(fverts)
            f[patch_layer] = patch_item.patch_id
            f[ptype_layer] = PATCH_TYPE_TO_INT.get(patch_item.patch_type, 0)
            f.material_index = mat_idx
            faces_created += 1
        except ValueError:
            # A duplicate/invalid face is skipped, not silently substituted
            # with a boundary n-gon. The old single-face fallback discarded
            # inner loops and could fill a hole; it is gone.
            continue

    return faces_created


def _coons_point(u, v, c_u0, c_u1, c_0v, c_1v):
    """Evaluates a bilinear Coons patch from 4 boundary curves parameterized on [0, 1]."""
    def eval_curve(pts, t):
        if not pts:
            return Vector((0.0, 0.0, 0.0))
        if len(pts) == 1:
            return pts[0]
        ft = max(0.0, min(1.0, t)) * (len(pts) - 1)
        i0 = int(math.floor(ft))
        i1 = min(len(pts) - 1, i0 + 1)
        frac = ft - i0
        return pts[i0].lerp(pts[i1], frac)

    p00 = c_u0[0]
    p10 = c_u0[-1]
    p01 = c_u1[0]
    p11 = c_u1[-1]

    lu = eval_curve(c_u0, u) * (1.0 - v) + eval_curve(c_u1, u) * v
    lv = eval_curve(c_0v, v) * (1.0 - u) + eval_curve(c_1v, v) * u
    bilin = (
        p00 * (1.0 - u) * (1.0 - v)
        + p10 * u * (1.0 - v)
        + p01 * (1.0 - u) * v
        + p11 * u * v
    )
    return lu + lv - bilin


def _remesh_4edge_coons_patch(bm, patch_item, chain, target_cache, settings, patch_layer, ptype_layer, mat_idx):
    """Builds a structured quad grid across a 4-edge curved/fillet/chamfer patch."""
    if len(chain) != 4:
        return 0

    e0, e1, e2, e3 = [seg[0] for seg in chain]
    # Orient opposite edges consistently:
    # u0 = e0 (0->1), v1 = e1 (0->1), u1 = reversed(e2) (0->1), v0 = reversed(e3) (0->1)
    c_u0 = list(e0)
    c_1v = list(e1)
    c_u1 = list(reversed(e2))
    c_0v = list(reversed(e3))

    def resample(pts, count):
        if len(pts) - 1 == count:
            return pts
        out = []
        for k in range(count + 1):
            ft = (k / max(1, count)) * (len(pts) - 1)
            i0 = int(math.floor(ft))
            i1 = min(len(pts) - 1, i0 + 1)
            out.append(pts[i0].lerp(pts[i1], ft - i0))
        return out

    nu = max(len(c_u0) - 1, len(c_u1) - 1, 1)
    nv = max(len(c_0v) - 1, len(c_1v) - 1, 1)

    c_u0 = resample(c_u0, nu)
    c_u1 = resample(c_u1, nu)
    c_0v = resample(c_0v, nv)
    c_1v = resample(c_1v, nv)

    grid = []
    for iu in range(nu + 1):
        u = iu / nu
        row = []
        for iv in range(nv + 1):
            v = iv / nv
            if iv == 0:
                co = c_u0[iu]
            elif iv == nv:
                co = c_u1[iu]
            elif iu == 0:
                co = c_0v[iv]
            elif iu == nu:
                co = c_1v[iv]
            else:
                co = _coons_point(u, v, c_u0, c_u1, c_0v, c_1v)
                co = _project_pt_to_patch(
                    patch_item.patch_id,
                    co,
                    target_cache,
                    settings.surface_snap_strength,
                    settings.scale_factor,
                )
            row.append(bm.verts.new(co))
        grid.append(row)

    faces_created = 0
    for iu in range(nu):
        for iv in range(nv):
            v00 = grid[iu][iv]
            v10 = grid[iu + 1][iv]
            v11 = grid[iu + 1][iv + 1]
            v01 = grid[iu][iv + 1]
            verts = [v00, v10, v11, v01]
            if len(set(verts)) < 3:
                continue
            # Collapse degenerate pole triangles cleanly if endpoints meet
            uniq = []
            for v in verts:
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) < 3:
                continue
            try:
                f = bm.faces.new(uniq)
                f[patch_layer] = patch_item.patch_id
                f[ptype_layer] = PATCH_TYPE_TO_INT.get(patch_item.patch_type, 1)
                f.material_index = mat_idx
                faces_created += 1
            except ValueError:
                pass
    return faces_created


def _remesh_nurbs_uv_grid(bm, patch_item, target_cache, settings, depsgraph, patch_layer, ptype_layer, mat_idx):
    """Fallback remesher: sample CAD BRep face UV grid (preferred) or legacy NURBS object."""
    # CAD reference path (no Blender NURBS objects)
    try:
        from . import cad_reference
        cache = cad_reference.get_cache()
        rec = cache.get_face(int(patch_item.patch_id))
    except Exception:
        rec = None
    if rec is not None and getattr(rec, 'face', None) is not None:
        try:
            from OCP.BRepAdaptor import BRepAdaptor_Surface
            adaptor = BRepAdaptor_Surface(rec.face, True)
            u0, u1 = float(adaptor.FirstUParameter()), float(adaptor.LastUParameter())
            v0, v1 = float(adaptor.FirstVParameter()), float(adaptor.LastVParameter())
            nu = max(2, int(settings.quad_density))
            nv = max(2, int(settings.quad_density))
            if patch_item.patch_type in ('FILLET', 'CHAMFER'):
                f_segs = patch_item.fillet_segments_override if patch_item.fillet_segments_override > 0 else settings.fillet_segments
                nu = max(2, int(max(f_segs, 2)))
                nv = max(2, int(max(settings.quad_density, 2)))
            scale = float(getattr(settings, 'scale_factor', 0.001))
            grid = []
            for iu in range(nu + 1):
                u = u0 + (u1 - u0) * (iu / nu)
                row = []
                for iv in range(nv + 1):
                    v = v0 + (v1 - v0) * (iv / nv)
                    p = adaptor.Value(u, v)
                    co = (float(p.X()) * scale, float(p.Y()) * scale, float(p.Z()) * scale)
                    row.append(bm.verts.new(co))
                grid.append(row)
            faces_created = 0
            for iu in range(nu):
                for iv in range(nv):
                    verts = [grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]]
                    try:
                        f = bm.faces.new(verts)
                        f[patch_layer] = patch_item.patch_id
                        f[ptype_layer] = PATCH_TYPE_TO_INT.get(patch_item.patch_type, 1)
                        f.material_index = mat_idx
                        faces_created += 1
                    except ValueError:
                        pass
            return faces_created
        except Exception:
            pass

    # Legacy NURBS object fallback
    surf_obj = getattr(patch_item, 'surface_object', None)
    if surf_obj is None or getattr(surf_obj, 'type', '') != 'SURFACE' or not getattr(surf_obj.data, 'splines', None):
        return 0
    eval_obj = surf_obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    if me is None:
        return 0
    try:
        if len(me.vertices) == 0 or len(me.polygons) == 0:
            return 0
        mw = surf_obj.matrix_world
        vert_map = [bm.verts.new(mw @ v.co) for v in me.vertices]
        faces_created = 0
        for p in me.polygons:
            fverts = [vert_map[vi] for vi in p.vertices]
            if len(fverts) < 3:
                continue
            try:
                f = bm.faces.new(fverts)
                f[patch_layer] = patch_item.patch_id
                f[ptype_layer] = PATCH_TYPE_TO_INT.get(patch_item.patch_type, 1)
                f.material_index = mat_idx
                faces_created += 1
            except ValueError:
                pass
        return faces_created
    finally:
        eval_obj.to_mesh_clear()


def resolve_target_patches(context, settings, scope='ALL_VISIBLE'):
    """Resolves the list of surface `CADOrigamiPatchItem`s to remesh."""
    surf_patches = [p for p in settings.patches if p.patch_type != 'CURVE']
    if not surf_patches:
        return []

    by_id = {p.patch_id: p for p in surf_patches}

    if scope == 'ALL_VISIBLE':
        return [p for p in surf_patches if p.visible]

    selected_ids = set()
    if scope == 'FROM_CURVE':
        # Check selected curve items and selected curve objects in viewport
        for item in settings.patches:
            if item.patch_type != 'CURVE':
                continue
            obj_sel = bool(item.curve_object and item.curve_object.select_get())
            if item.selected or obj_sel:
                try:
                    for apid in json.loads(item.adj_patch_ids):
                        selected_ids.add(int(apid))
                except Exception:
                    pass
        if not selected_ids:
            active = settings.get_active_patch()
            if active is not None and active.patch_type == 'CURVE':
                try:
                    for apid in json.loads(active.adj_patch_ids):
                        selected_ids.add(int(apid))
                except Exception:
                    pass
    else:
        # SELECTED scope
        for item in surf_patches:
            obj_sel = bool(item.surface_object and item.surface_object.select_get())
            if item.selected or obj_sel:
                selected_ids.add(item.patch_id)
        if not selected_ids:
            active = settings.get_active_patch()
            if active is not None and active.patch_type != 'CURVE':
                selected_ids.add(active.patch_id)

    return [by_id[pid] for pid in sorted(selected_ids) if pid in by_id]


def _face_int_layer(bm, mesh, name, create=True):
    """Return the per-face INT bmesh layer `name`.

    Layers created by earlier runs round-trip through `to_mesh`/`from_mesh` as
    mesh attributes (verified on Blender 5.3 headless: uniform-value layers,
    including the all-zero default, reify as per-element bmesh layers). If the
    bmesh layer is absent but a FACE-domain INT attribute of that name exists
    on `mesh`, reify it explicitly. A foreign attribute colliding on the name
    with another domain/type returns None instead of producing a poisoned layer.
    """
    layer = bm.faces.layers.int.get(name)
    if layer is not None:
        return layer
    if mesh is not None:
        attr = mesh.attributes.get(name)
        if attr is not None and getattr(attr, "domain", "") == 'FACE':
            dtype = getattr(attr, "data_type", None)
            if dtype is None:
                # Blender 5.3 removed Attribute.type; the class name carries dtype.
                dtype = type(attr).__name__.replace("Attribute", "").upper()
            if dtype == 'INT':
                try:
                    layer = bm.faces.layers.int.new(name)
                    bm.faces.ensure_lookup_table()
                    for i in range(len(mesh.polygons)):
                        bm.faces[i][layer] = int(attr.data[i].value)
                    return layer
                except Exception:
                    return None
    if create:
        return bm.faces.layers.int.new(name)
    return None


def _delete_patch_faces(bm, patch_layer, pids):
    """Delete faces tagged with any patch id in `pids`, then verts left faceless.

    Uses `context='FACES'`, which removes only elements that lose all their
    links: verts on a shared CAD boundary survive because the out-of-scope
    neighbor still references them. The loose-vert sweep afterwards is not
    redundant -- face-domain deletion cannot reach verts that were created by
    a sibling but never received a face (orphaned mid-generation, or manual
    leftovers from a prior bug).
    """
    doomed = [f for f in bm.faces if f[patch_layer] in pids]
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context='FACES')
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS_ONLY')


def _step_stamp_matches(retopo_obj, settings):
    """True when the retopo mesh was last written from the current STEP file.

    The mesh datablock survives re-imports while `patches` is rebuilt with
    positional ids, so additive preservation is only safe when the geometry in
    the mesh and the patch rows describing it came from the same file. Path +
    size + mtime catches the same-path external-edit case. A missing stamp
    (mesh predates P0) forces a full rebuild; a failed `os.stat` (file moved
    or deleted) degrades to path-only comparison rather than destroying a mesh
    whose content still matches the rows.
    """
    if "cad_origami_step_path" not in retopo_obj:
        return False
    if str(retopo_obj["cad_origami_step_path"]) != str(settings.step_filepath):
        return False
    size = int(retopo_obj.get("cad_origami_step_size", -1))
    mtime_s = int(retopo_obj.get("cad_origami_step_mtime_s", -1))
    if size < 0 or mtime_s < 0:
        return True
    try:
        st = os.stat(settings.step_filepath)
    except OSError:
        return True
    return int(st.st_size) == size and int(st.st_mtime) == mtime_s


def _write_step_stamp(retopo_obj, settings):
    """Stamp the mesh with the STEP file the written geometry was built from.

    mtime is stored as whole seconds: Blender ID properties are int32, and
    `st_mtime_ns`/`st_mtime_ms` both overflow them (verified live on 5.3).
    Second granularity is the file-staleness resolution this guard needs;
    size is the companion check for same-second content swaps. A path-only
    stamp (-1 sentinels) still catches re-imports of a different file.
    """
    retopo_obj["cad_origami_step_path"] = str(settings.step_filepath)
    try:
        st = os.stat(settings.step_filepath)
        retopo_obj["cad_origami_step_size"] = int(st.st_size)
        retopo_obj["cad_origami_step_mtime_s"] = int(st.st_mtime)
    except (OSError, OverflowError):
        retopo_obj["cad_origami_step_size"] = -1
        retopo_obj["cad_origami_step_mtime_s"] = -1


def _rollback_new_elements(bm, face_count, vert_count):
    """Deletes bmesh elements appended after a snapshot (snapshot-and-slice).

    The `_remesh_*` siblings are append-only: the only `bmesh.ops.delete` in
    this module is the additive pre-pass in `_delete_patch_faces`, which runs
    before generation. `face_count`/`vert_count` are element counts taken
    immediately before a sibling call. If a future sibling deletes pre-snapshot
    elements, the slice indices no longer identify appended geometry and this
    assumption (and the assertion below) must be revisited.
    """
    if len(bm.faces) < face_count or len(bm.verts) < vert_count:
        raise RuntimeError(
            "remesh sibling deleted pre-snapshot geometry; "
            "snapshot-and-slice rollback is invalid"
        )
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    doomed_faces = list(bm.faces)[face_count:]
    doomed_verts = list(bm.verts)[vert_count:]
    if doomed_faces:
        # 'FACES' removes faces and any verts/edges that lose all their links;
        # sibling-created verts used only by sibling faces go with them.
        bmesh.ops.delete(bm, geom=doomed_faces, context='FACES')
    doomed_verts = [v for v in doomed_verts if v.is_valid]
    if doomed_verts:
        # Sweep verts that were created but never received a face (the
        # zero-with-partial case, e.g. _remesh_planar_patch's internal except).
        bmesh.ops.delete(bm, geom=doomed_verts, context='VERTS_ONLY')
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()


def _attempt_route(bm, fn, args):
    """Runs one remesh sibling with snapshot-and-slice rollback.

    Returns `(created, error)`. `error` is None on success, or
    "<ExceptionType>: <message>" when the sibling raised. On a raise, or on a
    zero return, any elements the sibling appended are deleted so a FAILED
    patch leaves no geometry -- the guarantee the per-patch diag reports.
    """
    face_count = len(bm.faces)
    vert_count = len(bm.verts)
    try:
        created = fn(bm, *args)
    except Exception as exc:  # noqa: BLE001 - per-route containment is the point
        _rollback_new_elements(bm, face_count, vert_count)
        return 0, "%s: %s" % (type(exc).__name__, exc)
    if not created:
        _rollback_new_elements(bm, face_count, vert_count)
        return 0, None
    return created, None


def _recount_patch_diags(bm, patch_layer, target_cache, patch_diags,
                         scale_mm, tolerance_mm, patch_world_matrix=None):
    """Post-weld recount: per-patch faces/ngons/deviation, then score.

    Runs on the welded bmesh before it is written to the mesh, so the counts
    reflect what the user will actually see. A patch that had faces in the
    generation loop but lost all of them to welding is reported FAILED rather
    than silently scored as if it still had geometry.

    `patch_world_matrix` converts face centres (stored in CAD-world coordinates
    inside local `vert.co`) into world space before projection, matching
    `validation.py`'s `mw @ f.calc_center_median()`.
    """
    counts = {}
    ngons = {}
    devs = {}
    for f in bm.faces:
        pid = int(f[patch_layer])
        counts[pid] = counts.get(pid, 0) + 1
        if len(f.verts) > 4:
            ngons[pid] = ngons.get(pid, 0) + 1
        if target_cache is not None:
            center = f.calc_center_median()
            if patch_world_matrix is not None:
                center = patch_world_matrix @ center
            res = target_cache.project_point(center, patch_id=pid)
            if res is not None:
                devs.setdefault(pid, []).append(float(res[2]) * scale_mm)

    for pid, diag in patch_diags.items():
        diag["faces_created"] = counts.get(pid, 0)
        diag["ngons"] = ngons.get(pid, 0)
        vals = devs.get(pid, [])
        diag["max_dev_mm"] = round(max(vals), 4) if vals else 0.0
        diag["avg_dev_mm"] = round(sum(vals) / len(vals), 4) if vals else 0.0
        if diag["faces_created"] == 0 and diag["status"] in ("OK", "FALLBACK"):
            diag["status"] = "FAILED"
            diag["reason"] = "weld removed all generated faces"
        diagnostics.apply_score(diag, tolerance_mm)
    return patch_diags


def remesh_patches(context, settings, scope='ALL_VISIBLE'):
    """
    Executes patch-aware quad remeshing over `scope` ('ALL_VISIBLE', 'SELECTED', 'FROM_CURVE').
    Builds/updates `settings.retopo_object` and returns a summary dict.

    Additive rebuild: when the existing retopo mesh was last written from the
    current STEP file and shared-boundary welding is available (or the scope
    covers every visible patch), only in-scope patch faces are deleted and
    regenerated; out-of-scope geometry is preserved. Otherwise falls back to
    the legacy full rebuild. A run that generates zero faces never writes.

    Known limitation: face provenance is the `cad_origami_patch_id` int layer,
    whose absent-face default (0) collides with the legitimate patch id 0. A
    scoped rebuild that includes patch 0 also regenerates manual faces that
    carry the default tag; pre-P0 behavior destroyed them unconditionally.
    """
    target_patches = resolve_target_patches(context, settings, scope=scope)
    if not target_patches:
        raise RuntimeError("No target CAD face patches found for remeshing. Select a face or make patches visible.")

    if context.active_object is not None and context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    depsgraph = context.evaluated_depsgraph_get()
    target_cache = rf_core.PatchTargetCache()
    target_cache.build_from_scene(context, visible_only=False)

    curve_by_eid = _build_curve_lookup(settings)

    retopo_obj = settings.retopo_object
    if retopo_obj is None or retopo_obj.type != 'MESH' or retopo_obj.name not in bpy.data.objects:
        retopo_obj = None
    additive = (
        retopo_obj is not None
        # Scoped additive rebuild is only correct when the weld below can
        # re-join regenerated boundary verts to preserved neighbor verts.
        # With weld off, ALL_VISIBLE additive output equals the legacy full
        # rebuild (per-patch islands -- no cross-run accumulation, since the
        # pre-pass frees every in-scope face and its orphaned verts), so it
        # stays additive; narrower scopes fall back to the legacy behavior.
        and (settings.auto_merge_threshold > 0.0 or scope == 'ALL_VISIBLE')
        and _step_stamp_matches(retopo_obj, settings)
    )

    bm = bmesh.new()
    if additive:
        bm.from_mesh(retopo_obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        if _face_int_layer(bm, retopo_obj.data, "cad_origami_patch_id", create=False) is None:
            # No per-face provenance in this mesh: the pre-pass could not
            # identify the scope's old faces. Degrade to a full rebuild.
            bm.free()
            bm = bmesh.new()
            additive = False
    if additive:
        patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
        ptype_layer = _face_int_layer(bm, retopo_obj.data, "cad_origami_patch_type")
        # Delete prior geometry of in-scope patches only; the generation loop
        # below recreates it and the weld re-joins the shared boundary.
        scope_pids = set()
        for p_item in target_patches:
            scope_pids.add(int(p_item.patch_id))
        _delete_patch_faces(bm, patch_layer, scope_pids)
    else:
        patch_layer = _face_int_layer(bm, None, "cad_origami_patch_id")
        ptype_layer = _face_int_layer(bm, None, "cad_origami_patch_type")

    mat_slot_map = {
        'PLANAR_FACE': 0,
        'CURVED_FACE': 1,
        'FILLET': 2,
        'CHAMFER': 3,
    }

    # One loop owns the exception guarantee: sampling and generation for a
    # patch share the same boundary, so neither the pre-sample helpers nor the
    # route dispatch can abort the run. (Sampling previously ran in a separate
    # loop outside any try.)
    sampled_curve_cache = {}
    faces_total = 0
    patch_diags = {}
    patch_items_by_id = {int(p.patch_id): p for p in settings.patches}

    for p_item in target_patches:
        pid = int(p_item.patch_id)
        mat_idx = mat_slot_map.get(p_item.patch_type, 1)
        diag = diagnostics.make_diag(patch_id=pid, patch_type=p_item.patch_type)
        created = 0
        strategy = 'NONE'
        primary_tried = False
        error = None
        reject_reason = None
        # A lower-priority UV fill is only safe when it cannot cover a hole.
        # `_patch_rejects_fallback` is the single source of truth for that.
        allow_fallback = True
        face_count_patch = len(bm.faces)
        vert_count_patch = len(bm.verts)

        try:
            try:
                eids = json.loads(p_item.edge_ids)
            except Exception:
                eids = []

            for eid in eids:
                try:
                    eid = int(eid)
                except (TypeError, ValueError):
                    continue
                if eid in sampled_curve_cache:
                    continue
                c_item = curve_by_eid.get(eid)
                if c_item is None:
                    continue
                seg_count = _desired_edge_segments(c_item, p_item, settings, depsgraph)
                pts = _sample_curve_item_points(c_item, seg_count, depsgraph)
                if pts:
                    sampled_curve_cache[eid] = (pts, _curve_is_curved(c_item, depsgraph))

            edge_polys = []
            for eid in eids:
                try:
                    entry = sampled_curve_cache.get(int(eid))
                except (TypeError, ValueError):
                    entry = None
                if entry is not None and len(entry[0]) >= 2:
                    edge_polys.append(entry)

            loops = _chain_edge_polylines(edge_polys) if edge_polys else []

            # Guards run before any route is attempted: an open chain or a
            # hole outside the outer boundary is a pre-generation rejection,
            # not a route failure. Strategy stays NONE and no geometry exists.
            reject_reason = _planar_topology_rejection(loops, p_item)
            allow_fallback = not _patch_rejects_fallback(loops, p_item.patch_type)

            if reject_reason is None:
                if p_item.patch_type == 'PLANAR_FACE' and loops:
                    primary_tried = True
                    created, error = _attempt_route(
                        bm, _remesh_planar_patch,
                        (p_item, loops, target_cache, settings, patch_layer, ptype_layer, mat_idx),
                    )
                    if created:
                        strategy = 'PLANAR'
                elif (p_item.patch_type in ('FILLET', 'CHAMFER', 'CURVED_FACE')
                      and len(loops) == 1 and len(loops[0]) == 4):
                    primary_tried = True
                    created, error = _attempt_route(
                        bm, _remesh_4edge_coons_patch,
                        (p_item, loops[0], target_cache, settings, patch_layer, ptype_layer, mat_idx),
                    )
                    if created:
                        strategy = 'COONS'

                if created == 0 and allow_fallback:
                    created, fb_error = _attempt_route(
                        bm, _remesh_nurbs_uv_grid,
                        (p_item, target_cache, settings, depsgraph, patch_layer, ptype_layer, mat_idx),
                    )
                    if created:
                        strategy = 'NURBS_UV'
                    if fb_error:
                        if error:
                            error = "primary: %s; fallback: %s" % (error, fb_error)
                        else:
                            error = fb_error
        except Exception as exc:  # noqa: BLE001 - non-sibling body boundary
            # Non-sibling raisers: edge_ids conversion, the samplers,
            # _chain_edge_polylines. Nothing here appends to bm, but roll back
            # to the patch snapshot anyway so the zero-geometry guarantee holds
            # even if that changes.
            try:
                _rollback_new_elements(bm, face_count_patch, vert_count_patch)
            except Exception:
                pass
            error = "%s: %s" % (type(exc).__name__, exc)
            created = 0
            strategy = 'NONE'

        if created > 0:
            if primary_tried and strategy == 'NURBS_UV':
                diag["status"] = 'FALLBACK'
                if error:
                    diag["reason"] = "primary route failed (%s); NURBS UV grid used" % error
                else:
                    diag["reason"] = "primary route produced no faces; NURBS UV grid used"
            else:
                diag["status"] = 'OK'
        elif reject_reason is not None:
            # Guard declined to build: setup/topology problem, no retry value.
            diag["status"] = 'REJECTED'
            diag["reason"] = reject_reason
        elif not allow_fallback:
            # A holed/open patch where no lower route can fill without covering
            # the hole. Zero geometry is intentional: the item-1 gate catches
            # this as FAIL_INCOMPLETE. The cause (if a route raised) is kept.
            diag["status"] = 'REJECTED'
            diag["reason"] = error if error else "no topology-safe route produced faces"
        elif error is not None:
            # A route that was allowed to fall back raised, and the fallback
            # produced nothing: an unexpected failure, retryable after the
            # reason is addressed. (If a fallback had produced faces, the
            # status above would be FALLBACK.)
            diag["status"] = 'FAILED'
            diag["reason"] = error
        else:
            diag["status"] = 'REJECTED'
            diag["reason"] = "no route produced faces"

        diag["strategy"] = strategy
        diag["faces_created"] = created
        patch_diags[pid] = diag
        faces_total += created

    # Resolve or create the retopo object BEFORE the zero-output bail, so an
    # empty run still reports a real object name and the bail leaves the
    # existing mesh completely untouched.
    if retopo_obj is None:
        mesh = bpy.data.meshes.new("CADOrigami_Retopo_Mesh")
        retopo_obj = bpy.data.objects.new("CADOrigami_Retopo", mesh)
        context.collection.objects.link(retopo_obj)
        settings.retopo_object = retopo_obj

    if faces_total == 0:
        # Nothing generated: do not weld, rewrite, or dirty the mesh. The
        # additive pre-pass's deletions lived only in this transient bmesh
        # (freed here), so the mesh datablock still holds the previous
        # geometry, open boundaries and all. Summary counters below report
        # the preserved mesh, not the failed attempt.
        bm.free()
    else:
        # Weld shared boundary vertices across patches (locked boundaries respected by caller scope)
        if settings.auto_merge_threshold > 0.0 and len(bm.verts) > 0:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(settings.auto_merge_threshold))

        # Fix face normals against underlying CAD surfaces. The mesh stores
        # CAD-world coordinates in local `vert.co`, so the face centre and
        # normal must be converted to world with `mw`/`nmat` before they are
        # compared to the world-space CAD BVH (same convention as
        # validation.py:133-134,193-194).
        bm.normal_update()
        mw = retopo_obj.matrix_world
        nmat = mw.inverted_safe().transposed().to_3x3()
        for f in bm.faces:
            pid = f[patch_layer]
            f_cent = mw @ f.calc_center_median()
            f_norm = (nmat @ f.normal).normalized()
            res = target_cache.project_point(f_cent, patch_id=pid)
            if res is not None:
                _loc, surf_n, _d, _mpid = res
                if f_norm.dot(surf_n) < 0.0:
                    f.normal_flip()

        # Mark patch boundary edges sharp / seam when requested
        if settings.respect_patch_boundaries:
            for e in bm.edges:
                if len(e.link_faces) == 2:
                    if e.link_faces[0][patch_layer] != e.link_faces[1][patch_layer]:
                        e.smooth = False
                else:
                    e.smooth = False

        bm.normal_update()

        # Recount on the welded mesh, so per-patch faces/ngons/deviation and
        # the derived score describe what the user will actually see.
        scale_mm = 1.0 / max(1e-9, float(settings.scale_factor))
        tolerance_mm = float(getattr(settings, 'validation_dev_tol_mm', 0.5))
        _recount_patch_diags(
            bm, patch_layer, target_cache, patch_diags, scale_mm, tolerance_mm,
            patch_world_matrix=retopo_obj.matrix_world,
        )

        bm.to_mesh(retopo_obj.data)
        bm.free()

        mats = get_or_create_semantic_materials(settings)
        retopo_obj.data.materials.clear()
        for m in mats:
            retopo_obj.data.materials.append(m)

        _write_step_stamp(retopo_obj, settings)

        retopo_obj.data.update()
        bpy.ops.object.select_all(action='DESELECT')
        retopo_obj.select_set(True)
        context.view_layer.objects.active = retopo_obj

    # Single atomic write pass. Every remeshed patch's resolve_* fields are
    # written from its own diag, after the basket above has either committed
    # the mesh or bailed. Field-by-field writes mid-loop could expose a row
    # whose status says OK while its geometry is still being generated.
    for pid, diag in patch_diags.items():
        item = patch_items_by_id.get(pid)
        if item is None:
            continue
        item.resolve_status = diag["status"]
        item.resolve_strategy = diag["strategy"]
        item.resolve_reason = diag["reason"][:1024]
        item.resolve_quality = diagnostics.quality_json(diag)
        item.resolve_score = float(diag["score"])

    quads = sum(1 for p in retopo_obj.data.polygons if len(p.vertices) == 4)
    tris = sum(1 for p in retopo_obj.data.polygons if len(p.vertices) == 3)
    ngons = sum(1 for p in retopo_obj.data.polygons if len(p.vertices) > 4)

    return {
        "patches_remeshed": len(target_patches),
        "verts": len(retopo_obj.data.vertices),
        "faces": len(retopo_obj.data.polygons),
        "quads": quads,
        "tris": tris,
        "ngons": ngons,
        "object_name": retopo_obj.name,
        "patch_diags": patch_diags,
    }
