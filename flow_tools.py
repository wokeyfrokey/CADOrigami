"""
Manual Hard-Surface Retopology Algorithms for CADOrigami:
  1. N-Gon Flow Separator:
       - Detect N-gons and high-valence poles.
       - Compute optimal non-crossing split chords aligned to fillet/boundary quad flow
         or an interactive 3D Flow Cut Plane.
       - Execute clean BMesh face splits / quad grid fills and redirect high-valence poles
         away from fillet edges.
  2. Edge Easing:
       - Group selected or transition edges into ordered vertex chains & cross rings.
       - Apply tension-biased arc-length spacing + cross-loop Hermite curvature easing
         across flat-to-fillet transitions while preserving corners and snapping to NURBS.
  3. Surface Snap:
       - Project vertices back onto owning NURBS patches via `PatchTargetCache`.
"""

import math
import bmesh
import bpy
from mathutils import Vector

from . import topology


# Seam construction tolerance (mm). Seam vertices shared by >=2 CAD patches
# are alternated and then finished on one anchor patch, but the anchor
# projection is only accepted when it lands within this distance of the
# original point; otherwise the alternation estimate is kept. This bounds the
# seam fix's deviation cost. It is deliberately NOT `auto_merge_threshold`
# (a weld predicate, structurally larger) and NOT `validation_dev_tol_mm` (the
# reporting gate -- construction must not change when a user loosens
# validation). The default ordering `SEAM_SNAP_TOL_MM < validation_dev_tol_mm`
# keeps resolve_score from reporting the seam fix as a regression; tests
# assert that ordering against the property defaults.
SEAM_SNAP_TOL_MM = 0.1


def _scene_scale_factor():
    """STEP-to-Blender unit scale from the active scene (0.001 = mm -> m)."""
    try:
        scn = getattr(bpy.context, "scene", None)
        return float(getattr(getattr(scn, "cad_origami", None), "scale_factor", 0.001))
    except Exception:
        return 0.001


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_patch_layers(bm):
    patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
    if patch_layer is None:
        patch_layer = bm.faces.layers.int.new("cad_origami_patch_id")
    ptype_layer = bm.faces.layers.int.get("cad_origami_patch_type")
    if ptype_layer is None:
        ptype_layer = bm.faces.layers.int.new("cad_origami_patch_type")
    return patch_layer, ptype_layer


def _vertex_owner_patch_ids(vert, patch_layer):
    """Returns ordered unique `cad_origami_patch_id`s among faces incident to `vert`."""
    counts = {}
    for f in vert.link_faces:
        pid = f[patch_layer]
        if pid >= 0:
            counts[pid] = counts.get(pid, 0) + 1
    if not counts:
        return []
    return sorted(counts.keys(), key=lambda k: counts[k], reverse=True)


def _snap_vertex(vert, obj_matrix, obj_inv, target_cache, patch_layer, strength=1.0,
                 anchor_pid=None):
    if target_cache is None or strength <= 1e-4:
        return
    pids = _vertex_owner_patch_ids(vert, patch_layer)
    w_co = obj_matrix @ vert.co
    if not pids:
        snapped_w, _n, _d = target_cache.sample_patch_surface(None, w_co, strength=strength)
        vert.co = obj_inv @ snapped_w
        return
    if len(pids) == 1:
        snapped_w, _n, _d = target_cache.sample_patch_surface(pids[0], w_co, strength=strength)
        vert.co = obj_inv @ snapped_w
        return

    # Seam vertex shared by >=2 patches: alternate to find the seam curve, then
    # finish on ONE anchor patch. Averaging (`acc / hits`) leaves the vertex
    # between two trimmed extensions, which is off both surfaces. The anchor
    # comes from the caller's face under test when it has one; otherwise pick
    # the closest incident surface so a whole-mesh snap is stable per vertex.
    anchor = int(anchor_pid) if anchor_pid is not None else None
    if anchor is None or anchor not in pids:
        best_pid = None
        best_dist = None
        for pid in pids:
            res = target_cache.project_point(w_co, patch_id=pid)
            if res is not None:
                d = float(res[2])
                if best_dist is None or d < best_dist:
                    best_dist = d
                    best_pid = pid
        anchor = best_pid if best_pid is not None else pids[0]

    # Alternation estimates the seam curve: repeated projection drives a point
    # toward the intersection of the incident surfaces. On trimmed extensions
    # it can stall short of the seam, which is why the anchor finish below is
    # still needed.
    cur = w_co.copy()
    for _ in range(3):
        acc = Vector((0.0, 0.0, 0.0))
        hits = 0
        for pid in pids:
            res = target_cache.project_point(cur, patch_id=pid)
            if res is not None:
                acc += res[0]
                hits += 1
        if hits == 0:
            break
        cur = acc / hits

    # Tolerance-pinned finish: accept the anchor projection only when it lies
    # within the seam construction tolerance of the original point. A vertex
    # already near the seam (where averaging leaves it between the trimmed
    # extensions) is finished onto the anchor; a vertex farther away keeps the
    # alternation estimate instead of being yanked across its neighbouring
    # patch. This bounds the seam fix's deviation cost to SEAM_SNAP_TOL_MM.
    seam_tol = abs(SEAM_SNAP_TOL_MM) * _scene_scale_factor()
    res_anchor = target_cache.project_point(cur, patch_id=anchor)
    if res_anchor is not None and (res_anchor[0] - w_co).length <= seam_tol:
        cur = res_anchor[0]
    vert.co = obj_inv @ w_co.lerp(cur, strength)


def snap_bmesh_to_nurbs(bm, obj_matrix, target_cache, strength=1.0, selected_only=False):
    """Projects vertices in `bm` onto their owning NURBS patch surface(s)."""
    if target_cache is None or strength <= 1e-4:
        return 0
    patch_layer, _ptype = _get_patch_layers(bm)
    obj_inv = obj_matrix.inverted_safe()
    moved = 0
    for v in bm.verts:
        if selected_only and not v.select:
            continue
        before = v.co.copy()
        _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer, strength=strength)
        if (v.co - before).length > 1e-7:
            moved += 1
    bm.normal_update()
    return moved


# ---------------------------------------------------------------------------
# 1. N-Gon Flow Separator
# ---------------------------------------------------------------------------

def find_ngons_and_poles(bm, max_pole_valence=5):
    """Returns `(ngon_faces, high_valence_verts)` from `bm`."""
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    poles = [v for v in bm.verts if len(v.link_edges) > max_pole_valence]
    return ngons, poles


def _dominant_flow_direction(face, align_to_fillets=True):
    """
    Infers the dominant quad-flow tangent vector for `face` by inspecting
    adjacent quads, fillet borders, or longest boundary edges.
    """
    f_norm = face.normal.copy()
    if f_norm.length < 1e-6:
        f_norm = Vector((0.0, 0.0, 1.0))
    f_norm.normalize()

    candidates = []
    for e in face.edges:
        vec = e.verts[1].co - e.verts[0].co
        vec = vec - f_norm * vec.dot(f_norm)
        if vec.length < 1e-8:
            continue
        weight = vec.length
        # Boost weight if edge borders a quad or patch transition
        if align_to_fillets and len(e.link_faces) == 2:
            other = e.link_faces[1] if e.link_faces[0] == face else e.link_faces[0]
            if len(other.verts) == 4:
                weight *= 2.5
        candidates.append((vec.normalized(), weight))

    if not candidates:
        ref = Vector((1.0, 0.0, 0.0)) if abs(f_norm.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        return ref.cross(f_norm).normalized()

    best_dir, _w = max(candidates, key=lambda item: item[1])
    return best_dir


def _point_in_polygon_2d(pt, poly):
    """Ray-casting point-in-polygon check."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if ((y0 > y) != (y1 > y)):
            x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < x_int:
                inside = not inside
    return inside


def _diagonal_inside_polygon_2d(i, j, pts2):
    """Returns True if diagonal `(i, j)` stays strictly inside `pts2`."""
    n = len(pts2)
    a = pts2[i]
    b = pts2[j]
    mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    if not _point_in_polygon_2d(mid, pts2):
        return False
    for k in range(n):
        k2 = (k + 1) % n
        if k in (i, j) or k2 in (i, j):
            continue
        if topology.segments_properly_intersect_2d(a, b, pts2[k], pts2[k2]):
            return False
    return True


def compute_ngon_flow_chords(bm, face, preferred_dir=None, align_to_fillets=True):
    """
    Computes non-crossing strictly-interior `(v_a, v_b)` vertex-pair chords
    inside `face` aligned with `preferred_dir` (or inferred quad flow).
    """
    n = len(face.verts)
    if n <= 4:
        return []

    flow_dir = Vector(preferred_dir) if preferred_dir is not None else _dominant_flow_direction(face, align_to_fillets)
    f_norm = face.normal.copy()
    if f_norm.length < 1e-6:
        f_norm = Vector((0.0, 0.0, 1.0))
    f_norm.normalize()

    flow_dir = flow_dir - f_norm * flow_dir.dot(f_norm)
    if flow_dir.length < 1e-6:
        flow_dir = _dominant_flow_direction(face, align_to_fillets)
    flow_dir.normalize()

    verts = list(face.verts)
    perp_dir = f_norm.cross(flow_dir).normalized()
    center = face.calc_center_median()
    pts2 = [((v.co - center).dot(flow_dir), (v.co - center).dot(perp_dir)) for v in verts]

    # Score strictly-interior non-adjacent diagonals (i, j)
    candidates = []
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            span_a = j - i + 1
            span_b = n - (j - i) + 1
            if span_a < 3 or span_b < 3:
                continue
            if not _diagonal_inside_polygon_2d(i, j, pts2):
                continue

            chord_vec = verts[j].co - verts[i].co
            clen = chord_vec.length
            if clen < 1e-8:
                continue
            cdir = chord_vec / clen
            align = max(abs(cdir.dot(flow_dir)), abs(cdir.dot(perp_dir)))
            quad_bonus = (0.8 if span_a == 4 else 0.0) + (0.8 if span_b == 4 else 0.0)
            score = align * 1.5 + quad_bonus - 0.1 * abs(span_a - span_b)
            candidates.append((score, i, j))

    if not candidates:
        return []

    candidates.sort(key=lambda c: c[0], reverse=True)
    _best_score, bi, bj = candidates[0]
    return [(verts[bi], verts[bj])]


def _split_face_by_plane(bm, face, origin_local, normal_local, patch_id, ptype_id, mat_idx):
    """Splits a single BMesh face cleanly by intersecting its boundary edges with a 3D plane."""
    if normal_local.length < 1e-8:
        return []
    n = normal_local.normalized()

    dists = [(v.co - origin_local).dot(n) for v in face.verts]
    eps = 1e-6

    # Collect edge crossings
    cross_verts = []
    edges = list(face.edges)
    verts = list(face.verts)
    m = len(verts)

    for i in range(m):
        v0 = verts[i]
        v1 = verts[(i + 1) % m]
        d0 = dists[i]
        d1 = dists[(i + 1) % m]

        if abs(d0) <= eps:
            if v0 not in cross_verts:
                cross_verts.append(v0)
        elif (d0 > eps and d1 < -eps) or (d0 < -eps and d1 > eps):
            t = d0 / (d0 - d1)
            # Find the edge connecting v0 and v1
            target_edge = None
            for e in face.edges:
                if (e.verts[0] == v0 and e.verts[1] == v1) or (e.verts[0] == v1 and e.verts[1] == v0):
                    target_edge = e
                    break
            if target_edge is not None:
                _ne, nv = bmesh.utils.edge_split(target_edge, v0, t if target_edge.verts[0] == v0 else (1.0 - t))
                if nv not in cross_verts:
                    cross_verts.append(nv)

    if len(cross_verts) < 2:
        return []

    # Pair crossings ordered along the face plane
    res = bmesh.ops.connect_verts(bm, verts=cross_verts[:2])
    patch_layer, ptype_layer = _get_patch_layers(bm)
    out_faces = []
    for f in cross_verts[0].link_faces:
        if f.is_valid:
            if f[patch_layer] < 0:
                f[patch_layer] = patch_id
                f[ptype_layer] = ptype_id
                f.material_index = mat_idx
            out_faces.append(f)
    return out_faces


def split_ngon_face(
    bm,
    face,
    mode='AUTO_ALIGN',
    cut_origin_world=None,
    cut_normal_world=None,
    preferred_dir_world=None,
    align_to_fillets=True,
    obj_matrix=None,
    target_cache=None,
    snap_strength=1.0,
):
    """
    Splits a single N-gon face in `bm` according to `mode`:
      - `'AUTO_ALIGN'` : splits along dominant fillet/quad flow chords
      - `'PLANE_CUT'`  : slices face along the 3D Flow Plane gizmo
      - `'QUAD_GRID'`  : uses `topology.select_and_build_planar_topology` to replace N-gon with quads
    Returns count of new/resulting faces.
    """
    if not face.is_valid or len(face.verts) <= 4:
        return 0

    patch_layer, ptype_layer = _get_patch_layers(bm)
    patch_id = face[patch_layer]
    ptype_id = face[ptype_layer]
    mat_idx = face.material_index

    if obj_matrix is None:
        from mathutils import Matrix
        obj_matrix = Matrix.Identity(4)
    obj_inv = obj_matrix.inverted_safe()
    rot_inv = obj_inv.to_3x3()

    if mode == 'PLANE_CUT' and cut_origin_world is not None and cut_normal_world is not None:
        orig_l = obj_inv @ Vector(cut_origin_world)
        norm_l = (rot_inv @ Vector(cut_normal_world)).normalized()
        created = _split_face_by_plane(bm, face, orig_l, norm_l, patch_id, ptype_id, mat_idx)
        if created:
            for f in created:
                for v in f.verts:
                    _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer,
                                 snap_strength, anchor_pid=patch_id)
            return len(created)

    if mode == 'QUAD_GRID':
        # Project polygon into its local 2D plane and build a quad topology via topology.py
        f_verts = list(face.verts)
        f_norm = face.normal.copy()
        if f_norm.length < 1e-6:
            f_norm = Vector((0.0, 0.0, 1.0))
        f_norm.normalize()
        u_ax = (f_verts[1].co - f_verts[0].co)
        u_ax = (u_ax - f_norm * u_ax.dot(f_norm))
        if u_ax.length < 1e-6:
            u_ax = Vector((1.0, 0.0, 0.0))
        u_ax.normalize()
        v_ax = f_norm.cross(u_ax).normalized()
        origin = face.calc_center_median()

        pts2 = [((v.co - origin).dot(u_ax), (v.co - origin).dot(v_ax)) for v in f_verts]
        if topology.signed_area_2d(pts2) < 0.0:
            f_verts.reverse()
            pts2.reverse()

        pts2_mm = [(p[0] * 1000.0, p[1] * 1000.0) for p in pts2]
        plan = topology.select_and_build_planar_topology(
            pts2_mm,
            [],
            collar_width=0.0,
            collar_rings=1,
            enable_stepdown=True,
            relax_iters=4,
        )
        patch2d = plan.patch if plan is not None else None
        if patch2d is not None and patch2d.faces:
            bm.faces.remove(face)
            all_v = list(f_verts)
            for idx in range(len(f_verts), len(patch2d.points)):
                p2 = patch2d.points[idx]
                p3 = origin + u_ax * (p2[0] * 0.001) + v_ax * (p2[1] * 0.001)
                nv = bm.verts.new(p3)
                all_v.append(nv)
            created_count = 0
            for poly in patch2d.faces:
                fv = [all_v[vi] for vi in poly if 0 <= vi < len(all_v)]
                if len(fv) >= 3 and len(set(fv)) == len(fv):
                    try:
                        nf = bm.faces.new(fv)
                        nf[patch_layer] = patch_id
                        nf[ptype_layer] = ptype_id
                        nf.material_index = mat_idx
                        for v in nf.verts:
                            _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer,
                                         snap_strength, anchor_pid=patch_id)
                        created_count += 1
                    except ValueError:
                        pass
            if created_count > 0:
                return created_count

    # Default / AUTO_ALIGN chord splitting using bmesh.utils.face_split (never cuts outside face!)
    pref_l = (rot_inv @ Vector(preferred_dir_world)).normalized() if preferred_dir_world is not None else None
    all_verts_touched = set(face.verts)
    pending = [face]
    splits = 0
    guard = 0

    while pending and guard < 64:
        guard += 1
        cur_f = pending.pop(0)
        if not cur_f.is_valid or len(cur_f.verts) <= 4:
            continue

        chords = compute_ngon_flow_chords(bm, cur_f, preferred_dir=pref_l, align_to_fillets=align_to_fillets)
        did_split = False
        if chords:
            va, vb = chords[0]
            if va.is_valid and vb.is_valid and va != vb:
                try:
                    new_f, _new_e = bmesh.utils.face_split(cur_f, va, vb)
                    splits += 1
                    did_split = True
                    for sub_f in (cur_f, new_f):
                        if sub_f is not None and sub_f.is_valid:
                            sub_f[patch_layer] = patch_id
                            sub_f[ptype_layer] = ptype_id
                            sub_f.material_index = mat_idx
                            if len(sub_f.verts) > 4:
                                pending.append(sub_f)
                except Exception:
                    did_split = False

        if not did_split and cur_f.is_valid and len(cur_f.verts) > 4:
            # Guaranteed ear-clipping fallback on remaining N-gon
            try:
                tri_res = bmesh.ops.triangulate(bm, faces=[cur_f], quad_method='BEAUTY')
                for nf in tri_res.get("faces", []):
                    if nf.is_valid:
                        nf[patch_layer] = patch_id
                        nf[ptype_layer] = ptype_id
                        nf.material_index = mat_idx
                splits += 1
            except Exception:
                pass

    for v in all_verts_touched:
        if v.is_valid:
            _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer,
                         snap_strength, anchor_pid=patch_id)

    return splits


def redirect_pole_flow(
    bm,
    verts=None,
    max_pole_valence=5,
    obj_matrix=None,
    target_cache=None,
    snap_strength=1.0,
):
    """
    Redirects high-valence poles by rotating/spinning an interior shared edge
    connected to each pole when doing so strictly reduces the pole's valence
    without creating valence > max_pole_valence on the target vertices.
    """
    bm.verts.ensure_lookup_table()
    patch_layer, _ptype = _get_patch_layers(bm)
    if obj_matrix is None:
        from mathutils import Matrix
        obj_matrix = Matrix.Identity(4)
    obj_inv = obj_matrix.inverted_safe()

    candidates = list(verts) if verts is not None else [v for v in bm.verts if len(v.link_edges) > max_pole_valence]
    redirected = 0

    for pole in candidates:
        if not pole.is_valid or len(pole.link_edges) <= max_pole_valence:
            continue

        best_edge = None
        best_gain = 0
        for e in list(pole.link_edges):
            if len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if f0[patch_layer] != f1[patch_layer]:
                continue  # Never spin across a CAD patch boundary
            if len(f0.verts) != 4 or len(f1.verts) != 4:
                continue

            other_v = e.other_vert(pole)
            # Find opposite corners of the two quads
            opp0 = [v for v in f0.verts if v != pole and v != other_v and not any(v in ev.verts for ev in pole.link_edges)]
            opp1 = [v for v in f1.verts if v != pole and v != other_v and not any(v in ev.verts for ev in pole.link_edges)]
            if len(opp0) != 1 or len(opp1) != 1:
                continue
            nv0, nv1 = opp0[0], opp1[0]
            # Spinning e -> (nv0, nv1) reduces valence(pole) & valence(other_v) by 1
            # and increases valence(nv0) & valence(nv1) by 1.
            if len(nv0.link_edges) + 1 <= max_pole_valence and len(nv1.link_edges) + 1 <= max_pole_valence:
                gain = (len(pole.link_edges) - max(len(nv0.link_edges) + 1, len(nv1.link_edges) + 1))
                if gain > best_gain:
                    best_gain = gain
                    best_edge = e

        if best_edge is not None:
            try:
                # The spin is only allowed within one patch, so both incident
                # faces carry the same id: a stable anchor for the moved verts.
                spin_pid = int(best_edge.link_faces[0][patch_layer])
                res = bmesh.utils.edge_rotate(best_edge, use_ccw=True)
                if res is not None:
                    redirected += 1
                    for v in res.verts:
                        _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer,
                                     snap_strength, anchor_pid=spin_pid)
            except Exception:
                pass

    bm.normal_update()
    return redirected


# ---------------------------------------------------------------------------
# 2. Edge Easing (Flat-to-Fillet & Patch Transition Spacing + Curvature)
# ---------------------------------------------------------------------------

def collect_ordered_edge_chains(bm, edges):
    """Groups `edges` into ordered vertex chains `[[v0, v1, ..., vk], ...]`, plus closed-loop flags."""
    def _edge_key(e):
        """Canonical, geometry-only sort key (independent of allocation order).

        `edges` arrives in selection order, and selection order is not a
        stable property: BMesh element hashes are `id()`-based, so a set of
        edges iterates in memory-address order. Sorting on quantized geometry
        makes chain construction -- and, at branch vertices, chain
        decomposition -- reproducible regardless of how the bmesh was
        allocated. Quantization is 1e-6 local units so float-path jitter on
        another machine cannot reorder near-identical edges.
        """
        ca = e.verts[0].co
        cb = e.verts[1].co
        ka = (round(ca.x, 6), round(ca.y, 6), round(ca.z, 6))
        kb = (round(cb.x, 6), round(cb.y, 6), round(cb.z, 6))
        if kb < ka:
            ka, kb = kb, ka
        mid = ca.lerp(cb, 0.5)
        return (
            round(mid.x, 6), round(mid.y, 6), round(mid.z, 6),
            round(e.calc_length(), 9),
            ka[0], ka[1], ka[2], kb[0], kb[1], kb[2],
        )

    def _vert_key(v):
        """Canonical vertex key. `adj` is a dict keyed by BMVert, and its
        insertion order comes from raw `e.verts[0]`/`e.verts[1]` orientation,
        which flips with face creation order -- so `endpoints` and the
        traversal start order would still be allocation-dependent even after
        the edge sort. Sorting the start vertices by geometry closes that."""
        return (v.co.x, v.co.y, v.co.z)

    edge_list = sorted((e for e in edges if e.is_valid), key=_edge_key)
    visited = set()
    chains = []

    # Build vertex adjacency limited to `edge_list`
    adj = {}
    for e in edge_list:
        adj.setdefault(e.verts[0], []).append(e)
        adj.setdefault(e.verts[1], []).append(e)

    # Start from degree-1 endpoints first, then closed loops. Both groups are
    # sorted by geometry so the start order never depends on insertion order.
    endpoints = [v for v, es in adj.items() if len(es) == 1]
    ordered_starts = sorted(endpoints, key=_vert_key) + sorted(
        (v for v in adj.keys() if v not in endpoints), key=_vert_key
    )

    for start_v in ordered_starts:
        for start_e in adj.get(start_v, []):
            if start_e in visited:
                continue
            verts = [start_v]
            cur_v = start_v
            cur_e = start_e
            is_closed = False
            while cur_e is not None and cur_e not in visited:
                visited.add(cur_e)
                nxt_v = cur_e.other_vert(cur_v)
                if nxt_v == start_v:
                    is_closed = True
                    break
                verts.append(nxt_v)
                cur_v = nxt_v
                next_edges = [ne for ne in adj.get(cur_v, []) if ne not in visited]
                cur_e = next_edges[0] if len(next_edges) == 1 else None
            if len(verts) >= 3:
                chains.append((verts, is_closed))

    return chains


def _tension_param(t, tension):
    """Maps `t in [0, 1]` with `tension in [-1, 1]` smoothly."""
    if abs(tension) < 1e-4:
        return t
    if tension > 0.0:
        # Concentrate density near endpoints (S-curve ease-in/out)
        s = t * t * (3.0 - 2.0 * t)
        return t * (1.0 - tension) + s * tension
    # Concentrate density toward center
    inv = 0.5 + (t - 0.5) * (1.0 + 0.65 * tension)
    s_center = max(0.0, min(1.0, inv))
    return t * (1.0 + tension) + s_center * (-tension)


def ease_edge_chains(
    bm,
    edges,
    strength=0.5,
    tension=0.0,
    curvature_blend=0.5,
    iterations=3,
    preserve_boundaries=True,
    obj_matrix=None,
    target_cache=None,
    snap_strength=1.0,
):
    """
    Eases edge spacing, tension, and cross-loop transition curvature along
    selected edge chains while keeping geometry snapped to NURBS reference patches.

    Returns the number of vertices updated.
    """
    chains = collect_ordered_edge_chains(bm, edges)
    if not chains:
        return 0

    patch_layer, _ptype = _get_patch_layers(bm)
    if obj_matrix is None:
        from mathutils import Matrix
        obj_matrix = Matrix.Identity(4)
    obj_inv = obj_matrix.inverted_safe()

    # Identify sharp corner / multi-patch junction vertices to preserve
    pinned = set()
    seam_verts = set()
    for v in bm.verts:
        pids = {f[patch_layer] for f in v.link_faces if f[patch_layer] >= 0}
        if len(pids) >= 2:
            seam_verts.add(v)
        if preserve_boundaries:
            if len(pids) >= 3 or (v.is_boundary and len(v.link_edges) <= 2):
                pinned.add(v)
            elif len(v.link_edges) >= 2:
                # Pin sharp corners along chains (angle < 135 deg)
                pass

    # Also pin sharp turning corners inside each chain when preserve_boundaries is True
    if preserve_boundaries:
        for verts, is_closed in chains:
            m = len(verts)
            for i in range(m):
                if not is_closed and (i == 0 or i == m - 1):
                    pinned.add(verts[i])
                    continue
                v_prev = verts[(i - 1) % m]
                v_cur = verts[i]
                v_next = verts[(i + 1) % m]
                d1 = (v_cur.co - v_prev.co)
                d2 = (v_next.co - v_cur.co)
                if d1.length > 1e-8 and d2.length > 1e-8:
                    if d1.normalized().dot(d2.normalized()) < 0.707:
                        pinned.add(v_cur)

    updated_verts = set()
    n_iters = max(1, int(iterations))

    # One anchor per chain: the majority patch among the chain's incident
    # faces. A per-vertex anchor would let a seam chain alternate sides and
    # wobble; the chain slides along one CAD patch.
    chain_anchors = []
    for verts, _is_closed in chains:
        pid_counts = {}
        for v in verts:
            for f in v.link_faces:
                pid = f[patch_layer]
                if pid >= 0:
                    pid_counts[pid] = pid_counts.get(pid, 0) + 1
        chain_anchors.append(max(pid_counts, key=pid_counts.get) if pid_counts else None)

    for _it in range(n_iters):
        for ci, (verts, is_closed) in enumerate(chains):
            anchor = chain_anchors[ci]
            m = len(verts)
            if m < 3:
                continue

            pts = [v.co.copy() for v in verts]
            # 1. Arc-length parameterization along chain
            cum = [0.0]
            for i in range(1, m):
                cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
            if is_closed:
                total_len = cum[-1] + (pts[0] - pts[-1]).length
            else:
                total_len = cum[-1]
            if total_len < 1e-8:
                continue

            def sample_chain(u_dist):
                for i in range(m - 1):
                    if cum[i] <= u_dist <= cum[i + 1]:
                        seg = cum[i + 1] - cum[i]
                        f = (u_dist - cum[i]) / seg if seg > 1e-12 else 0.0
                        return pts[i].lerp(pts[i + 1], f)
                return pts[-1].copy()

            # 2. Target eased positions (tangential spacing + cross-loop curvature smoothing for interior verts)
            new_positions = list(pts)
            start_i = 0 if is_closed else 1
            end_i = m if is_closed else (m - 1)

            for i in range(start_i, end_i):
                v = verts[i]
                if v in pinned:
                    continue

                t = i / (m if is_closed else (m - 1))
                t_eased = _tension_param(t, tension)
                p_spaced = sample_chain(t_eased * total_len)

                if v in seam_verts:
                    # Seam/transition edges slide strictly along the boundary curve so they never drift off CAD seams
                    target = p_spaced
                else:
                    p_prev = pts[(i - 1) % m]
                    p_next = pts[(i + 1) % m]
                    p_tang_avg = (p_prev + p_next) * 0.5
                    cross_nbrs = [
                        e.other_vert(v).co
                        for e in v.link_edges
                        if e.other_vert(v) not in (verts[(i - 1) % m], verts[(i + 1) % m])
                    ]
                    if cross_nbrs:
                        p_cross = sum(cross_nbrs, Vector((0.0, 0.0, 0.0))) / len(cross_nbrs)
                        p_smooth = p_tang_avg.lerp(p_cross, 0.35 * curvature_blend)
                    else:
                        p_smooth = p_tang_avg
                    target = p_spaced.lerp(p_smooth, 0.45 * curvature_blend)

                new_positions[i] = pts[i].lerp(target, strength / n_iters + (1.0 - 1.0 / n_iters) * strength * 0.5)

            for i in range(start_i, end_i):
                v = verts[i]
                if v in pinned:
                    continue
                v.co = new_positions[i]
                _snap_vertex(v, obj_matrix, obj_inv, target_cache, patch_layer,
                             snap_strength, anchor_pid=anchor)
                updated_verts.add(v)

    bm.normal_update()
    return len(updated_verts)
