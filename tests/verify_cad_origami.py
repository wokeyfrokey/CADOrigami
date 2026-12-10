"""
End-to-end headless Blender 5.3 verification test for CADOrigami.

Run via:
  blender --background --factory-startup --python tests/verify_cad_origami.py
"""

import math
import os
import sys
import tempfile
import zipfile
import importlib.util
import bpy
import bmesh


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMP_DIR = tempfile.mkdtemp(prefix="cad_origami_verify_")


def _load_bundled_wheels():
    wheels_dir = os.path.join(REPO_ROOT, "wheels")
    unpack_dir = os.path.join(TEMP_DIR, "wheels_site")
    os.makedirs(unpack_dir, exist_ok=True)
    if not os.path.isdir(wheels_dir):
        return
    for fname in sorted(os.listdir(wheels_dir)):
        if fname.endswith(".whl"):
            with zipfile.ZipFile(os.path.join(wheels_dir, fname), "r") as zf:
                zf.extractall(unpack_dir)
    if unpack_dir not in sys.path:
        sys.path.insert(0, unpack_dir)


def _load_cad_origami_package():
    spec = importlib.util.spec_from_file_location(
        "cad_origami",
        os.path.join(REPO_ROOT, "__init__.py"),
        submodule_search_locations=[REPO_ROOT],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cad_origami"] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_test_step_file(step_path):
    """Generates a real filleted hard-surface solid STEP file using OCCT."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone

    to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s
    box = BRepPrimAPI_MakeBox(40.0, 25.0, 15.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)

    exp = TopExp_Explorer(box, TopAbs_EDGE)
    edge_count = 0
    while exp.More():
        e = to_edge(exp.Current())
        if edge_count in (0, 2, 4, 6):
            fillet.Add(3.0, e)
        edge_count += 1
        exp.Next()

    fillet.Build()
    assert fillet.IsDone(), "BRepFilletAPI_MakeFillet failed"
    solid = fillet.Shape()

    writer = STEPControl_Writer()
    writer.Transfer(solid, STEPControl_AsIs)
    status = writer.Write(step_path)
    assert status == IFSelect_RetDone, f"STEPControl_Writer failed: {status}"


def _build_test_step_file_with_hole(step_path):
    """Writes a box with a through-cylinder, so the top/bottom faces have a hole."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone

    box = BRepPrimAPI_MakeBox(40.0, 25.0, 15.0).Shape()
    axis = gp_Ax2(gp_Pnt(20.0, 12.5, -1.0), gp_Dir(0.0, 0.0, 1.0))
    cyl = BRepPrimAPI_MakeCylinder(axis, 5.0, 17.0).Shape()
    cut = BRepAlgoAPI_Cut(box, cyl)
    cut.Build()
    assert cut.IsDone(), "BRepAlgoAPI_Cut failed"
    solid = cut.Shape()

    writer = STEPControl_Writer()
    writer.Transfer(solid, STEPControl_AsIs)
    status = writer.Write(step_path)
    assert status == IFSelect_RetDone, f"STEPControl_Writer failed: {status}"


def _build_sphere_cap_step_file(step_path):
    """Writes a spherical cap: R=20 sphere common with a 20x20 aperture box.

    The surviving spherical face is one 4-arc closed loop with G0 corners --
    the M2b Coons selection target. (A literal quarter-sphere has two boundary
    arcs, so it is not a 4-edge loop; this cap is the 4-arc fixture.)
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeBox
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.gp import gp_Pnt
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone

    sphere = BRepPrimAPI_MakeSphere(20.0).Shape()
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, -30.0, -10.0), 20.0, 60.0, 20.0).Shape()
    common = BRepAlgoAPI_Common(sphere, box)
    common.Build()
    assert common.IsDone(), "BRepAlgoAPI_Common failed"

    writer = STEPControl_Writer()
    writer.Transfer(common.Shape(), STEPControl_AsIs)
    status = writer.Write(step_path)
    assert status == IFSelect_RetDone, f"STEPControl_Writer failed: {status}"


def _build_pocket_step_file(step_path):
    """Writes a 40x25x15 block with a 10x9 pocket cut 5mm into the top face.

    The top planar face keeps its outer wire and gains an inner (pocket rim)
    wire, so it is ONE planar face with 8 boundary edges. Selecting the four rim
    edges is an interior region: the loop lies inside the face, is not the
    imported boundary, and fills only the pocket footprint. This is the first
    fixture where a committed region differs from what import already gives.
    """
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.gp import gp_Pnt
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone

    block = BRepPrimAPI_MakeBox(40.0, 25.0, 15.0).Shape()
    pocket = BRepPrimAPI_MakeBox(gp_Pnt(15.0, 8.0, 10.0), 10.0, 9.0, 10.0).Shape()
    cut = BRepAlgoAPI_Cut(block, pocket)
    cut.Build()
    assert cut.IsDone(), "BRepAlgoAPI_Cut failed"

    writer = STEPControl_Writer()
    writer.Transfer(cut.Shape(), STEPControl_AsIs)
    status = writer.Write(step_path)
    assert status == IFSelect_RetDone, f"STEPControl_Writer failed: {status}"


def _count_faces_on_edge(mesh, edge_points, tol):
    """Faces with at least two vertices on a CAD edge polyline.

    A boundary strip that a build allocates along one edge has both of its
    boundary vertices on that edge, so this is the per-edge segment count in
    the built topology.
    """
    pts = [(float(p.x), float(p.y), float(p.z)) for p in edge_points]

    def dist_to_edge(co):
        best = float("inf")
        for a, b in zip(pts, pts[1:]):
            dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            l2 = dx * dx + dy * dy + dz * dz
            if l2 <= 1e-18:
                d = math.dist((co.x, co.y, co.z), a)
            else:
                t = ((co.x - a[0]) * dx + (co.y - a[1]) * dy
                     + (co.z - a[2]) * dz) / l2
                t = max(0.0, min(1.0, t))
                q = (a[0] + t * dx, a[1] + t * dy, a[2] + t * dz)
                d = math.dist((co.x, co.y, co.z), q)
            best = min(best, d)
        return best

    on_edge = {i for i, v in enumerate(mesh.vertices)
               if dist_to_edge(v.co) <= tol}
    return sum(1 for poly in mesh.polygons
               if sum(1 for vi in poly.vertices if vi in on_edge) >= 2)


def run_all():
    _load_bundled_wheels()
    pkg = _load_cad_origami_package()

    # 1. Register extension cleanly
    pkg.register()
    assert hasattr(bpy.context.scene, "cad_origami"), "scene.cad_origami not registered"
    props = bpy.context.scene.cad_origami
    print("[PASS] 1. Registered cad_origami cleanly")

    # 2. Import STEP as authoritative CAD reference (no NURBS objects)
    step_path = os.path.join(TEMP_DIR, "filleted_block.step")
    _build_test_step_file(step_path)
    res = bpy.ops.cad_origami.import_step(filepath=step_path)
    assert res == {'FINISHED'}, f"import_step returned {res}"

    surf_patches = [p for p in props.patches if p.patch_type != 'CURVE']
    curve_patches = [p for p in props.patches if p.patch_type == 'CURVE']
    assert len(surf_patches) >= 8, f"Expected >= 8 CAD faces, got {len(surf_patches)}"
    assert len(curve_patches) >= 12, f"Expected >= 12 CAD edges, got {len(curve_patches)}"

    planar = [p for p in surf_patches if p.patch_type == 'PLANAR_FACE']
    fillets = [p for p in surf_patches if p.patch_type == 'FILLET']
    assert len(planar) >= 4, f"Expected >= 4 planar faces, got {len(planar)}"
    assert len(fillets) >= 2, f"Expected >= 2 fillet faces, got {len(fillets)}"

    # Verify no Blender NURBS conversion objects were created
    assert all(p.surface_object is None for p in surf_patches), "CAD reference import must not create NURBS surface objects"
    assert all(p.curve_object is None for p in curve_patches), "CAD reference import must not create NURBS curve objects"

    # Verify CAD reference cache + tessellation + BVH
    from cad_origami import cad_reference
    cache = cad_reference.get_cache()
    assert cache.shape is not None, "CAD reference shape missing"
    assert len(cache.faces) == len(surf_patches), "CAD face cache count mismatch"
    assert cache.bvh is not None, "CAD BVH missing"
    sample_face = next(iter(cache.faces.values()))
    assert len(sample_face.tri_coords) > 0 and len(sample_face.tri_indices) > 0, "CAD face tessellation missing"
    # Raycast pick should resolve a face
    center = sample_face.center
    origin = (center[0], center[1], center[2] + 1.0)
    direction = (0.0, 0.0, -1.0)
    hit = cache.raycast(origin, direction)
    assert hit is not None and int(hit['face_id']) in cache.faces, "BVH raycast did not resolve a CAD face"

    print(f"[PASS] 2. STEP CAD reference import: {len(surf_patches)} faces ({len(planar)} planar, {len(fillets)} fillets), {len(curve_patches)} edges, BVH pick OK")

    # 3. Patch selection, isolation, manual override, display modes
    bpy.ops.cad_origami.select_patches(mode='CURVE')
    assert any(p.selected and p.patch_type == 'CURVE' for p in props.patches)
    bpy.ops.cad_origami.select_patches(mode='FROM_ACTIVE')
    bpy.ops.cad_origami.isolate_patch(restore_all=False)
    assert props.is_isolated
    bpy.ops.cad_origami.isolate_patch(restore_all=True)
    assert not props.is_isolated

    orig_type = planar[0].patch_type
    bpy.ops.cad_origami.select_patches(mode='NONE')
    planar[0].selected = True
    bpy.ops.cad_origami.override_patch_type(new_type='CURVED_FACE')
    assert planar[0].patch_type == 'CURVED_FACE'
    bpy.ops.cad_origami.override_patch_type(new_type=orig_type)
    assert planar[0].patch_type == orig_type

    for mode in ('CAD_REFERENCE', 'LIVE_PREVIEW', 'BOTH'):
        props.display_mode = mode
    print("[PASS] 3. Patch selection/isolation/override + display modes")

    # 4. Patch-aware quad remesher (CAD reference boundaries)
    props.fillet_segments = 3
    props.quad_density = 4
    res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res == {'FINISHED'}
    retopo_obj = props.retopo_object
    assert retopo_obj is not None and retopo_obj.type == 'MESH'
    assert props.stat_quads > 0, f"Expected quads > 0, got {props.stat_quads}"
    assert props.stat_non_manifold == 0, f"Unexpected non-manifold edges: {props.stat_non_manifold}"
    print(f"[PASS] 4. Patch-aware remesh: {props.stat_quads} quads, {props.stat_tris} tris, {props.stat_ngons} ngons, max_dev={props.stat_max_dev_mm:.4f}mm")

    # 4b. P0 additive rebuild: face INT layers must survive a mesh->bmesh
    # round-trip, including the uniform-value (single-patch) and all-zero
    # (patch 0 / layer default) cases this depends on.
    rt_me = bpy.data.meshes.new("p0_layer_roundtrip")
    rt_bm = bmesh.new()
    va = rt_bm.verts.new((0.0, 0.0, 0.0))
    vb = rt_bm.verts.new((1.0, 0.0, 0.0))
    vc = rt_bm.verts.new((1.0, 1.0, 0.0))
    vd = rt_bm.verts.new((0.0, 1.0, 0.0))
    rt_bm.faces.new((va, vb, vc))
    rt_bm.faces.new((va, vc, vd))
    rt_lay = rt_bm.faces.layers.int.new("cad_origami_patch_id")
    for f in rt_bm.faces:
        f[rt_lay] = 0
    rt_bm.to_mesh(rt_me)
    rt_bm.free()
    rt_bm2 = bmesh.new()
    rt_bm2.from_mesh(rt_me)
    rt_lay2 = rt_bm2.faces.layers.int.get("cad_origami_patch_id")
    assert rt_lay2 is not None and all(f[rt_lay2] == 0 for f in rt_bm2.faces), \
        "uniform INT face layer lost across to_mesh/from_mesh round-trip"
    rt_bm2.free()
    bpy.data.meshes.remove(rt_me)
    print("[PASS] 4b. Face INT layer reifies across from_mesh round-trip (uniform/zero case)")

    # 4c. Determinism: chain collection must not depend on bmesh allocation /
    # creation order. Rebuild the step-4 mesh twice -- one copy with vertices
    # and faces in reverse creation order -- run the same easing, and require an
    # identical chain decomposition and identical coordinates. Catches the
    # id()-ordered set iteration that let one extra (read-only) validate call
    # shift eased geometry, max_dev and the flipped-face count.
    # Post-fix stable baseline (step 6, includes the remove of the extra
    # validate at 5a): flipped=2, max_dev=0.1994mm, status=FAIL_INTEGRITY --
    # identical with or without an extra read-only validate_retopo().
    from cad_origami import flow_tools as ft

    def _ease_rebuilt(mesh, reverse_order):
        bm_g = bmesh.new()
        n = len(mesh.vertices)
        idx_order = list(range(n))
        if reverse_order:
            idx_order.reverse()
        vmap = [None] * n
        for i in idx_order:
            vmap[i] = bm_g.verts.new(mesh.vertices[i].co)
        # A fresh bmesh has no layers, so recreate the face-int patch layer and
        # copy values from the source mesh's attribute by original face index.
        lay = bm_g.faces.layers.int.new("cad_origami_patch_id")
        patch_attr = mesh.attributes.get("cad_origami_patch_id")
        assert patch_attr is not None, "patch id attribute missing on step-4 mesh"
        poly_order = list(range(len(mesh.polygons)))
        if reverse_order:
            poly_order.reverse()
        for pi in poly_order:
            p = mesh.polygons[pi]
            f = bm_g.faces.new([vmap[i] for i in p.vertices])
            f[lay] = int(patch_attr.data[pi].value)
        bm_g.verts.ensure_lookup_table()
        bm_g.edges.ensure_lookup_table()
        edges = [e for e in bm_g.edges if len(e.link_faces) == 2
                 and int(e.link_faces[0][lay]) != int(e.link_faces[1][lay])]
        assert edges, "no patch-transition edges found on the step-4 mesh"
        chains = ft.collect_ordered_edge_chains(bm_g, edges)
        # Canonical per-chain signature: order of chains and traversal
        # direction must not matter, only which vertices form a chain.
        sig = sorted(
            tuple(sorted(tuple(round(c, 6) for c in v.co) for v in verts))
            for verts, _closed in chains
        )
        moved = ft.ease_edge_chains(
            bm_g, edges, strength=0.5, tension=0.0, curvature_blend=0.5,
            iterations=2, preserve_boundaries=True, snap_strength=0.0,
        )
        coords = [tuple(round(c, 9) for c in vmap[i].co) for i in range(n)]
        bm_g.free()
        return sig, moved, coords

    sig_a, moved_a, coords_a = _ease_rebuilt(retopo_obj.data, False)
    sig_b, moved_b, coords_b = _ease_rebuilt(retopo_obj.data, True)
    assert moved_a > 0, "determinism probe eased no vertices"
    assert sig_a == sig_b, (
        "ease_edge_chains chain decomposition depends on bmesh creation order: "
        f"{len(sig_a)} chains vs {len(sig_b)} chains"
    )
    drift = max(
        abs(coords_a[i][k] - coords_b[i][k])
        for i in range(len(coords_a)) for k in range(3)
    )
    assert drift <= 1e-6, (
        f"ease_edge_chains depends on bmesh creation/allocation order: "
        f"max coord drift {drift:.3e} between identical meshes"
    )
    print(f"[PASS] 4c. Edge-chain easing is allocation-order independent (drift {drift:.1e}, {moved_a} verts moved)")

    # 4d. Adversarial Gap B: a sibling that appends a face and then raises must
    # be rolled back, so the FAILED patch leaves no geometry, and the run is
    # byte-for-byte the same as if the patch had produced nothing at all.
    #
    # Weld couples neighbouring patches, so "other patches unchanged vs a full
    # successful run" is the wrong invariant -- a missing patch legitimately
    # changes remove_doubles outcomes. The right baseline is a run where the
    # target produces nothing (all three routes skip): the injected raise must
    # be indistinguishable from that skip. Against pre-M0 remesher.py the
    # injection escapes the operator entirely, so this fails at the operator
    # call, and the failed patch keeps geometry.
    from cad_origami import remesher as rm

    def _count_by_patch(mesh):
        bmc = bmesh.new()
        bmc.from_mesh(mesh)
        layc = bmc.faces.layers.int.get("cad_origami_patch_id")
        counts = {}
        for fc in bmc.faces:
            pid = int(fc[layc]) if layc is not None else -1
            counts[pid] = counts.get(pid, 0) + 1
        bmc.free()
        return counts

    before = _count_by_patch(retopo_obj.data)
    target_fail = max(pid for pid in before if pid >= 0)

    orig_planar = rm._remesh_planar_patch
    orig_coons = rm._remesh_4edge_coons_patch
    orig_nurbs = rm._remesh_nurbs_uv_grid
    fired = {"n": 0}

    def _skip_target(fn):
        def wrapper(bm, patch_item, *args, **kwargs):
            if int(patch_item.patch_id) == target_fail:
                return 0
            return fn(bm, patch_item, *args, **kwargs)
        return wrapper

    def _boom_nurbs(bm, patch_item, *args, **kwargs):
        if int(patch_item.patch_id) == target_fail and fired["n"] == 0:
            fired["n"] = 1
            lay = bm.faces.layers.int.get("cad_origami_patch_id")
            tri = [
                bm.verts.new((0.0, 0.0, 0.0)),
                bm.verts.new((1.0, 0.0, 0.0)),
                bm.verts.new((0.0, 1.0, 0.0)),
            ]
            fc = bm.faces.new(tri)
            if lay is not None:
                fc[lay] = target_fail
            raise RuntimeError("injected mid-generation failure")
        return orig_nurbs(bm, patch_item, *args, **kwargs)

    def _run_with(planar, coons, nurbs):
        rm._remesh_planar_patch = planar
        rm._remesh_4edge_coons_patch = coons
        rm._remesh_nurbs_uv_grid = nurbs
        raised = None
        try:
            try:
                res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
                assert res == {'FINISHED'}, res
            except RuntimeError as exc:
                raised = exc
        finally:
            rm._remesh_planar_patch = orig_planar
            rm._remesh_4edge_coons_patch = orig_coons
            rm._remesh_nurbs_uv_grid = orig_nurbs
        mesh = props.retopo_object.data
        return raised, _count_by_patch(mesh), len(mesh.vertices)

    # Baseline: the target patch produces nothing, no exception.
    base_raised, base_counts, base_verts = _run_with(
        _skip_target(orig_planar), _skip_target(orig_coons), _skip_target(orig_nurbs)
    )
    assert base_raised is None, f"skip baseline raised unexpectedly: {base_raised!r}"
    assert base_counts.get(target_fail, 0) == 0, "skip baseline produced target geometry"

    # Injection: same skip, but the NURBS route appends a face then raises.
    raised, after, after_verts = _run_with(
        _skip_target(orig_planar), _skip_target(orig_coons), _boom_nurbs
    )

    assert fired["n"] == 1, "adversarial injection never reached the target patch"
    assert raised is None, (
        f"remesh_patches propagated a per-patch failure instead of containing it: {raised!r}"
    )
    assert after.get(target_fail, 0) == 0, (
        f"FAILED patch {target_fail} kept {after.get(target_fail, 0)} faces after "
        f"a mid-generation raise"
    )
    diff = {
        pid: (base_counts.get(pid, 0), after.get(pid, 0))
        for pid in set(base_counts) | set(after)
        if base_counts.get(pid, 0) != after.get(pid, 0)
    }
    assert not diff, (
        f"rollback did not restore the pre-sibling state; counts differ {diff}"
    )
    assert after_verts == base_verts, (
        f"rollback left {after_verts - base_verts} extra verts behind"
    )
    failed_item = next(p for p in props.patches if int(p.patch_id) == target_fail)
    assert failed_item.resolve_status == 'FAILED', (
        f"failed patch status is {failed_item.resolve_status!r}, expected 'FAILED'"
    )
    assert failed_item.resolve_strategy == 'NONE'
    assert "injected mid-generation failure" in failed_item.resolve_reason, (
        f"failed patch reason lost the cause: {failed_item.resolve_reason!r}"
    )

    # Restore a full mesh so later steps see every patch regenerated. Rebuild
    # from empty: additive remeshes are history-dependent (they weld against
    # surviving boundary verts), so the adversarial runs above would otherwise
    # leave a different, arbitrary starting mesh for steps 5/6.
    props.retopo_object.data.clear_geometry()
    res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res == {'FINISHED'}, res
    restored = _count_by_patch(props.retopo_object.data)
    assert restored.get(target_fail, 0) > 0, "restore remesh did not regenerate the failed patch"
    print(f"[PASS] 4d. Mid-generation failure contained (patch {target_fail}: 0 faces, "
          f"FAILED, mesh identical to skip baseline)")

    # Snapshot the healthy full mesh: 4f/4h rebuild from an empty mesh for a
    # controlled comparison, and later steps (5, 5a, 6) must see the same
    # starting state they saw before those tests existed.
    mesh_snapshot = props.retopo_object.data.copy()

    # 4e. Diag schema and the resolve_* write pass. The operator returns only
    # FINISHED, so call the API directly to inspect the twelve-key diags, then
    # assert the persisted patch rows match them.
    import json
    import subprocess
    import shutil
    from cad_origami import diagnostics as dg

    api = rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    diags = api.get("patch_diags")
    assert isinstance(diags, dict) and diags, "remesh_patches returned no patch_diags"
    expected_keys = set(dg.SCHEMA_KEYS_V1)
    assert len(dg.SCHEMA_KEYS_V1) == 12, "SCHEMA_KEYS_V1 must stay at twelve keys"
    for pid, diag in diags.items():
        assert set(diag) == expected_keys, (
            f"patch {pid} diag keys drifted: extra={sorted(set(diag) - expected_keys)} "
            f"missing={sorted(expected_keys - set(diag))}"
        )
        assert isinstance(pid, int) and isinstance(diag["patch_id"], int)
        assert isinstance(diag["faces_created"], int) and diag["faces_created"] >= 0
        assert isinstance(diag["ngons"], int) and diag["ngons"] >= 0
        assert diag["status"] in dg.RESOLVE_STATUSES, diag["status"]
        assert diag["strategy"] in dg.RESOLVE_STRATEGIES, diag["strategy"]
        assert 0.0 <= float(diag["score"]) <= 1.0, diag["score"]
        assert 0.0 <= float(diag["dev_score"]) <= 1.0
        assert 0.0 <= float(diag["topology_score"]) <= 1.0
        assert isinstance(diag["reason"], str)

        item = next(p for p in props.patches if int(p.patch_id) == pid)
        assert item.resolve_status == diag["status"], (
            f"patch {pid} row status {item.resolve_status!r} != diag {diag['status']!r}"
        )
        assert item.resolve_strategy == diag["strategy"]
        assert abs(float(item.resolve_score) - float(diag["score"])) < 1e-6
        quality = json.loads(item.resolve_quality)
        assert set(quality) == {
            "dev_mm", "dev_score", "topology_score", "faces_created", "ngons", "score"
        }, f"quality JSON schema drifted: {sorted(quality)}"
        assert int(quality["faces_created"]) == int(diag["faces_created"])
    assert any(d["strategy"] != 'NONE' for d in diags.values()), (
        "no patch resolved to a strategy; the resolve write pass never ran with geometry"
    )
    print(f"[PASS] 4e. Diags: {len(diags)} patches, exactly 12 keys, rows match ("
          f"OK={sum(1 for d in diags.values() if d['status'] == 'OK')}, "
          f"FALLBACK={sum(1 for d in diags.values() if d['status'] == 'FALLBACK')}, "
          f"FAILED={sum(1 for d in diags.values() if d['status'] == 'FAILED')})")

    # 4f. Gap A: a malformed edge_ids list on one patch must not abort the run.
    # Pre-M0 the pre-sample loop's int(eid) was outside every try, so this
    # raised ValueError and killed the operator.
    #
    # A remesh is additive against the surviving boundary verts, so two
    # consecutive runs are not a controlled comparison: each variant starts
    # from an empty retopo mesh, which makes the only variable the edge_ids
    # text. (Weld couples neighbours, so the exact-mesh comparison is against
    # the empty-list baseline, not against the full pre-run mesh.)
    others_before = {pid: n for pid, n in _count_by_patch(props.retopo_object.data).items()
                     if pid != target_fail}
    victim_pid = min(others_before)
    victim = next(p for p in props.patches if int(p.patch_id) == victim_pid)
    saved_eids = victim.edge_ids

    def _remesh_capture(eids_text):
        victim.edge_ids = eids_text
        try:
            props.retopo_object.data.clear_geometry()
            api = rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
        finally:
            victim.edge_ids = saved_eids
        mesh = props.retopo_object.data
        vd = api["patch_diags"].get(victim_pid, {})
        assert vd.get("strategy") != 'NONE', (
            f"victim patch {victim_pid} generated nothing; scenario is not exercising Gap A"
        )
        return _count_by_patch(mesh), len(mesh.vertices)

    base_counts_e, base_verts_e = _remesh_capture('[]')
    bad_counts, bad_verts = _remesh_capture('["not-an-edge-id"]')
    diff_e = {
        pid: (base_counts_e.get(pid, 0), bad_counts.get(pid, 0))
        for pid in set(base_counts_e) | set(bad_counts)
        if base_counts_e.get(pid, 0) != bad_counts.get(pid, 0)
    }
    assert not diff_e, (
        f"malformed edge_ids diverged from the empty-list baseline: {diff_e}"
    )
    assert bad_verts == base_verts_e, (
        f"malformed edge_ids left {bad_verts - base_verts_e} extra verts"
    )
    assert sum(bad_counts.values()) > 0, "malformed edge_ids left the mesh empty"

    props.retopo_object.data.clear_geometry()
    res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res == {'FINISHED'}, res
    restored_ok = _count_by_patch(props.retopo_object.data)
    assert restored_ok.get(victim_pid, 0) > 0, "restore remesh did not regenerate the victim patch"
    print(f"[PASS] 4f. Malformed edge_ids contained (patch {victim_pid}: identical to empty-list baseline)")

    # 4g. diagnostics.py must import without Blender. It is loaded by
    # properties.py at addon registration and by this suite in isolation; a
    # transitive `from . import <bpy module>` would break both. Probe the file
    # directly from a bare CPython so the package __init__ (which imports bpy)
    # is not executed.
    bare_python = None
    for cand in ("python", "python3", "py"):
        bare_python = shutil.which(cand)
        if bare_python:
            break
    assert bare_python, "no bare CPython found on PATH; standalone diagnostics import unverified"
    diag_py = os.path.join(REPO_ROOT, "diagnostics.py")
    probe = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('diag_probe', r'%s')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "assert len(m.SCHEMA_KEYS_V1) == 12\n"
        "assert 'bpy' not in sys.modules and 'bmesh' not in sys.modules\n"
        "assert m.make_diag(patch_id=1, patch_type='PLANAR_FACE')['status'] == 'FAILED'\n"
        "print('DIAG_STANDALONE_OK')\n" % diag_py
    )
    proc = subprocess.run([bare_python, "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0 and "DIAG_STANDALONE_OK" in proc.stdout, (
        f"diagnostics.py is not importable without bpy: {proc.stderr.strip() or proc.stdout.strip()}"
    )
    print("[PASS] 4g. diagnostics.py imports in bare CPython (no bpy/bmesh)")

    # 4h. Zero-with-partial, the live Gap B shape: `_remesh_planar_patch` has
    # its own `except Exception` that zeroes its count but leaves the faces it
    # already appended. The route must report 0 after appending, be rolled
    # back, fall back, and surface FALLBACK. Pre-M0 this was silent: the
    # swallow lived inside the sibling, the NURBS fallback succeeded, and no
    # record of the dead primary route survived.
    planar_pid = next(
        (pid for pid, d in diags.items() if d["strategy"] == 'PLANAR'), None
    )
    assert planar_pid is not None, "no planar-generated patch to exercise the partial-return path"
    marker = (1.0, 0.0, 0.0)  # 1 m from CAD origin, far outside this 40mm part
    orig_planar2 = rm._remesh_planar_patch
    injected = {"n": 0}

    def _partial_planar(bm, patch_item, *args, **kwargs):
        if int(patch_item.patch_id) == planar_pid and injected["n"] == 0:
            injected["n"] = 1
            lay = bm.faces.layers.int.get("cad_origami_patch_id")
            vs = [bm.verts.new(c) for c in ((0.0, 0.0, 0.0), marker, (0.0, 1.0, 0.0))]
            fc = bm.faces.new(vs)
            if lay is not None:
                fc[lay] = planar_pid
            return 0  # partial faces appended, count zeroed -- the live bug shape
        return orig_planar2(bm, patch_item, *args, **kwargs)

    rm._remesh_planar_patch = _partial_planar
    try:
        props.retopo_object.data.clear_geometry()
        api2 = rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    finally:
        rm._remesh_planar_patch = orig_planar2

    assert injected["n"] == 1, "partial-return injection never reached the planar route"
    d2 = api2["patch_diags"][planar_pid]
    assert d2["status"] == 'FALLBACK', (
        f"swallowed primary-route failure surfaced as {d2['status']!r}, expected FALLBACK"
    )
    assert d2["strategy"] == 'NURBS_UV'
    assert "primary route" in d2["reason"], d2["reason"]
    leftovers = [
        v for v in props.retopo_object.data.vertices
        if ((v.co[0] - marker[0]) ** 2 + (v.co[1] - marker[1]) ** 2
            + (v.co[2] - marker[2]) ** 2) < 0.25
    ]
    assert not leftovers, (
        f"{len(leftovers)} verts of the partial planar attempt survived rollback"
    )
    print(f"[PASS] 4h. Partial-return primary route rolled back, FALLBACK visible "
          f"(patch {planar_pid})")

    # 4i. Hole-fill regression. The old `_remesh_planar_patch` swallowed every
    # exception and then built ONE face from the outer loop only, discarding
    # `inner_loops_3d` -- silently filling a hole. M1 removes the swallow and
    # the n-gon fallback, so a planner failure must propagate and leave zero
    # faces. This is the case the existing STEP cannot exercise (it has no
    # holes); the patch is constructed in-memory.
    from types import SimpleNamespace
    from mathutils import Vector

    def _holed_planar_input():
        bm_h = bmesh.new()
        pl_h = bm_h.faces.layers.int.new("cad_origami_patch_id")
        ptl_h = bm_h.faces.layers.int.new("cad_origami_patch_type")
        # Closed chains: the closing point repeats the first point, matching
        # what `_chain_edge_polylines` produces (the last segment ends at the
        # chain start).
        outer = [Vector((0, 0, 0)), Vector((2, 0, 0)), Vector((2, 2, 0)),
                 Vector((0, 2, 0)), Vector((0, 0, 0))]
        inner = [Vector((0.5, 0.5, 0)), Vector((1.5, 0.5, 0)),
                 Vector((1.5, 1.5, 0)), Vector((0.5, 1.5, 0)), Vector((0.5, 0.5, 0))]
        loops_h = [[(outer, False)], [(inner, False)]]
        return bm_h, loops_h, pl_h, ptl_h

    hole_item = SimpleNamespace(
        center=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
        tangent=(1.0, 0.0, 0.0), patch_id=0, patch_type='PLANAR_FACE',
    )
    hole_settings = SimpleNamespace(
        scale_factor=0.001, hole_collar=False, relax_iterations=2,
        surface_snap_strength=0.0,
    )
    orig_planner = rm.topology.select_and_build_planar_topology

    def _raise_planner(*_a, **_k):
        raise RuntimeError("injected planner failure")

    bm_h, loops_h, pl_h, ptl_h = _holed_planar_input()
    rm.topology.select_and_build_planar_topology = _raise_planner
    try:
        hole_exc = None
        try:
            rm._remesh_planar_patch(
                bm_h, hole_item, loops_h, None, hole_settings, pl_h, ptl_h, 0
            )
        except Exception as exc:
            hole_exc = exc
    finally:
        rm.topology.select_and_build_planar_topology = orig_planner
    assert hole_exc is not None, (
        "_remesh_planar_patch swallowed the planner failure instead of raising"
    )
    assert len(bm_h.faces) == 0, (
        f"planar route fell back to an outer-only face, filling the hole "
        f"({len(bm_h.faces)} face(s))"
    )
    bm_h.free()
    print("[PASS] 4i. Hole-fill regression: planner failure propagates, no fallback face")

    # 4j. Seam finish-on-anchor. Two analytic planes (z=0, x=0) share a vertex
    # that starts off both. The old `acc / hits` average leaves it between the
    # two trimmed extensions (0.1 off each plane); the fix must land it on the
    # anchor patch within the seam tolerance.
    from mathutils import Matrix

    class _FakeTwoPlaneCache:
        def project_point(self, co, patch_id=None, max_dist=1e9):
            co = Vector(co)
            if patch_id == 0:
                return Vector((co.x, co.y, 0.0)), Vector((0.0, 0.0, 1.0)), abs(co.z), 0
            if patch_id == 1:
                return Vector((0.0, co.y, co.z)), Vector((1.0, 0.0, 0.0)), abs(co.x), 1
            if patch_id is None:
                d0, d1 = abs(co.z), abs(co.x)
                return self.project_point(co, 0 if d0 <= d1 else 1)
            return None

        def sample_patch_surface(self, patch_id, co, strength=1.0):
            res = self.project_point(co, patch_id)
            if res is None:
                return Vector(co), Vector((0.0, 0.0, 1.0)), 0.0
            snapped, norm, dist, _ = res
            return Vector(co).lerp(snapped, strength), norm, dist

    bm_seam = bmesh.new()
    lay_seam = bm_seam.faces.layers.int.new("cad_origami_patch_id")
    s_a0 = bm_seam.verts.new((0.0, 0.0, 0.0))
    s_a1 = bm_seam.verts.new((1.0, 0.0, 0.0))
    s_a2 = bm_seam.verts.new((1.0, 1.0, 0.0))
    s_a3 = bm_seam.verts.new((0.0, 1.0, 0.0))
    sf0 = bm_seam.faces.new((s_a0, s_a1, s_a2, s_a3))
    sf0[lay_seam] = 0
    s_b2 = bm_seam.verts.new((0.0, 0.0, 1.0))
    s_b3 = bm_seam.verts.new((0.0, 1.0, 1.0))
    sf1 = bm_seam.faces.new((s_a0, s_b2, s_b3, s_a3))
    sf1[lay_seam] = 1
    # The shared seam vertex starts a hair off both planes (within the seam
    # construction tolerance, which is where finish-on-anchor applies).
    _seam_off = 0.6 * ft.SEAM_SNAP_TOL_MM * props.scale_factor
    s_a0.co = Vector((_seam_off, 0.5, _seam_off))
    seam_cache = _FakeTwoPlaneCache()
    ft._snap_vertex(
        s_a0, Matrix.Identity(4), Matrix.Identity(4), seam_cache, lay_seam, 1.0
    )
    on_plane = min(abs(s_a0.co.x), abs(s_a0.co.z))
    assert on_plane < 1e-9, (
        f"seam vertex is {on_plane:.3e} off both incident planes; it was averaged, "
        f"not finished on an anchor ({tuple(round(c, 8) for c in s_a0.co)})"
    )
    bm_seam.free()

    # Constant ordering: at factory defaults the seam construction tolerance
    # must be smaller than the validation reporting band, or resolve_score
    # would start reporting the seam fix as a regression. This is a design
    # assertion about defaults, not a live value (users may tighten validation).
    dev_default = props.bl_rna.properties['validation_dev_tol_mm'].default
    assert ft.SEAM_SNAP_TOL_MM < dev_default, (
        f"SEAM_SNAP_TOL_MM ({ft.SEAM_SNAP_TOL_MM}) must stay below the default "
        f"validation_dev_tol_mm ({dev_default})"
    )
    print(f"[PASS] 4j. Seam finish-on-anchor (on-plane error {on_plane:.1e}, "
          f"seam tol {ft.SEAM_SNAP_TOL_MM}mm < dev tol {dev_default}mm)")

    # 4k. Dispatch truth table: a UV fallback is only safe when the planar
    # patch is a single closed chain (no hole, no open boundary).
    ch_closed = [([Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((1, 1, 0)),
                   Vector((0, 0, 0))], False)]
    ch_open = [([Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((1, 1, 0))], False)]
    assert rm._chain_is_closed(ch_closed) and not rm._chain_is_closed(ch_open)
    assert rm._patch_rejects_fallback([ch_closed], 'PLANAR_FACE') is False
    assert rm._patch_rejects_fallback([ch_closed, ch_closed], 'PLANAR_FACE') is True
    assert rm._patch_rejects_fallback([ch_open], 'PLANAR_FACE') is True
    assert rm._patch_rejects_fallback([ch_open], 'CURVED_FACE') is False

    outer_loop = [([Vector((0, 0, 0)), Vector((2, 0, 0)), Vector((2, 2, 0)),
                    Vector((0, 2, 0)), Vector((0, 0, 0))], False)]
    inner_ok_loop = [([Vector((0.5, 0.5, 0)), Vector((1.5, 0.5, 0)),
                       Vector((1.5, 1.5, 0)), Vector((0.5, 1.5, 0)),
                       Vector((0.5, 0.5, 0))], False)]
    inner_out_loop = [([Vector((3, 3, 0)), Vector((4, 3, 0)), Vector((4, 4, 0)),
                        Vector((3, 3, 0))], False)]
    assert rm._planar_topology_rejection([outer_loop, inner_ok_loop], hole_item) is None
    rej_out = rm._planar_topology_rejection([outer_loop, inner_out_loop], hole_item)
    assert rej_out is not None and "outside" in rej_out, rej_out
    rej_open = rm._planar_topology_rejection([ch_open], hole_item)
    assert rej_open is not None and "open" in rej_open, rej_open
    print("[PASS] 4k. Dispatch truth table: fallback eligibility + containment rejection")

    # 4m. Planner-raise integration (hole-free): the planar primary raises, the
    # UV grid rescues it, and the row surfaces FALLBACK with the cause.
    target_planar_pid = planar_pid
    orig_planar_m = rm._remesh_planar_patch
    fired_m = {"n": 0}

    def _boom_planar(bm, patch_item, *args, **kwargs):
        if int(patch_item.patch_id) == target_planar_pid and fired_m["n"] == 0:
            fired_m["n"] = 1
            raise RuntimeError("injected planar planner failure")
        return orig_planar_m(bm, patch_item, *args, **kwargs)

    rm._remesh_planar_patch = _boom_planar
    try:
        props.retopo_object.data.clear_geometry()
        api_m = rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    finally:
        rm._remesh_planar_patch = orig_planar_m
    assert fired_m["n"] == 1, "planner-raise injection never reached the planar route"
    diag_m = api_m["patch_diags"][target_planar_pid]
    assert diag_m["status"] == 'FALLBACK', (
        f"hole-free planner raise resolved as {diag_m['status']!r}, expected FALLBACK"
    )
    assert diag_m["strategy"] == 'NURBS_UV'
    assert diag_m["faces_created"] > 0
    assert "injected planar planner failure" in diag_m["reason"], diag_m["reason"]
    print(f"[PASS] 4m. Hole-free planner raise -> FALLBACK (patch {target_planar_pid}, "
          f"{diag_m['faces_created']} UV faces, cause recorded)")

    # 4n. Conjunction gate: an unbuilt patch plus an open boundary is
    # FAIL_INCOMPLETE. Delete one patch's faces and mark its row unbuilt, then
    # validate. The same open boundary alone (unbuilt_patches == 0) is not
    # enough -- that is the intentional-open-surface workflow.
    from cad_origami import validation as val_mod

    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    gate_item = next(p for p in props.patches if int(p.patch_id) == target_planar_pid)
    gate_saved_status = gate_item.resolve_status
    bm_gate = bmesh.new()
    bm_gate.from_mesh(props.retopo_object.data)
    lay_gate = bm_gate.faces.layers.int.get("cad_origami_patch_id")
    doomed = [f for f in bm_gate.faces if int(f[lay_gate]) == target_planar_pid]
    assert doomed, "gate probe found no faces to delete for the target patch"
    bmesh.ops.delete(bm_gate, geom=doomed, context='FACES')
    bm_gate.to_mesh(props.retopo_object.data)
    bm_gate.free()
    props.retopo_object.data.update()
    gate_item.resolve_status = 'FAILED'
    rep_gate = val_mod.validate_retopo_mesh(bpy.context, props.retopo_object, props)
    assert rep_gate.unbuilt_patches >= 1, rep_gate.unbuilt_patches
    assert rep_gate.open_edges > 0, rep_gate.open_edges
    assert rep_gate.status == 'FAIL_INCOMPLETE', (
        f"unbuilt patch + open boundary reported {rep_gate.status!r}, "
        f"expected FAIL_INCOMPLETE"
    )
    # Open boundary alone, no unbuilt patch: the conjunction must not fire.
    gate_item.resolve_status = gate_saved_status
    rep_open = val_mod.validate_retopo_mesh(bpy.context, props.retopo_object, props)
    assert rep_open.unbuilt_patches == 0
    assert rep_open.status != 'FAIL_INCOMPLETE', (
        "open boundary alone must not be FAIL_INCOMPLETE (intentional surface workflow)"
    )
    print(f"[PASS] 4n. Conjunction gate: unbuilt+open -> FAIL_INCOMPLETE; "
          f"open alone -> {rep_open.status}")

    # 4o. M2a region assembly (pure functions; no build path). These are the
    # states the overlay must make visible: tangent chain growth vs corner
    # break, branch rejection, open selection with a measured gap, self-
    # intersection, single closed-edge loops, seam propagation, and the ready
    # rectangle. No scene state is touched.
    import inspect
    from cad_origami import classifier as _clf

    def _edge(pts, role='FEATURE_CURVE', pids=(0,)):
        return {
            "points": [Vector(p) for p in pts],
            "role": role,
            "patch_ids": [int(p) for p in pids],
        }

    # Single source for the G1 threshold: the classifier's existing cos_tol.
    assert rm.CHAIN_TANGENT_COS == 0.985, rm.CHAIN_TANGENT_COS
    assert _clf.G1_COS_TOL == 0.985, _clf.G1_COS_TOL
    assert inspect.signature(_clf.classify_edge_role).parameters["cos_tol"].default is _clf.G1_COS_TOL, (
        "classify_edge_role must default to the shared G1_COS_TOL constant, not a literal"
    )

    # Tangent join vs corner break.
    grow = {
        0: _edge([(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
        1: _edge([(2, 0, 0), (3, 0, 0), (4, 0, 0)]),
    }
    assert sorted(rm.select_chain_from_edge(0, grow)) == [0, 1], (
        "collinear edges did not grow into one chain"
    )
    grow[1] = _edge([(2, 0, 0), (2, 2, 0), (2, 3, 0)])
    assert rm.select_chain_from_edge(0, grow) == [0], (
        "a perpendicular corner was grown through instead of breaking the chain"
    )

    # Role short-circuit: classifier-declared tangent edges join even when the
    # sampled chords meet at an angle (both roles are G1-class).
    grow[0] = _edge([(0, 0, 0), (1, 0, 0), (2, 0, 0)], role="GUIDE_CURVE")
    grow[1] = _edge([(2, 0, 0), (2, 2, 0)], role="FILLET_TANGENT_CURVE")
    assert sorted(rm.select_chain_from_edge(0, grow)) == [0, 1], (
        "G1-class roles did not short-circuit the tangent test"
    )

    # Branch: three edges at one vertex.
    branch = {
        0: _edge([(0, 1, 0), (1, 1, 0)]),
        1: _edge([(1, 1, 0), (2, 1, 0)]),
        2: _edge([(1, 1, 0), (1, 0, 0)]),
    }
    b_branch = rm.assemble_region([0, 1, 2], branch)
    assert b_branch.status == "JUNCTION", b_branch.status
    assert b_branch.markers, "junction reported without a marker point"

    # Open selection: two open ends, gap measured between them.
    open_sel = {
        0: _edge([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]),
        1: _edge([(2.0, 0.0, 0.0), (2.0, 1.0, 0.0)]),
        2: _edge([(2.0, 1.0, 0.0), (0.1, 1.0, 0.0)]),
    }
    b_open = rm.assemble_region([0, 1, 2], open_sel, unit_scale=1.0)
    assert b_open.status == "OPEN", b_open.status
    expected_gap = ((0.0 - 0.1) ** 2 + (0.0 - 1.0) ** 2) ** 0.5
    assert abs(b_open.gap_mm - expected_gap) < 1e-4, (b_open.gap_mm, expected_gap)
    assert "gap" in b_open.reason, b_open.reason

    # Bow-tie: closed and degree-2, but the boundary crosses itself.
    bowtie = {
        0: _edge([(0, 0, 0), (2, 2, 0)]),
        1: _edge([(2, 2, 0), (2, 0, 0)]),
        2: _edge([(2, 0, 0), (0, 2, 0)]),
        3: _edge([(0, 2, 0), (0, 0, 0)]),
    }
    b_bow = rm.assemble_region([0, 1, 2, 3], bowtie)
    assert b_bow.status == "SELF_INTERSECT", b_bow.status

    # A single closed edge is a loop, not a region; its one-patch adjacency
    # makes it a seam-class edge and that flag must propagate.
    loop = {0: _edge([(0, 0, 0), (1, 0, 0), (0.5, 1, 0), (0, 0, 0)],
                     role="BOUNDARY_CURVE", pids=(0,))}
    assert rm.edge_is_seam(loop[0], 1e-4) is True
    assert rm.edge_is_seam(_edge([(0, 0, 0), (1, 0, 0)], pids=(0, 1)), 1e-4) is False
    b_loop = rm.assemble_region([0], loop)
    assert b_loop.status == "LOOP", b_loop.status
    assert b_loop.seam_used is True

    # Ready rectangle on one face.
    rect = {
        0: _edge([(0, 0, 0), (2, 0, 0)], pids=(3,)),
        1: _edge([(2, 0, 0), (2, 1, 0)], pids=(3,)),
        2: _edge([(2, 1, 0), (0, 1, 0)], pids=(3,)),
        3: _edge([(0, 1, 0), (0, 0, 0)], pids=(3,)),
    }
    b_ready = rm.assemble_region([0, 1, 2, 3], rect,
                                 patch_types={3: 'PLANAR_FACE'})
    assert b_ready.status == "READY", (b_ready.status, b_ready.reason)
    assert len(b_ready.corners) == 4, len(b_ready.corners)
    assert b_ready.owner_patch_id == 3
    assert b_ready.gap_mm == 0.0
    assert b_ready.seam_used is False
    assert len(b_ready.points_2d) >= 5, "ready region is not a closed 2D loop"

    # Multi-face: the patch-id intersection is empty.
    multi = {
        0: _edge([(0, 0, 0), (2, 0, 0)], pids=(0, 1)),
        1: _edge([(2, 0, 0), (2, 1, 0)], pids=(1,)),
        2: _edge([(2, 1, 0), (0, 1, 0)], pids=(1,)),
        3: _edge([(0, 1, 0), (0, 0, 0)], pids=(0,)),
    }
    b_multi = rm.assemble_region([0, 1, 2, 3], multi)
    assert b_multi.status == "MULTI_FACE", b_multi.status
    assert b_multi.owner_patch_id == -1

    # Overlay smoke: ready and blocked previews must populate the existing
    # tool-preview buffers (lines/tris/points/hud), no new GPU state.
    from cad_origami import overlay as _ov
    _ov.set_region_preview(b_ready, props)
    assert _ov._TOOL_PREVIEW["active"], "ready preview is inactive"
    assert _ov._TOOL_PREVIEW["lines"], "ready preview drew no chain lines"
    assert _ov._TOOL_PREVIEW["tris"], "ready preview drew no region fill"
    _ov.set_region_preview(b_branch, props)
    assert _ov._TOOL_PREVIEW["lines"], "blocked preview drew no chain lines"
    assert _ov._TOOL_PREVIEW["points"], "blocked preview drew no failure marker"
    assert _ov._TOOL_PREVIEW["hud_lines"], "blocked preview drew no HUD"
    _ov.clear_tool_preview()
    print("[PASS] 4o. M2a region assembly: chain grow/break, branch, gap, "
          "self-intersection, loop/seam, ready, multi-face, overlay buffers")

    # Restore the post-4d mesh so steps 5/5a/6 keep their pre-M0 baseline.
    stale_mesh = props.retopo_object.data
    props.retopo_object.data = mesh_snapshot
    bpy.data.meshes.remove(stale_mesh)

    # 5. Face gizmo controls: Quad Density, Relieve Edges, N-Gon Relief, Lock/Match
    # Select a CAD face
    target = planar[0]
    for i, item in enumerate(props.patches):
        if item.patch_type != 'CURVE' and item.patch_id == target.patch_id:
            props.active_patch_index = i
            item.selected = True
        else:
            item.selected = False
    props.selected_cad_face_id = int(target.patch_id)
    props.face_density = 5
    props.match_neighbor_density = True
    props.lock_shared_boundaries = True

    # P0: capture per-patch face counts BEFORE the scoped remesh. A mesh
    # reduced to just the target patch would pass any after-only manifold check.
    def _patch_face_counts(obj):
        bm_c = bmesh.new()
        bm_c.from_mesh(obj.data)
        lay_c = bm_c.faces.layers.int.get("cad_origami_patch_id")
        assert lay_c is not None, "cad_origami_patch_id layer missing on retopo mesh"
        counts = {}
        for fc in bm_c.faces:
            counts[int(fc[lay_c])] = counts.get(int(fc[lay_c]), 0) + 1
        bm_c.free()
        return counts

    counts_before = _patch_face_counts(retopo_obj)
    target_pid = int(target.patch_id)
    non_target_before = {pid: n for pid, n in counts_before.items() if pid != target_pid}
    assert non_target_before, "expected faces from patches other than the density target before scoped remesh"

    res = bpy.ops.cad_origami.apply_face_density()
    assert res == {'FINISHED'}, res

    counts_after = _patch_face_counts(retopo_obj)
    lost = {pid: (n, counts_after.get(pid, 0)) for pid, n in non_target_before.items()
            if counts_after.get(pid, 0) != n}
    assert not lost, f"scoped remesh altered out-of-scope patch faces (pid: before->after) {lost}"
    assert counts_after.get(target_pid, 0) > 0, "scoped remesh deleted in-scope faces without regenerating"
    assert props.stat_non_manifold == 0, f"scoped remesh left non-manifold edges: {props.stat_non_manifold}"
    print(f"[PASS] 5a. Additive scoped remesh: {len(non_target_before)} out-of-scope patches preserved, target regenerated")

    props.face_relief = 0.35
    res = bpy.ops.cad_origami.relieve_face_edges()
    assert res == {'FINISHED'}, res

    # Inject synthetic N-gon then relieve
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(retopo_obj.data)
    bm.edges.ensure_lookup_table()
    layer = bm.faces.layers.int.get("cad_origami_patch_id")
    dissolved = 0
    for e in list(bm.edges):
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces
            if layer and f0[layer] == f1[layer] and len(f0.verts) == 4 and len(f1.verts) == 4:
                bmesh.ops.dissolve_edges(bm, edges=[e]); dissolved += 1
                if dissolved >= 1: break
    bmesh.update_edit_mesh(retopo_obj.data)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.cad_origami.validate_retopo()
    ng_before = props.stat_ngons
    props.ngon_relief_enabled = True
    res = bpy.ops.cad_origami.relieve_ngons()
    assert res == {'FINISHED'}, res
    bpy.ops.cad_origami.validate_retopo()
    assert props.stat_ngons <= ng_before, "N-Gon Relief should not increase N-gons"
    print(f"[PASS] 5. Face controls: density/relief/ngon-relief executed (ngons {ng_before}->{props.stat_ngons}), lock={props.lock_shared_boundaries}, match={props.match_neighbor_density}")

    # 6. Snap/easing + UndoSession smoke (operator-level rollback path exercised by modal codebase)
    bpy.ops.cad_origami.select_fillet_transitions()
    props.ease_strength = 0.5
    res = bpy.ops.cad_origami.edge_easing(interactive=False)
    assert res == {'FINISHED'}
    res = bpy.ops.cad_origami.snap_to_nurbs(selected_only=False)
    assert res == {'FINISHED'}
    bpy.ops.cad_origami.validate_retopo()
    assert props.stat_max_dev_mm < 1.0, f"Deviation too high after snap: {props.stat_max_dev_mm}"
    print(f"[PASS] 6. Edge easing & CAD snap: status={props.stat_status}, max_dev={props.stat_max_dev_mm:.4f}mm, nonmanifold={props.stat_non_manifold}, flipped={props.stat_flipped_normals}")

    # 6b. Transform contract: remesh stays placement-stable and the normal /
    # deviation measurements convert local -> world. Compare an identity run to
    # a transformed run: the object matrix must survive remesh (no bake), and
    # the world-space normal agreement must match. Rotate about X (a Z rotation
    # leaves +Z normals unchanged and would make the test falsely green).
    import math as _math
    from mathutils import Matrix as _Matrix
    from cad_origami import rf_core as _rfc

    saved_mw = props.retopo_object.matrix_world.copy()
    # Warm-up run: additive remesh from a cleared mesh can differ from the very
    # first run after Clear Geometry (persistent attributes), so take the
    # identity baseline from a second run, matching the transformed run's
    # starting conditions.
    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    bpy.ops.cad_origami.validate_retopo()
    base_flipped = props.stat_flipped_normals
    base_faces = len(props.retopo_object.data.polygons)

    wanted_mw = (
        _Matrix.Translation((5.0, -3.0, 2.0))
        @ _Matrix.Rotation(_math.radians(90.0), 4, 'X')
        @ _Matrix.Diagonal((1.2, 0.8, 1.0, 1.0))
    )
    props.retopo_object.matrix_world = wanted_mw
    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    mw_diff = max(
        abs(props.retopo_object.matrix_world[i][j] - wanted_mw[i][j])
        for i in range(4) for j in range(4)
    )
    assert mw_diff < 1e-5, (
        f"remesh changed the object transform (max element diff {mw_diff:.3e}); "
        f"mesh data must stay CAD-space with the transform as an offset"
    )
    bpy.ops.cad_origami.validate_retopo()
    moved_flipped = props.stat_flipped_normals
    moved_faces = len(props.retopo_object.data.polygons)
    assert moved_faces == base_faces, f"face count changed under transform: {base_faces} -> {moved_faces}"
    assert moved_flipped == base_flipped, (
        f"flipped-normal count changed under transform: {base_flipped} -> {moved_flipped}"
    )

    # Direct check: every face's world normal agrees with its CAD surface.
    mw_t = props.retopo_object.matrix_world
    nmat_t = mw_t.inverted_safe().transposed().to_3x3()
    cache_t = _rfc.PatchTargetCache()
    cache_t.build_from_scene(bpy.context, visible_only=False)
    bm_t = bmesh.new()
    bm_t.from_mesh(props.retopo_object.data)
    lay_t = bm_t.faces.layers.int.get("cad_origami_patch_id")
    disagree = 0
    for f in bm_t.faces:
        pid = int(f[lay_t]) if lay_t is not None else -1
        res_t = cache_t.project_point(mw_t @ f.calc_center_median(), patch_id=pid)
        if res_t is not None:
            if (nmat_t @ f.normal).normalized().dot(res_t[1]) < 0.0:
                disagree += 1
    bm_t.free()
    assert disagree == 0, f"{disagree} faces disagree with their CAD normal in world space"

    props.retopo_object.matrix_world = saved_mw
    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    print(f"[PASS] 6b. Transform contract: matrix preserved, flipped {base_flipped}->{moved_flipped}, "
          f"world normals agree")

    # 7. Validation CSV Export.
    csv_path = os.path.join(TEMP_DIR, "validation.csv")
    res = bpy.ops.cad_origami.export_validation_csv(filepath=csv_path)
    assert res == {'FINISHED'} and os.path.isfile(csv_path)
    print("[PASS] 7. Validation CSV exported")

    # 8. Hole-bearing patch end-to-end. A box with a through-cylinder gives one
    # planar patch two closed chains (outer + hole). The planar route must build
    # it without covering the hole; if the planner raises, the dispatch must
    # refuse the UV fallback (it would fill the hole), leaving the patch
    # REJECTED and validation FAIL_INCOMPLETE.
    from cad_origami import validation as _val

    hole_path = os.path.join(TEMP_DIR, "holed_block.step")
    _build_test_step_file_with_hole(hole_path)
    props.retopo_object = None
    res = bpy.ops.cad_origami.import_step(filepath=hole_path)
    assert res == {'FINISHED'}, res
    hole_planar = [p for p in props.patches if p.patch_type == 'PLANAR_FACE']
    assert hole_planar, "hole STEP produced no planar faces"
    hole_item_p = max(hole_planar, key=lambda p: len(json.loads(p.edge_ids)))
    hole_pid = int(hole_item_p.patch_id)
    res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res == {'FINISHED'}, res
    hole_row = next(p for p in props.patches if int(p.patch_id) == hole_pid)
    assert hole_row.resolve_status == 'OK', (
        f"holed planar patch resolved as {hole_row.resolve_status!r}: {hole_row.resolve_reason!r}"
    )

    bm_hole = bmesh.new()
    bm_hole.from_mesh(props.retopo_object.data)
    lay_hole = bm_hole.faces.layers.int.get("cad_origami_patch_id")
    # Hole axis is at (20, 12.5) mm; radius 5 mm. Use 4 mm to stay clear of the
    # boundary ring, which legitimately has faces near the rim.
    filled = 0
    for f in bm_hole.faces:
        if lay_hole is None or int(f[lay_hole]) != hole_pid:
            continue
        c = f.calc_center_median()
        if _math.hypot(c.x - 0.020, c.y - 0.0125) < 0.004:
            filled += 1
    bm_hole.free()
    assert filled == 0, f"{filled} faces cover the 10 mm hole"

    orig_hole_planar = rm._remesh_planar_patch
    fired_hole = {"n": 0}

    def _boom_hole(bm, patch_item, *args, **kwargs):
        if int(patch_item.patch_id) == hole_pid and fired_hole["n"] == 0:
            fired_hole["n"] = 1
            raise RuntimeError("injected hole planner failure")
        return orig_hole_planar(bm, patch_item, *args, **kwargs)

    rm._remesh_planar_patch = _boom_hole
    try:
        props.retopo_object.data.clear_geometry()
        api_hole = rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    finally:
        rm._remesh_planar_patch = orig_hole_planar
    assert fired_hole["n"] == 1, "hole injection never reached the planar route"
    diag_hole = api_hole["patch_diags"][hole_pid]
    assert diag_hole["status"] == 'REJECTED', (
        f"holed patch planner raise resolved as {diag_hole['status']!r}, expected REJECTED"
    )
    assert "injected hole planner failure" in diag_hole["reason"], diag_hole["reason"]
    rep_hole = _val.validate_retopo_mesh(bpy.context, props.retopo_object, props)
    assert rep_hole.unbuilt_patches >= 1, rep_hole.unbuilt_patches
    assert rep_hole.open_edges > 0, rep_hole.open_edges
    assert rep_hole.status == 'FAIL_INCOMPLETE', (
        f"holed patch failure reported {rep_hole.status!r}, expected FAIL_INCOMPLETE"
    )

    # Clean re-remesh: the hole patch builds, so the gate no longer fires.
    props.retopo_object.data.clear_geometry()
    rm.remesh_patches(bpy.context, props, scope='ALL_VISIBLE')
    rep_hole_ok = _val.validate_retopo_mesh(bpy.context, props.retopo_object, props)
    assert rep_hole_ok.unbuilt_patches == 0, rep_hole_ok.unbuilt_patches
    assert rep_hole_ok.status != 'FAIL_INCOMPLETE', (
        f"clean holed remesh still reported FAIL_INCOMPLETE; open={rep_hole_ok.open_edges}"
    )
    print(f"[PASS] 8. Holed patch: built without covering the hole, "
          f"planner raise -> REJECTED + FAIL_INCOMPLETE, clean re-remesh -> {rep_hole_ok.status}")

    # 8b. M2b region route gate. READY must mean the dispatch will build the
    # selected loop; a 3-edge loop on a curved face is geometrically closed but
    # has no route (Coons needs 4 edges), so the ghost must say UNSUPPORTED
    # instead of promising a build that silently fills the whole face.
    assert 'UNSUPPORTED' in rm.REGION_STATUSES, rm.REGION_STATUSES
    assert rm.REGION_ROUTES == ('PLANAR', 'COONS'), rm.REGION_ROUTES
    assert rm.region_expected_route('PLANAR_FACE', 3) == 'PLANAR'
    assert rm.region_expected_route('CURVED_FACE', 4) == 'COONS'
    assert rm.region_expected_route('CURVED_FACE', 3) == 'NONE'
    assert rm.region_expected_route('FILLET', 6) == 'NONE'

    tri = {
        0: _edge([(0, 0, 0), (1, 0, 0)], pids=(0,)),
        1: _edge([(1, 0, 0), (0.5, 1, 0)], pids=(0,)),
        2: _edge([(0.5, 1, 0), (0, 0, 0)], pids=(0,)),
    }
    b_curved_tri = rm.assemble_region([0, 1, 2], tri, unit_scale=1.0,
                                      patch_types={0: 'CURVED_FACE'})
    assert b_curved_tri.status == 'UNSUPPORTED', (
        b_curved_tri.status, b_curved_tri.reason)
    assert b_curved_tri.expected_route == 'NONE'
    assert b_curved_tri.patch_type == 'CURVED_FACE'
    assert 'route' in b_curved_tri.reason.lower(), b_curved_tri.reason

    # The same closed loop IS buildable on a planar face (any loop).
    b_planar_tri = rm.assemble_region([0, 1, 2], tri, unit_scale=1.0,
                                      patch_types={0: 'PLANAR_FACE'})
    assert b_planar_tri.status == 'READY', (b_planar_tri.status, b_planar_tri.reason)
    assert b_planar_tri.expected_route == 'PLANAR'

    # 4 edges on a curved face is exactly the Coons route; 6 is not.
    quad = {
        0: _edge([(0, 0, 0), (1, 0, 0)], pids=(0,)),
        1: _edge([(1, 0, 0), (1, 1, 0)], pids=(0,)),
        2: _edge([(1, 1, 0), (0, 1, 0)], pids=(0,)),
        3: _edge([(0, 1, 0), (0, 0, 0)], pids=(0,)),
    }
    b_curved_quad = rm.assemble_region([0, 1, 2, 3], quad, unit_scale=1.0,
                                       patch_types={0: 'CURVED_FACE'})
    assert b_curved_quad.status == 'READY', (b_curved_quad.status, b_curved_quad.reason)
    assert b_curved_quad.expected_route == 'COONS'

    hexagon = {}
    hex_pts = [(0, 0, 0), (1, 0, 0), (1.5, 1, 0), (1, 2, 0),
               (0, 2, 0), (-0.5, 1, 0), (0, 0, 0)]
    for i in range(6):
        hexagon[i] = _edge([hex_pts[i], hex_pts[i + 1]], pids=(0,))
    b_curved_hex = rm.assemble_region(list(hexagon), hexagon, unit_scale=1.0,
                                      patch_types={0: 'CURVED_FACE'})
    assert b_curved_hex.status == 'UNSUPPORTED', (
        b_curved_hex.status, b_curved_hex.reason)

    # Without a face type there is no route promise, so nothing is READY. This
    # is the bug the gate removes: a pure-geometry READY used to be a promise
    # the builder could not keep.
    b_untyped = rm.assemble_region([0, 1, 2, 3], quad, unit_scale=1.0)
    assert b_untyped.status == 'UNSUPPORTED', b_untyped.status
    print("[PASS] 8b. M2b route gate: curved 3/6-edge -> UNSUPPORTED, "
          "curved 4-edge -> READY/COONS, planar tri -> READY/PLANAR, untyped -> UNSUPPORTED")

    # 8c. M2b acceptance: the sphere∩box cap is a real 4-arc closed loop and the
    # Coons route must build a quad grid that follows R=20 within 0.05mm with no
    # folded cells. The build already worked before M2b (the probe measured
    # COONS/OK/144 quads); this guard protects it while selection is added.
    cap_path = os.path.join(TEMP_DIR, "sphere_cap.step")
    _build_sphere_cap_step_file(cap_path)
    props.retopo_object = None
    res = bpy.ops.cad_origami.import_step(filepath=cap_path)
    assert res == {'FINISHED'}, res
    cap = next(p for p in props.patches
               if p.patch_type != 'CURVE' and p.surface_type == 'Sphere'
               and p.normal[1] > 0.9)
    cap_pid = int(cap.patch_id)
    cap_eids = [int(e) for e in json.loads(cap.edge_ids)]
    assert len(cap_eids) == 4, cap_eids
    assert abs(cap.radius_mm - 20.0) < 1e-6, cap.radius_mm
    for item in props.patches:
        if item.patch_type != 'CURVE':
            item.selected = int(item.patch_id) == cap_pid
    res = rm.remesh_patches(bpy.context, props, scope='SELECTED')
    cap_diag = res["patch_diags"][cap_pid]
    assert cap_diag["strategy"] == 'COONS', cap_diag
    assert cap_diag["status"] == 'OK', cap_diag
    cap_obj = bpy.data.objects[res["object_name"]]
    cap_scale = float(props.scale_factor)
    cap_faces = len(cap_obj.data.polygons)
    cap_quads = sum(1 for f in cap_obj.data.polygons if len(f.vertices) == 4)
    assert cap_faces == 144 and cap_quads == 144, (cap_faces, cap_quads)
    cap_radial = [abs(v.co.length / cap_scale - 20.0)
                  for v in cap_obj.data.vertices if v.co.length > 1e-9]
    assert cap_radial, "cap build produced no non-origin vertices"
    assert max(cap_radial) <= 0.05, max(cap_radial)
    print(f"[PASS] 8c. M2b acceptance: R=20 cap -> COONS/OK, {cap_quads} quads, "
          f"radial err max {max(cap_radial):.4f}mm <= 0.05mm")

    # 8c2. Both caps must build. The -y cap's chain is wound the other way, so
    # its Coons grid is uniformly inverted against that face's normal -- a valid
    # traversal, not a fold. The guard must judge cells against the grid's own
    # dominant orientation: measured 144/144 opposed on the -y cap, while the
    # face builds correctly (that is what a naive absolute test rejected).
    props.retopo_object.data.clear_geometry()
    for item in props.patches:
        if item.patch_type != 'CURVE':
            item.selected = False
    res_all = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res_all == {'FINISHED'}, res_all
    sphere_rows = [p for p in props.patches
                   if p.patch_type == 'CURVED_FACE' and p.surface_type == 'Sphere']
    assert len(sphere_rows) == 2, len(sphere_rows)
    for row in sphere_rows:
        assert (row.resolve_status, row.resolve_strategy) == ('OK', 'COONS'), (
            int(row.patch_id), row.resolve_status, row.resolve_strategy,
            row.resolve_reason)
    print("[PASS] 8c2. M2b both caps build COONS/OK: an inverted grid is not a fold")

    # 8d. M2b accumulate-on-click: every cap arc is a G0 corner break, so a
    # hover chain is exactly one edge; four clicks are the only way to close
    # the loop. Hover must write no scene state (preview only).
    from cad_origami import operators as _ops

    edges_u, scale_u, tol_u = _ops._region_edges_and_scale(props)
    for eid in cap_eids:
        chain_u = rm.select_chain_from_edge(eid, edges_u, endpoint_tol=tol_u)
        assert chain_u == [eid], (eid, chain_u)

    props.selection_edge_ids = "[]"
    props.region_status = ""
    props.region_expected_route = ""
    hover_chain, hover_build = _ops.grow_region_hover(props, cap_eids[0], [])
    assert hover_chain == [cap_eids[0]], hover_chain
    assert props.selection_edge_ids == "[]", props.selection_edge_ids
    assert props.region_status == "", props.region_status
    assert hover_build is not None and hover_build.status == 'OPEN', hover_build

    committed_u = []
    for i, eid in enumerate(cap_eids):
        committed_u = _ops.toggle_region_chain(committed_u, [eid])
        build_u = _ops.assemble_committed_region(props, committed_u)
        if i < 3:
            assert build_u.status == 'OPEN', (i, build_u.status, build_u.reason)
    assert build_u.status == 'READY', (build_u.status, build_u.reason)
    assert build_u.expected_route == 'COONS', build_u.expected_route
    assert sorted(build_u.edge_ids) == sorted(cap_eids), build_u.edge_ids

    # Shift+LMB removes the chain again: the union must shrink back to OPEN.
    committed_minus = _ops.toggle_region_chain(committed_u, [cap_eids[3]], remove=True)
    build_minus = _ops.assemble_committed_region(props, committed_minus)
    assert build_minus.status == 'OPEN', (build_minus.status, build_minus.reason)

    # Commit (what a READY click does): region state + the owner face row, and
    # the face becomes the active/selected target for Remesh Selected.
    _ops._write_region_state(props, build_u)
    assert props.region_status == 'READY'
    assert props.region_expected_route == 'COONS'
    assert _ops._commit_region_to_face(props, build_u) is True
    cap_row = next(p for p in props.patches
                   if p.patch_type != 'CURVE' and int(p.patch_id) == cap_pid)
    # M2c moved the commit target to the per-face override. On the cap the
    # region equals the imported boundary, so `edge_ids` is unchanged by
    # construction; `region_edge_ids` is the field the dispatch now reads.
    assert sorted(int(e) for e in json.loads(cap_row.region_edge_ids)) == sorted(cap_eids), \
        cap_row.region_edge_ids
    assert sorted(int(e) for e in json.loads(cap_row.edge_ids)) == sorted(cap_eids), \
        cap_row.edge_ids
    assert cap_row.selected is True
    assert props.selected_entity_type == 'FACE'
    assert props.selected_cad_face_id == cap_pid
    print("[PASS] 8d. M2b accumulate: 4 corner-broken clicks -> READY/COONS "
          "(1-3 OPEN, shift removes), hover writes no scene state, "
          "commit writes region_edge_ids and preserves edge_ids")

    # 8e. M2b fold guard: a mis-ordered 4-edge chain still closes, and before
    # M2b the route built it. The fold lives in the Coons parameterization --
    # projection maps it back onto the surface where every cell faces outward
    # (0/144 opposed measured), so the build must be measured before it.
    from cad_origami import rf_core as _rf

    cap_cache = _rf.PatchTargetCache()
    cap_cache.build_from_scene(bpy.context, visible_only=False)
    cap_depsgraph = bpy.context.evaluated_depsgraph_get()
    curve_by_eid_cap = {}
    for item in props.patches:
        if item.patch_type == 'CURVE':
            for e in json.loads(item.edge_ids or "[]"):
                curve_by_eid_cap[int(e)] = item
    cap_polys = []
    for eid in cap_eids:
        c_item = curve_by_eid_cap[eid]
        pts_c = rm._sample_curve_item_points(
            c_item,
            rm._desired_edge_segments(c_item, cap, props, cap_depsgraph),
            cap_depsgraph)
        cap_polys.append((pts_c, rm._curve_is_curved(c_item, cap_depsgraph)))
    cap_chain = rm._chain_edge_polylines(cap_polys)[0]
    assert len(cap_chain) == 4, len(cap_chain)

    def _fold_bm():
        bm_f = bmesh.new()
        return (bm_f, bm_f.faces.layers.int.new("cad_origami_patch_id"),
                bm_f.faces.layers.int.new("cad_origami_patch_type"))

    bm_ok, lay_ok, pt_ok = _fold_bm()
    made, err_ok = rm._attempt_route(
        bm_ok, rm._remesh_4edge_coons_patch,
        (cap, cap_chain, cap_cache, props, lay_ok, pt_ok, 1))
    assert err_ok is None, err_ok
    assert made == 144, made
    bm_ok.free()

    swapped_chain = [cap_chain[0], cap_chain[2], cap_chain[1], cap_chain[3]]
    bm_fold, lay_fold, pt_fold = _fold_bm()
    made_fold, err_fold = rm._attempt_route(
        bm_fold, rm._remesh_4edge_coons_patch,
        (cap, swapped_chain, cap_cache, props, lay_fold, pt_fold, 1))
    assert made_fold == 0, f"a folded 4-edge chain built {made_fold} faces"
    assert err_fold and "CoonsFoldError" in err_fold, err_fold
    assert "folded" in err_fold, err_fold
    assert len(bm_fold.faces) == 0 and len(bm_fold.verts) == 0, (
        len(bm_fold.faces), len(bm_fold.verts))
    bm_fold.free()
    print(f"[PASS] 8e. M2b fold guard: sound chain -> {made} faces; "
          f"swapped e1/e3 -> 0 faces + {err_fold.split(':')[0]} (rolled back)")

    # 8f. M2c interior region: the pocketed block's top face has an outer wire
    # and an inner (pocket rim) wire -- one 8-edge imported boundary. Selecting
    # only the rim is a loop the CAD did not hand the face as its build loop.
    # M2b's commit overwrote `edge_ids`, which would destroy the outer wire;
    # M2c keeps it and writes the region to a per-face override.
    pocket_path = os.path.join(TEMP_DIR, "pocket.step")
    _build_pocket_step_file(pocket_path)
    props.retopo_object = None
    res = bpy.ops.cad_origami.import_step(filepath=pocket_path)
    assert res == {'FINISHED'}, res

    unit_s = float(props.scale_factor)

    def _mm(p, scale_):
        return (p.x / scale_, p.y / scale_, p.z / scale_)

    upward = [p for p in props.patches
              if p.patch_type == 'PLANAR_FACE' and p.normal[2] > 0.9]
    assert upward, [(int(p.patch_id), tuple(p.normal)) for p in props.patches
                    if p.patch_type != 'CURVE']
    top = max(upward, key=lambda p: p.area_mm2)
    top_pid = int(top.patch_id)
    imported_eids = [int(e) for e in json.loads(top.edge_ids)]
    assert len(imported_eids) == 8, (len(imported_eids), imported_eids)

    edges_p, scale_p, tol_p = _ops._region_edges_and_scale(props)
    rim_eids, outline_eids = [], []
    for eid in imported_eids:
        pts_p = edges_p[int(eid)]["points"]
        inside = all(14.5 <= _mm(p, scale_p)[0] <= 25.5
                     and 7.5 <= _mm(p, scale_p)[1] <= 17.5
                     and abs(_mm(p, scale_p)[2] - 15.0) < 0.1
                     for p in pts_p)
        (rim_eids if inside else outline_eids).append(int(eid))
    assert len(rim_eids) == 4 and len(outline_eids) == 4, (rim_eids, outline_eids)

    build_i = _ops.assemble_committed_region(props, rim_eids)
    assert build_i.status == 'READY', (build_i.status, build_i.reason)
    assert build_i.expected_route == 'PLANAR', build_i.expected_route
    assert int(build_i.owner_patch_id) == top_pid, build_i.owner_patch_id

    assert _ops._commit_region_to_face(props, build_i) is True
    top_row = next(p for p in props.patches
                   if p.patch_type != 'CURVE' and int(p.patch_id) == top_pid)
    assert sorted(int(e) for e in json.loads(top_row.region_edge_ids)) == sorted(rim_eids), \
        top_row.region_edge_ids
    assert sorted(int(e) for e in json.loads(top_row.edge_ids)) == sorted(imported_eids), \
        top_row.edge_ids
    assert top_row.selected is True
    print("[PASS] 8f. M2c interior commit: region_edge_ids = 4 rim edges, "
          "edge_ids = 8 imported boundary preserved")

    # 8g. Interior build: dispatch must honor the override. The assertion is on
    # the built footprint, so on pre-M2c code (which reads only `edge_ids`) this
    # builds the 8-edge top face -- a ~40x25 span -- and fails here.
    have_override = hasattr(top_row, 'region_edge_ids')
    if have_override:
        top_row.region_edge_ids = json.dumps(rim_eids)
    props.retopo_object = None
    res_b = rm.remesh_patches(bpy.context, props, scope='SELECTED')
    row_b = res_b["patch_diags"][top_pid]
    assert row_b["strategy"] == 'PLANAR', row_b
    assert row_b["status"] == 'OK', row_b
    mesh_b = bpy.data.objects[res_b["object_name"]].data
    xs_b = [v.co.x / unit_s for v in mesh_b.vertices]
    ys_b = [v.co.y / unit_s for v in mesh_b.vertices]
    span_x = max(xs_b) - min(xs_b)
    span_y = max(ys_b) - min(ys_b)
    assert span_x < 20.0, ("dispatch built the imported boundary, not the region",
                           span_x, span_y)
    assert span_y < 20.0, (span_x, span_y)
    assert have_override, "patch item has no region_edge_ids field"
    print(f"[PASS] 8g. M2c interior build: PLANAR/OK, footprint "
          f"{span_x:.1f}x{span_y:.1f}mm inside the 10x9 pocket")

    # 8h. Both fields coexist and the override wins: clearing `region_edge_ids`
    # returns the same face to its imported boundary (the annulus around the
    # pocket), which proves `edge_ids` survived the region commit.
    if have_override:
        top_row.region_edge_ids = "[]"
    props.retopo_object = None
    res_c = rm.remesh_patches(bpy.context, props, scope='SELECTED')
    row_c = res_c["patch_diags"][top_pid]
    assert row_c["status"] == 'OK', row_c
    mesh_c = bpy.data.objects[res_c["object_name"]].data
    xs_c = [v.co.x / unit_s for v in mesh_c.vertices]
    ys_c = [v.co.y / unit_s for v in mesh_c.vertices]
    span_xc = max(xs_c) - min(xs_c)
    span_yc = max(ys_c) - min(ys_c)
    assert span_xc > 35.0 and span_yc > 20.0, (span_xc, span_yc)
    assert sorted(int(e) for e in json.loads(top_row.edge_ids)) == sorted(imported_eids), \
        top_row.edge_ids
    print(f"[PASS] 8h. M2c both fields: override cleared -> imported boundary "
          f"build {span_xc:.1f}x{span_yc:.1f}mm (annulus), edge_ids intact")

    # 8i. Esc clears/restores the per-face override from the modal snapshot;
    # the imported boundary is never written by a commit, so nothing else moves.
    class _ModalStub:
        pass

    stub = _ModalStub()
    stub._saved_edge_ids = {top_pid: top_row.edge_ids}
    stub._saved_region_ids = {top_pid: json.dumps(rim_eids)}
    top_row.region_edge_ids = "[]"
    _ops.CADORIGAMI_OT_select_cad_face._restore_face_edge_ids(stub, props)
    restored = [int(e) for e in json.loads(top_row.region_edge_ids)]
    assert sorted(restored) == sorted(rim_eids), restored
    print("[PASS] 8i. M2c Esc restores the region override from the modal snapshot")

    # 8j. M3-UI clear: the override and its per-edge counts are one unit. The
    # operator covers the UX hole found in the M2c demo -- once a region is
    # committed there is no way to get the face back short of re-importing.
    assert hasattr(top_row, 'region_edge_segments'), \
        "patch item has no region_edge_segments collection"
    top_row.region_edge_ids = json.dumps(rim_eids)
    top_row.region_edge_segments.clear()
    for eid in rim_eids:
        seg = top_row.region_edge_segments.add()
        seg.edge_id = int(eid)
        seg.segments = 6
    assert len(top_row.region_edge_segments) == 4, len(top_row.region_edge_segments)
    props.region_owner_patch_id = top_pid
    props.region_status = 'READY'
    props.region_reason = 'ready'
    props.selection_edge_ids = json.dumps(rim_eids)
    has_seam_field = hasattr(top_row, 'region_seam_used')
    if has_seam_field:
        top_row.region_seam_used = True
    assert _ops.clear_region_override(props) is True
    assert top_row.region_edge_ids == "[]", top_row.region_edge_ids
    assert len(top_row.region_edge_segments) == 0, len(top_row.region_edge_segments)
    if has_seam_field:
        assert top_row.region_seam_used is False, top_row.region_seam_used
    assert props.selection_edge_ids == "[]", props.selection_edge_ids
    assert props.region_status == "", props.region_status
    assert props.region_owner_patch_id == -1, props.region_owner_patch_id
    # No owner and no committed override left: nothing to clear.
    assert _ops.clear_region_override(props) is False
    # The panel button binds to the operator id, so registration is part of
    # the contract (helpers alone would pass while the button stayed dead).
    assert 'clear_region_override' in dir(bpy.ops.cad_origami), \
        "clear_region_override operator not registered"
    print("[PASS] 8j. M3-UI clear: region_edge_ids + region_edge_segments "
          "cleared atomically, scene selection reset, second clear CANCELLED")

    # 8k. M3-UI panels: the workflow order is import -> region builder ->
    # remesh -> patches (reference) -> retopo tools -> validate, with the
    # reference list and the density policy collapsed by default.
    from cad_origami import ui as _ui
    assert hasattr(_ui, 'CADORIGAMI_PT_region_builder'), \
        "ui has no region builder panel"
    assert _ui.CADORIGAMI_PT_region_builder.bl_order == 2, \
        _ui.CADORIGAMI_PT_region_builder.bl_order
    panel_order = (
        _ui.CADORIGAMI_PT_main,
        _ui.CADORIGAMI_PT_region_builder,
        _ui.CADORIGAMI_PT_remesh,
        _ui.CADORIGAMI_PT_patches,
        _ui.CADORIGAMI_PT_retopo_tools,
        _ui.CADORIGAMI_PT_validation,
    )
    assert [c.bl_order for c in panel_order] == [1, 2, 3, 4, 5, 6], \
        [c.bl_order for c in panel_order]
    assert _ui.CADORIGAMI_PT_patches.default_closed is True
    assert _ui.CADORIGAMI_PT_remesh_density.default_closed is True
    assert _ui.CADORIGAMI_PT_remesh_density.bl_parent_id == "CADORIGAMI_PT_remesh", \
        _ui.CADORIGAMI_PT_remesh_density.bl_parent_id
    print("[PASS] 8k. M3-UI panels: import(1) -> region(2) -> remesh(3) -> "
          "patches(4, collapsed) -> tools(5) -> validate(6); density sub-panel "
          "collapsed")

    # 8l. M3-UI HUD: the viewport is a label, not a paragraph. The panel owns
    # the reason/interior/seam text, and only after a commit.
    from cad_origami import overlay as _ov2
    ready_build = _ops.assemble_committed_region(props, rim_eids)
    assert ready_build.status == 'READY', ready_build.status
    _ov2.set_region_preview(ready_build, props)
    hud = list(_ov2._TOOL_PREVIEW['hud_lines'])
    assert len(hud) == 1, hud
    assert hud[0] == 'READY | 4 edges | PLANAR', hud
    _ov2.clear_tool_preview()
    print("[PASS] 8l. M3-UI HUD: exactly one line 'READY | 4 edges | PLANAR'")

    # 8m. M3-feature: the per-edge count must reach the build. Policy is
    # pinned at 4, one rim edge asks for 6, and that boundary must grow six
    # faces. Pre-fix dispatch ignores the collection and builds 4, so this
    # fails on geometry, not on a missing field.
    from cad_origami import remesher as rm3
    props.quad_density = 4
    props.retopo_object = None
    _committed, build_m = _ops.apply_region_click(props, rim_eids, [])
    assert build_m.status == 'READY', build_m.status
    top_row = next(p for p in props.patches
                   if p.patch_type != 'CURVE' and int(p.patch_id) == top_pid)
    probe_eid = int(rim_eids[0])
    # Populate independently of seeding so this test isolates dispatch.
    top_row.region_edge_segments.clear()
    for eid in rim_eids:
        seg = top_row.region_edge_segments.add()
        seg.edge_id = int(eid)
        seg.segments = 4
    for seg in top_row.region_edge_segments:
        if int(seg.edge_id) == probe_eid:
            seg.segments = 6
    props.retopo_object = None
    res_m = rm3.remesh_patches(bpy.context, props, scope='SELECTED')
    assert res_m["patch_diags"][top_pid]["status"] == 'OK', res_m["patch_diags"][top_pid]
    mesh_m = bpy.data.objects[res_m["object_name"]].data
    faces_m = _count_faces_on_edge(
        mesh_m, edges_p[probe_eid]["points"], unit_s * 0.05)
    assert faces_m == 6, ("edge %d built %d faces, expected 6"
                          % (probe_eid, faces_m))
    print(f"[PASS] 8m. M3-feature override: edge {probe_eid} -> {faces_m} "
          f"faces (policy would be 4)")

    # 8n. The gate: with no committed region the same collection must be
    # ignored. Boundary edges ask for 9; the build stays at policy 4.
    top_row.region_edge_ids = "[]"
    top_row.region_edge_segments.clear()
    for eid in imported_eids:
        seg = top_row.region_edge_segments.add()
        seg.edge_id = int(eid)
        seg.segments = 9
    outer_eid = int(outline_eids[0])
    props.retopo_object = None
    res_n = rm3.remesh_patches(bpy.context, props, scope='SELECTED')
    assert res_n["patch_diags"][top_pid]["status"] == 'OK', res_n["patch_diags"][top_pid]
    mesh_n = bpy.data.objects[res_n["object_name"]].data
    faces_n = _count_faces_on_edge(
        mesh_n, edges_p[outer_eid]["points"], unit_s * 0.05)
    assert faces_n == 4, ("boundary build honored a region count: %d faces"
                          % faces_n)
    print(f"[PASS] 8n. M3-feature gate: boundary edge {outer_eid} ignored "
          f"segments=9 and built {faces_n} faces (policy 4)")

    # 8o. A READY commit seeds every region edge from the current policy, so
    # the spinners open at the count the build would use.
    props.retopo_object = None
    _committed, build_o = _ops.apply_region_click(props, rim_eids, [])
    assert build_o.status == 'READY', build_o.status
    seed_map = {int(s.edge_id): int(s.segments)
                for s in top_row.region_edge_segments}
    assert set(seed_map) == set(int(e) for e in rim_eids), seed_map
    assert all(v == 4 for v in seed_map.values()), seed_map
    print(f"[PASS] 8o. M3-feature seeding: commit seeded {seed_map} from "
          f"quad_density=4")

    # 8p. Re-commit re-seeds: an edited count does not survive a clear.
    for seg in top_row.region_edge_segments:
        if int(seg.edge_id) == probe_eid:
            seg.segments = 6
    assert _ops.clear_region_override(props) is True
    props.retopo_object = None
    _committed, build_p = _ops.apply_region_click(props, rim_eids, [])
    assert build_p.status == 'READY', build_p.status
    remap = {int(s.edge_id): int(s.segments)
             for s in top_row.region_edge_segments}
    assert set(remap) == set(int(e) for e in rim_eids), remap
    assert all(v == 4 for v in remap.values()), remap
    print(f"[PASS] 8p. M3-feature re-commit: edited 6 replaced by policy "
          f"{remap}")

    # 8q. The field range is the contract (min=1, max=64), on seed and edit.
    seg0 = top_row.region_edge_segments[0]
    seg0.segments = 0
    assert seg0.segments == 1, seg0.segments
    seg0.segments = 65
    assert seg0.segments == 64, seg0.segments
    seg0.segments = 4
    print("[PASS] 8q. M3-feature clamp: [0, 65] -> [1, 64]")

    # 8r. Seam flag is per-face, not scene-level: two committed faces can
    # disagree, and the panel reads the owner's row. Scene-level storage
    # would report whichever region committed last.
    assert hasattr(top_row, 'region_seam_used'), \
        "patch item has no per-face region_seam_used"
    assert not hasattr(props, 'region_seam_used'), \
        "region_seam_used is still scene-level"
    other_row = next(p for p in props.patches
                     if p.patch_type != 'CURVE'
                     and int(p.patch_id) != top_pid)
    top_row.region_seam_used = True
    other_row.region_seam_used = False
    assert top_row.region_seam_used is True
    assert other_row.region_seam_used is False
    other_row.region_seam_used = True
    top_row.region_seam_used = False
    assert top_row.region_seam_used is False
    assert other_row.region_seam_used is True
    top_row.region_seam_used = False
    other_row.region_seam_used = False
    print("[PASS] 8r. M3-feature seam flag: per-face (scene field removed), "
          "two faces hold independent values")

    # 9. Clean unregister.
    pkg.unregister()
    assert not hasattr(bpy.context.scene, "cad_origami"), "scene.cad_origami lingered after unregister"
    print("[PASS] 9. Unregistered cleanly")
    print("ALL CADORIGAMI VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_all()
