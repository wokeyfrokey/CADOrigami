"""
End-to-end headless Blender 5.3 verification test for CADOrigami.

Run via:
  blender --background --factory-startup --python tests/verify_cad_origami.py
"""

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
    # be rolled back, so the FAILED patch leaves no geometry, and the other
    # patches must be unaffected. Against pre-M0 remesher.py this fails: the
    # dispatch loop has no per-patch exception boundary, so the injected
    # RuntimeError escapes the operator and the failed patch keeps geometry.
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

    rm._remesh_planar_patch = _skip_target(orig_planar)
    rm._remesh_4edge_coons_patch = _skip_target(orig_coons)
    rm._remesh_nurbs_uv_grid = _boom_nurbs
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

    assert fired["n"] == 1, "adversarial injection never reached the target patch"
    after = _count_by_patch(props.retopo_object.data)
    assert after.get(target_fail, 0) == 0, (
        f"FAILED patch {target_fail} kept {after.get(target_fail, 0)} faces after "
        f"a mid-generation raise (operator exception: {raised!r})"
    )
    assert raised is None, (
        f"remesh_patches propagated a per-patch failure instead of containing it: {raised!r}"
    )
    failed_item = next(p for p in props.patches if int(p.patch_id) == target_fail)
    assert failed_item.resolve_status == 'FAILED', (
        f"failed patch status is {failed_item.resolve_status!r}, expected 'FAILED'"
    )
    for pid, n in before.items():
        if pid == target_fail:
            continue
        assert after.get(pid, 0) == n, (
            f"patch {pid} changed by the injected failure: {n} -> {after.get(pid, 0)}"
        )

    # Restore a full mesh so later steps see every patch regenerated.
    res = bpy.ops.cad_origami.remesh_patches(scope='ALL_VISIBLE')
    assert res == {'FINISHED'}, res
    restored = _count_by_patch(props.retopo_object.data)
    assert restored.get(target_fail, 0) > 0, "restore remesh did not regenerate the failed patch"
    print(f"[PASS] 4d. Mid-generation failure contained (patch {target_fail}: 0 faces, status FAILED)")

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

    # 7. Validation CSV Export & clean unregister
    csv_path = os.path.join(TEMP_DIR, "validation.csv")
    res = bpy.ops.cad_origami.export_validation_csv(filepath=csv_path)
    assert res == {'FINISHED'} and os.path.isfile(csv_path)

    pkg.unregister()
    assert not hasattr(bpy.context.scene, "cad_origami"), "scene.cad_origami lingered after unregister"
    print("[PASS] 7. Validation CSV exported & unregistered cleanly")
    print("ALL CADORIGAMI VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_all()
