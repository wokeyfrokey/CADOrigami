"""
Blender Operators for CADOrigami (`cad_origami.*`).
"""

import json
import math
import os
import bpy
import bmesh
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper
from bpy_extras import view3d_utils
from mathutils import Vector

from . import cad_step
from . import flow_tools
from . import overlay
from . import remesher
from . import rf_core
from . import validation


def _get_target_retopo_object(context):
    props = context.scene.cad_origami
    if props.retopo_object is not None and props.retopo_object.type == 'MESH':
        if props.retopo_object.name in bpy.data.objects:
            return props.retopo_object
    if context.active_object is not None and context.active_object.type == 'MESH':
        return context.active_object
    return None


def _resolve_retopo_object_for_edit(context, report=None):
    """Resolve/create a retopo mesh for edit tools to avoid silent gray-outs."""
    obj = _get_target_retopo_object(context)
    if obj is not None:
        return obj
    props = context.scene.cad_origami
    # If a mesh exists in scene, prefer it.
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name in {ob.name for ob in context.scene.objects}:
            props.retopo_object = o
            if report:
                report({'INFO'}, f"Using mesh '{o.name}' as retopo target.")
            return o
    # Create an empty retopo mesh so the tool is usable immediately.
    mesh = bpy.data.meshes.new("CADOrigami_Retopo_Mesh")
    obj = bpy.data.objects.new("CADOrigami_Retopo", mesh)
    context.collection.objects.link(obj)
    props.retopo_object = obj
    if report:
        report({'INFO'}, "Created 'CADOrigami_Retopo' mesh (no target mesh was active).")
    return obj


def _ensure_edit_mode(context, obj):
    if obj is None:
        return False
    if context.view_layer.objects.active != obj:
        if context.active_object is not None and context.mode != 'OBJECT':
            try:
                bpy.ops.object.mode_set(mode='OBJECT')
            except Exception:
                pass
        try:
            bpy.ops.object.select_all(action='DESELECT')
        except Exception:
            pass
        obj.select_set(True)
        context.view_layer.objects.active = obj
    if context.mode != 'EDIT_MESH':
        try:
            bpy.ops.object.mode_set(mode='EDIT')
        except Exception:
            return False
    return True


def _sync_stats(context, obj):
    props = context.scene.cad_origami
    try:
        rep = validation.validate_retopo_mesh(context, obj, props)
        validation.store_report_on_settings(props, rep)
        return rep
    except Exception:
        return None


def _tag_redraw():
    overlay.invalidate_cache()
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _clear_region_state(props):
    """Drops the active selection ghost (per-face region overrides are kept)."""
    props.selection_edge_ids = "[]"
    props.region_status = ""
    props.region_reason = ""
    props.region_owner_patch_id = -1
    props.region_gap_mm = 0.0
    props.region_expected_route = ""


def _region_edges_and_scale(props):
    """Live CAD edge dicts plus the scene->mm unit scale and weld tolerance."""
    from . import cad_reference
    edges = remesher.region_edges_from_cache(cad_reference.get_cache())
    scale = float(getattr(props, 'scale_factor', 0.001) or 0.001)
    return edges, scale, remesher.CHAIN_ENDPOINT_TOL_MM * scale


def _surface_patch_types(props):
    """CAD face id -> patch type, for the route gate in `assemble_region`."""
    return {int(p.patch_id): str(p.patch_type) for p in props.patches
            if p.patch_type != 'CURVE'}


def toggle_region_chain(committed, chain, remove=False):
    """Adds (or removes) a hovered chain from the committed edge selection.

    Click-across-corners is the general selection model: a hover chain stops at
    every G1 break, so a region spanning corners is only reachable by clicking
    each chain in. Committed ids keep their click order and never duplicate.
    """
    out = [int(e) for e in committed]
    for raw in chain or []:
        try:
            eid = int(raw)
        except (TypeError, ValueError):
            continue
        if remove:
            if eid in out:
                out.remove(eid)
        elif eid not in out:
            out.append(eid)
    return out


def assemble_committed_region(props, committed):
    """Builds the RegionBuild for a committed edge set against the live cache."""
    edges, scale, tol = _region_edges_and_scale(props)
    return remesher.assemble_region(
        committed, edges, endpoint_tol=tol, unit_scale=scale,
        patch_types=_surface_patch_types(props),
    )


def grow_region_hover(props, edge_id, committed=(), remove=False):
    """Grows the chain under the cursor and previews the *next* commit.

    Preview-only: reads the CAD cache and returns `(chain, build)` for the
    chain itself plus the union a click would produce. It writes no scene
    property, so moving the mouse can never change what a click selects.
    """
    try:
        edge_id = int(edge_id)
    except (TypeError, ValueError):
        return None, None
    if edge_id < 0:
        return None, None
    edges, scale, tol = _region_edges_and_scale(props)
    if not edges or edge_id not in edges:
        return None, None
    chain = remesher.select_chain_from_edge(edge_id, edges, endpoint_tol=tol)
    if not chain:
        return None, None
    preview = toggle_region_chain(committed, chain, remove=remove)
    build = remesher.assemble_region(
        preview, edges, endpoint_tol=tol, unit_scale=scale,
        patch_types=_surface_patch_types(props),
    )
    return chain, build


def _write_region_state(props, build):
    """Mirrors a RegionBuild into the scene so the overlay/panel can read it."""
    props.selection_edge_ids = json.dumps([int(e) for e in build.edge_ids])
    props.region_status = build.status
    props.region_reason = build.reason
    props.region_owner_patch_id = int(build.owner_patch_id)
    props.region_gap_mm = float(build.gap_mm)
    props.region_expected_route = str(build.expected_route)


def apply_region_click(props, chain, committed, remove=False):
    """Commits one hovered chain into the region selection.

    Union (or subtract) -> re-validate -> write the region state -> commit a
    READY loop to its owner face. Returns `(committed_ids, build)`. Separate
    from the operator so the click semantics are exercisable without a
    viewport; the viewport only chooses which chain was clicked.
    """
    committed = toggle_region_chain(committed, chain, remove=remove)
    build = assemble_committed_region(props, committed)
    if build.status in ('', 'EMPTY'):
        _clear_region_state(props)
    else:
        _write_region_state(props, build)
    _commit_region_to_face(props, build)
    return committed, build


def _commit_region_to_face(props, build):
    """Writes a READY region's loop to its owner face's region override.

    The dispatch reads the face's `region_edge_ids` first and falls back to
    `edge_ids`, so a region is only real once it lands on the override. Writing
    the override (not `edge_ids`) is what lets an interior loop build without
    destroying the imported boundary that display/isolation/adjacency use.
    The owner face is also made active/selected: an edge pick sets
    `selected_cad_face_id = -1`, and `Remesh Selected` needs the face.
    """
    if build is None or build.status != 'READY' or build.owner_patch_id < 0:
        return False
    owner = int(build.owner_patch_id)
    loop = json.dumps([int(e) for e in build.edge_ids])
    for i, item in enumerate(props.patches):
        if item.patch_type == 'CURVE':
            continue
        if int(item.patch_id) == owner:
            item.region_edge_ids = loop
            # Seed the spinners from the policy the build would use, so they
            # open at the real count. A re-commit replaces them wholesale.
            remesher.seed_region_edge_segments(props, item)
            item.region_seam_used = bool(build.seam_used)
            item.selected = True
            props.active_patch_index = i
        else:
            item.selected = False
    props.selected_entity_type = 'FACE'
    props.selected_cad_face_id = owner
    props.selected_edge_id = -1
    # Move the gizmo off the last edge pick (`CURVE_EASE`) onto the face the
    # region belongs to, matching what a direct face click would show.
    from . import cad_reference
    rec = cad_reference.get_cache().get_face(owner)
    if rec is not None:
        props.gizmo_offset = tuple(rec.center)
        props.gizmo_normal = tuple(rec.normal)
        props.gizmo_tangent = tuple(rec.tangent)
        props.gizmo_mode = 'FACE_RETOPO'
    return True


def clear_region_override(props):
    """Clears the committed region on its owner face, override and counts.

    A region outlives the modal selection that committed it, so the owner is
    taken from the live region state, then the selected face, then any face
    that still carries a non-empty override. Returns False when there is
    nothing to clear.
    """
    owner = int(getattr(props, 'region_owner_patch_id', -1))
    if owner < 0:
        owner = int(getattr(props, 'selected_cad_face_id', -1))
    target = None
    if owner >= 0:
        target = next(
            (p for p in props.patches
             if p.patch_type != 'CURVE' and int(p.patch_id) == owner), None)
    if target is None or not target.region_edge_ids or target.region_edge_ids == "[]":
        target = next(
            (p for p in props.patches
             if p.patch_type != 'CURVE'
             and p.region_edge_ids not in ('', "[]")), None)
    if target is None:
        return False
    target.region_edge_ids = "[]"
    target.region_edge_segments.clear()
    target.region_seam_used = False
    _clear_region_state(props)
    return True



# ---------------------------------------------------------------------------
# 1. STEP Import to Native Blender NURBS
# ---------------------------------------------------------------------------

class CADORIGAMI_OT_import_step(bpy.types.Operator, ImportHelper):
    """Import a .STEP CAD file as authoritative CAD B-Rep reference (no NURBS conversion)."""
    bl_idname = "cad_origami.import_step"
    bl_label = "Import STEP (CAD Reference)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".step"
    filter_glob: StringProperty(
        default="*.step;*.stp;*.STEP;*.STP",
        options={'HIDDEN'},
    )

    def execute(self, context):
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, f"STEP file not found: {self.filepath}")
            return {'CANCELLED'}

        props = context.scene.cad_origami
        try:
            summary = cad_step.import_step_reference(context, self.filepath, props)
        except Exception as exc:
            self.report({'ERROR'}, f"STEP import failed: {exc}")
            return {'CANCELLED'}

        overlay.invalidate_cache()
        _tag_redraw()
        c = summary["counts"]
        self.report(
            {'INFO'},
            (
                f"Imported CAD reference: {summary['total_surfaces']} faces "
                f"({c['PLANAR_FACE']} planar, {c['CURVED_FACE']} curved, "
                f"{c['FILLET']} fillet, {c['CHAMFER']} chamfer) and "
                f"{summary['total_curves']} CAD edges."
            ),
        )
        return {'FINISHED'}


class CADORIGAMI_OT_select_cad_face(bpy.types.Operator):
    """Pick a CAD face/edge in the 3D viewport (LMB select, RMB/Esc finish)."""
    bl_idname = "cad_origami.select_cad_face"
    bl_label = "Select CAD Face/Edge"
    bl_options = {'REGISTER', 'UNDO'}

    x: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})
    y: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def _pick(self, context, event):
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return None
        from . import cad_reference
        coord = (event.mouse_region_x, event.mouse_region_y)
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        cache = cad_reference.get_cache()
        face_hit = cache.raycast(origin, direction)
        edge_hit = cache.raycast_edge(origin, direction, radius=0.015)
        if edge_hit and (not face_hit or edge_hit["distance"] <= face_hit["distance"] * 1.02):
            return ("EDGE", edge_hit)
        if face_hit:
            return ("FACE", face_hit)
        if edge_hit:
            return ("EDGE", edge_hit)
        return None

    def _pick_edge(self, context, event):
        """Edge-only pick for hover chain preview (edges before faces)."""
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return None
        from . import cad_reference
        coord = (event.mouse_region_x, event.mouse_region_y)
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        return cad_reference.get_cache().raycast_edge(origin, direction, radius=0.015)

    def _hover_chain(self, context, edge_id, remove=False):
        """Grows the chain under the cursor and previews the next commit.

        Hover is preview-only: it writes operator-local state and returns the
        build a click would produce. Nothing here touches the selection state
        or the face rows, so moving the mouse can never change a click.
        """
        chain, build = grow_region_hover(
            context.scene.cad_origami, edge_id,
            getattr(self, '_committed_ids', []), remove=remove)
        if chain:
            self._hover_ids = list(chain)
        return chain, build

    def _committed_build(self, context):
        """RegionBuild for the currently committed selection (None when empty)."""
        committed = list(getattr(self, '_committed_ids', []))
        if not committed:
            return None
        build = assemble_committed_region(context.scene.cad_origami, committed)
        return build if build.status not in ('', 'EMPTY') else None

    def _preview_committed(self, context, hover_build=None):
        overlay.set_region_preview(
            self._committed_build(context), context.scene.cad_origami, hover_build)

    def _click_at(self, context, event):
        """One LMB press: an edge toggles its chain into the committed region."""
        props = context.scene.cad_origami
        remove = bool(getattr(event, 'shift', False))
        edge_hit = self._pick_edge(context, event)
        eid = int(edge_hit["edge_id"]) if edge_hit else -1
        if eid < 0:
            ok, msg = self._apply_hit(context, self._pick(context, event))
            self.report({'INFO'} if ok else {'WARNING'}, msg)
            return False
        self._last_hover_eid = eid
        chain, _preview = self._hover_chain(context, eid, remove=remove)
        if not chain:
            ok, msg = self._apply_hit(context, self._pick(context, event))
            self.report({'INFO'} if ok else {'WARNING'}, msg)
            return False
        # Keep today's edge pick (curve panel/gizmo) before the region commit;
        # a READY region then promotes the owner face to active/selected.
        self._apply_hit(context, ("EDGE", edge_hit))
        self._committed_ids, build = apply_region_click(
            props, chain, getattr(self, '_committed_ids', []), remove=remove)
        _, hover_build = self._hover_chain(context, eid, remove=remove)
        self._preview_committed(context, hover_build)
        if build.status == 'READY':
            self.report({'INFO'}, "Region READY on face %d: %d edges committed."
                        % (int(build.owner_patch_id), len(build.edge_ids)))
        else:
            self.report({'INFO'}, "Region %s: %s" % (build.status, build.reason))
        _tag_redraw()
        return True

    def _restore_face_edge_ids(self, props):
        """Esc cancels the session: restore each face's pre-modal build loop.

        M2c commits write the per-face `region_edge_ids` override, so that is
        what has to be put back. `edge_ids` is restored too for modal sessions
        opened against a pre-M2c scene state; a commit no longer writes it.
        """
        saved_edges = getattr(self, '_saved_edge_ids', None) or {}
        saved_regions = getattr(self, '_saved_region_ids', None) or {}
        for item in props.patches:
            if item.patch_type == 'CURVE':
                continue
            pid = int(item.patch_id)
            prev_edges = saved_edges.get(pid)
            if prev_edges is not None:
                item.edge_ids = prev_edges
            prev_region = saved_regions.get(pid)
            if prev_region is not None:
                item.region_edge_ids = prev_region

    def _apply_hit(self, context, hit):
        props = context.scene.cad_origami
        from . import cad_reference
        if not hit:
            props.selected_entity_type = 'NONE'
            props.selected_cad_face_id = -1
            props.selected_edge_id = -1
            self._committed_ids = []
            _clear_region_state(props)
            overlay.clear_tool_preview()
            for item in props.patches:
                item.selected = False
            overlay.invalidate_cache(); _tag_redraw()
            return False, "Selection cleared."

        kind, data = hit
        if kind == 'FACE':
            fid = int(data["face_id"])
            self._committed_ids = []
            _clear_region_state(props)
            overlay.clear_tool_preview()
            for i, item in enumerate(props.patches):
                if item.patch_type != 'CURVE' and int(item.patch_id) == fid:
                    props.active_patch_index = i
                    item.selected = True
                elif item.patch_type != 'CURVE':
                    item.selected = False
            props.selected_entity_type = 'FACE'
            props.selected_cad_face_id = fid
            props.selected_edge_id = -1
            obj = props.retopo_object
            if obj is not None and obj.type == 'MESH' and context.mode == 'EDIT_MESH' and context.active_object == obj:
                bm = bmesh.from_edit_mesh(obj.data)
                layer = bm.faces.layers.int.get("cad_origami_patch_id")
                if layer:
                    for f in bm.faces:
                        f.select = (int(f[layer]) == fid)
                    bmesh.update_edit_mesh(obj.data)
            rec = cad_reference.get_cache().get_face(fid)
            if rec:
                props.gizmo_offset = tuple(rec.center)
                props.gizmo_normal = tuple(rec.normal)
                props.gizmo_tangent = tuple(rec.tangent)
                props.gizmo_mode = 'FACE_RETOPO'
            overlay.invalidate_cache(); _tag_redraw()
            return True, f"Selected CAD face {fid}."

        eid = int(data["edge_id"])
        props.selected_entity_type = 'EDGE'
        props.selected_edge_id = eid
        props.selected_cad_face_id = -1
        found = False
        for i, item in enumerate(props.patches):
            if item.patch_type == 'CURVE':
                try:
                    eids = json.loads(item.edge_ids) if item.edge_ids else []
                except Exception:
                    eids = []
                if eid in [int(x) for x in eids] or int(item.patch_id) == eid:
                    props.active_patch_index = i
                    item.selected = True
                    found = True
                else:
                    item.selected = False
            else:
                item.selected = False
        props.gizmo_offset = tuple(data.get("location", props.gizmo_offset))
        props.gizmo_mode = 'CURVE_EASE'
        overlay.invalidate_cache(); _tag_redraw()
        role = data.get('role', 'EDGE')
        return True, f"Selected CAD edge {eid} ({role})."

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, "Run Select CAD Face/Edge from the 3D viewport.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        _clear_region_state(props)
        overlay.clear_tool_preview()
        self._last_hover_eid = -1
        self._hover_ids = []
        self._committed_ids = []
        self._saved_edge_ids = {
            int(p.patch_id): p.edge_ids for p in props.patches
            if p.patch_type != 'CURVE'
        }
        self._saved_region_ids = {
            int(p.patch_id): p.region_edge_ids for p in props.patches
            if p.patch_type != 'CURVE'
        }
        self._click_at(context, event)
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set(
            "CADOrigami: LMB add edge chain | Shift+LMB remove | RMB finish (keep) | Esc cancel")
        return {'RUNNING_MODAL'}

    def execute(self, context):
        self.report({'INFO'}, "Use Select CAD Face/Edge in the 3D viewport (LMB).")
        return {'CANCELLED'}

    def modal(self, context, event):
        props = context.scene.cad_origami
        if event.type in {'RIGHTMOUSE', 'ESC'}:
            if event.type == 'ESC':
                self._restore_face_edge_ids(props)
                self._committed_ids = []
                _clear_region_state(props)
            self._last_hover_eid = -1
            self._hover_ids = []
            overlay.clear_tool_preview()
            if context.area:
                context.area.header_text_set(None)
            _tag_redraw()
            return {'FINISHED'}
        if event.type == 'MOUSEMOVE' and context.area and context.area.type == 'VIEW_3D':
            edge_hit = self._pick_edge(context, event)
            eid = int(edge_hit["edge_id"]) if edge_hit else -1
            if eid != getattr(self, "_last_hover_eid", -1):
                self._last_hover_eid = eid
                _chain, hover_build = self._hover_chain(context, eid)
                self._preview_committed(context, hover_build)
                _tag_redraw()
            return {'PASS_THROUGH'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and context.area and context.area.type == 'VIEW_3D':
            # The click runs the hover growth itself, so a click without a
            # preceding mouse-move still commits the chain under the cursor.
            self._click_at(context, event)
            return {'RUNNING_MODAL'}
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'N', 'NUMPAD_PERIOD'}:
            return {'PASS_THROUGH'}
        return {'PASS_THROUGH'}


class CADORIGAMI_OT_clear_region_override(bpy.types.Operator):
    """Remove the committed interior region so the face builds its boundary again."""
    bl_idname = "cad_origami.clear_region_override"
    bl_label = "Clear Region Override"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context.scene, 'cad_origami', None) is not None

    def execute(self, context):
        props = context.scene.cad_origami
        if not clear_region_override(props):
            self.report({'WARNING'}, "No committed region to clear.")
            return {'CANCELLED'}
        overlay.invalidate_cache()
        _tag_redraw()
        self.report({'INFO'}, "Region cleared; the face builds its imported boundary.")
        return {'FINISHED'}


class CADORIGAMI_OT_apply_face_density(bpy.types.Operator):
    """Remesh only the active/selected CAD face at the chosen Quad Density."""
    bl_idname = "cad_origami.apply_face_density"
    bl_label = "Apply Quad Density"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context.scene, 'cad_origami', None) is not None

    def execute(self, context):
        props = context.scene.cad_origami
        ap = props.get_active_patch()
        if ap is None or ap.patch_type == 'CURVE':
            self.report({'WARNING'}, "Select a CAD face first (patch list or Select CAD Face).")
            return {'CANCELLED'}
        density = max(1, int(props.face_density))
        props.quad_density = density
        props.selected_cad_face_id = int(ap.patch_id)
        try:
            res = remesher.remesh_patches(context, props, scope='SELECTED')
        except Exception as exc:
            self.report({'ERROR'}, f"Face density remesh failed: {exc}")
            return {'CANCELLED'}
        _sync_stats(context, props.retopo_object)
        overlay.invalidate_cache(); _tag_redraw()
        self.report({'INFO'}, f"Applied Quad Density {density} to selected face (Match Neighbor Density={'ON' if props.match_neighbor_density else 'OFF'}).")
        return {'FINISHED'}


class CADORIGAMI_OT_relieve_face_edges(bpy.types.Operator):
    """Relieve/ease selected face boundary edges (NURBS-projected, seam-safe)."""
    bl_idname = "cad_origami.relieve_face_edges"
    bl_label = "Relieve Edges"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a retopo mesh to relieve edges.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        cache = rf_core.PatchTargetCache(); cache.build_from_scene(context, visible_only=False)
        bm = bmesh.from_edit_mesh(obj.data)
        layer = bm.faces.layers.int.get('cad_origami_patch_id')
        ap = props.get_active_patch()
        target_pid = int(ap.patch_id) if ap and ap.patch_type!='CURVE' else None
        edges = []
        for e in bm.edges:
            if not e.link_faces:
                continue
            is_boundary = len(e.link_faces)==1 or (len(e.link_faces)==2 and layer and e.link_faces[0][layer]!=e.link_faces[1][layer])
            if not is_boundary:
                continue
            if target_pid is None or (layer and any(int(f[layer])==target_pid for f in e.link_faces)):
                edges.append(e); e.select = True
        if not edges:
            edges = [e for e in bm.edges if e.select]
        moved = flow_tools.ease_edge_chains(
            bm, edges,
            strength=max(0.0, min(1.0, float(props.face_relief))),
            tension=props.ease_tension,
            curvature_blend=props.ease_curvature_blend,
            iterations=max(1,int(props.ease_iterations)),
            preserve_boundaries=bool(props.lock_shared_boundaries),
            obj_matrix=obj.matrix_world,
            target_cache=cache,
            snap_strength=props.surface_snap_strength,
        )
        bmesh.update_edit_mesh(obj.data)
        overlay.invalidate_cache(); _tag_redraw()
        self.report({'INFO'}, f"Relieved edges ({moved} verts). Lock Shared Boundaries={'ON' if props.lock_shared_boundaries else 'OFF'}.")
        return {'FINISHED'}


class CADORIGAMI_OT_relieve_ngons(bpy.types.Operator):
    """Relieve N-gons on/adjacent to selected face by splitting/redirecting flow."""
    bl_idname = "cad_origami.relieve_ngons"
    bl_label = "N-Gon Relief"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a retopo mesh for N-gon relief.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        if not props.ngon_relief_enabled:
            self.report({'INFO'}, "N-Gon Relief is disabled.")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(obj.data)
        layer = bm.faces.layers.int.get('cad_origami_patch_id')
        ap = props.get_active_patch()
        target_pid = int(ap.patch_id) if ap and ap.patch_type!='CURVE' else None
        cache = rf_core.PatchTargetCache(); cache.build_from_scene(context, visible_only=False)
        ngons, _poles = flow_tools.find_ngons_and_poles(bm, props.flow_max_pole_valence)
        targets=[]
        for f in ngons:
            if target_pid is None or (layer and int(f[layer])==target_pid):
                targets.append(f)
        if target_pid is not None and layer:
            for f in ngons:
                if f in targets: continue
                if any((layer and int(nf[layer])==target_pid) for e in f.edges for nf in e.link_faces):
                    targets.append(f)
        origin_w, cut_n_w, cut_d_w = props.get_flow_plane_frame()
        splits=0
        for f in list(targets):
            if not f.is_valid: continue
            got = flow_tools.split_ngon_face(bm, f, mode=props.flow_split_mode,
                cut_origin_world=origin_w, cut_normal_world=cut_n_w, preferred_dir_world=cut_d_w,
                align_to_fillets=props.flow_align_to_fillets, obj_matrix=obj.matrix_world,
                target_cache=cache, snap_strength=props.surface_snap_strength)
            if got: splits += 1
        bmesh.update_edit_mesh(obj.data)
        overlay.invalidate_cache(); _tag_redraw()
        self.report({'INFO'}, f"N-Gon Relief split {splits} face(s).")
        return {'FINISHED'}


class CADORIGAMI_OT_match_neighbor_density(bpy.types.Operator):
    """Sync selected face density as the target for adjacent faces."""
    bl_idname = "cad_origami.match_neighbor_density"
    bl_label = "Match Neighbor Density"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props=context.scene.cad_origami
        ap = props.get_active_patch()
        if ap is None or ap.patch_type=='CURVE':
            self.report({'WARNING'}, "Select a CAD face first.")
            return {'CANCELLED'}
        props.match_neighbor_density = True
        props.quad_density = max(1, int(props.face_density))
        self.report({'INFO'}, f"Match Neighbor Density enabled (target {props.quad_density}).")
        return {'FINISHED'}
# ---------------------------------------------------------------------------
# 2. Patch Selection, Isolation & Manual Re-Classification
# ---------------------------------------------------------------------------

class CADORIGAMI_OT_select_patches(bpy.types.Operator):
    """Select NURBS patches/curves by classification, active object, or all/none."""
    bl_idname = "cad_origami.select_patches"
    bl_label = "Select Patches"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(
        name="Mode",
        items=[
            ('PLANAR_FACE', "Planar", "Select planar patches"),
            ('CURVED_FACE', "Curved", "Select curved patches"),
            ('FILLET', "Fillet", "Select fillet patches"),
            ('CHAMFER', "Chamfer", "Select chamfer patches"),
            ('CURVE', "Curves", "Select NURBS curves"),
            ('FROM_ACTIVE', "From Active/Curve", "Select patches adjacent to active/selected curve or object"),
            ('ALL', "All", "Select all patches"),
            ('NONE', "None", "Clear patch selection"),
        ],
        default='ALL',
    )

    def execute(self, context):
        props = context.scene.cad_origami
        if context.active_object is not None and context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bpy.ops.object.select_all(action='DESELECT')
        target_ids = set()

        if self.mode == 'FROM_ACTIVE':
            active = props.get_active_patch()
            if active is not None:
                if active.patch_type == 'CURVE':
                    try:
                        target_ids.update(int(pid) for pid in json.loads(active.adj_patch_ids))
                    except Exception:
                        pass
                else:
                    target_ids.add(active.patch_id)
            for obj in context.selected_objects:
                if "cad_origami_patch_id" in obj:
                    target_ids.add(int(obj["cad_origami_patch_id"]))
                if "cad_origami_adj_patches" in obj:
                    try:
                        target_ids.update(int(pid) for pid in json.loads(obj["cad_origami_adj_patches"]))
                    except Exception:
                        pass

        count = 0
        for idx, item in enumerate(props.patches):
            sel = False
            if self.mode == 'ALL':
                sel = True
            elif self.mode == 'NONE':
                sel = False
            elif self.mode == 'FROM_ACTIVE':
                sel = item.patch_id in target_ids
            else:
                sel = (item.patch_type == self.mode)

            item.selected = sel
            obj = item.surface_object if item.patch_type != 'CURVE' else item.curve_object
            if obj is not None and obj.name in bpy.data.objects:
                obj.select_set(sel)
                if sel and count == 0:
                    context.view_layer.objects.active = obj
                    props.active_patch_index = idx
            if sel:
                count += 1

        _tag_redraw()
        self.report({'INFO'}, f"Selected {count} patches ({self.mode}).")
        return {'FINISHED'}


class CADORIGAMI_OT_isolate_patch(bpy.types.Operator):
    """Isolate selected/active patch(es) or restore visibility of all patches."""
    bl_idname = "cad_origami.isolate_patch"
    bl_label = "Isolate / Restore Patches"
    bl_options = {'REGISTER', 'UNDO'}

    restore_all: BoolProperty(name="Restore All", default=False)

    def execute(self, context):
        props = context.scene.cad_origami
        if len(props.patches) == 0:
            return {'CANCELLED'}

        if self.restore_all or props.is_isolated:
            for item in props.patches:
                item.visible = True
            props.is_isolated = False
            _tag_redraw()
            self.report({'INFO'}, "Restored visibility for all patches.")
            return {'FINISHED'}

        keep_ids = {item.patch_id for item in props.patches if item.selected}
        if not keep_ids:
            active = props.get_active_patch()
            if active is not None:
                keep_ids.add(active.patch_id)
                try:
                    for apid in json.loads(active.adj_patch_ids):
                        keep_ids.add(int(apid))
                except Exception:
                    pass

        if not keep_ids:
            self.report({'WARNING'}, "No patch selected to isolate.")
            return {'CANCELLED'}

        for item in props.patches:
            item.visible = (item.patch_id in keep_ids)
        props.is_isolated = True
        _tag_redraw()
        self.report({'INFO'}, f"Isolated {len(keep_ids)} patch(es).")
        return {'FINISHED'}


class CADORIGAMI_OT_override_patch_type(bpy.types.Operator):
    """Manually re-classify selected or active patches."""
    bl_idname = "cad_origami.override_patch_type"
    bl_label = "Override Patch Type"
    bl_options = {'REGISTER', 'UNDO'}

    new_type: EnumProperty(
        name="New Classification",
        items=[
            ('PLANAR_FACE', "Planar Face", "Re-classify as Planar Face"),
            ('CURVED_FACE', "Curved Face", "Re-classify as Curved Face"),
            ('FILLET', "Fillet", "Re-classify as Fillet"),
            ('CHAMFER', "Chamfer", "Re-classify as Chamfer"),
        ],
        default='FILLET',
    )

    def execute(self, context):
        props = context.scene.cad_origami
        targets = [p for p in props.patches if p.selected and p.patch_type != 'CURVE']
        if not targets:
            active = props.get_active_patch()
            if active is not None and active.patch_type != 'CURVE':
                targets = [active]

        if not targets:
            self.report({'WARNING'}, "Select at least one surface patch to re-classify.")
            return {'CANCELLED'}

        target_ids = set()
        for item in targets:
            item.patch_type = self.new_type
            target_ids.add(item.patch_id)

        # Update counts
        props.stat_patch_planar = sum(1 for p in props.patches if p.patch_type == 'PLANAR_FACE')
        props.stat_patch_curved = sum(1 for p in props.patches if p.patch_type == 'CURVED_FACE')
        props.stat_patch_fillet = sum(1 for p in props.patches if p.patch_type in ('FILLET', 'CHAMFER'))

        # Update existing retopo mesh face tags & materials if present
        retopo_obj = props.retopo_object
        if retopo_obj is not None and retopo_obj.type == 'MESH' and retopo_obj.data is not None:
            mat_slot_map = {'PLANAR_FACE': 0, 'CURVED_FACE': 1, 'FILLET': 2, 'CHAMFER': 3}
            new_slot = mat_slot_map.get(self.new_type, 1)
            new_ptype_int = remesher.PATCH_TYPE_TO_INT.get(self.new_type, 1)
            bm = bmesh.new()
            bm.from_mesh(retopo_obj.data)
            pid_layer = bm.faces.layers.int.get("cad_origami_patch_id")
            ptype_layer = bm.faces.layers.int.get("cad_origami_patch_type")
            if pid_layer is not None:
                for f in bm.faces:
                    if f[pid_layer] in target_ids:
                        if ptype_layer is not None:
                            f[ptype_layer] = new_ptype_int
                        if new_slot < len(retopo_obj.data.materials):
                            f.material_index = new_slot
            bm.to_mesh(retopo_obj.data)
            bm.free()
            retopo_obj.data.update()

        _tag_redraw()
        self.report({'INFO'}, f"Re-classified {len(targets)} patch(es) to {self.new_type}.")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# 3. Patch-Aware Quad Remesher
# ---------------------------------------------------------------------------

class CADORIGAMI_OT_remesh_patches(bpy.types.Operator):
    """Generate a patch-aware, NURBS-snapped quad retopology mesh."""
    bl_idname = "cad_origami.remesh_patches"
    bl_label = "Patch-Aware Quad Remesh"
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(
        name="Scope",
        items=[
            ('ALL_VISIBLE', "All Visible", "Remesh all visible NURBS patches"),
            ('SELECTED', "Selected Patches", "Remesh selected/active NURBS patches"),
            ('FROM_CURVE', "From Selected Curve", "Remesh patches adjacent to selected NURBS curve"),
        ],
        default='ALL_VISIBLE',
    )

    def execute(self, context):
        props = context.scene.cad_origami
        try:
            res = remesher.remesh_patches(context, props, scope=self.scope)
        except Exception as exc:
            self.report({'ERROR'}, f"Remesh failed: {exc}")
            return {'CANCELLED'}

        retopo_obj = bpy.data.objects.get(res["object_name"])
        if retopo_obj is not None:
            _sync_stats(context, retopo_obj)
        _tag_redraw()
        self.report(
            {'INFO'},
            (
                f"Remeshed {res['patches_remeshed']} patches -> "
                f"{res['quads']} Quads, {res['tris']} Tris, {res['ngons']} N-gons."
            ),
        )
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# 4. N-Gon Flow Separator (Interactive Modal + Batch)
# ---------------------------------------------------------------------------

class CADORIGAMI_OT_ngon_flow_separator(bpy.types.Operator):
    """Interactive modal N-Gon Flow Separator with live split-chord preview and Ctrl+Z undo."""
    bl_idname = "cad_origami.ngon_flow_separator"
    bl_label = "Interactive Flow Cut"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def _update_preview(self, context):
        props = context.scene.cad_origami
        obj = self._obj
        bm = bmesh.from_edit_mesh(obj.data)
        mw = obj.matrix_world
        ngons, poles = flow_tools.find_ngons_and_poles(bm, props.flow_max_pole_valence)

        lines = []
        points = []
        tris = []
        origin_w, cut_n_w, cut_d_w = props.get_flow_plane_frame()

        for f in ngons:
            verts_w = [mw @ v.co for v in f.verts]
            for i in range(1, len(verts_w) - 1):
                tris.extend((tuple(verts_w[0]), tuple(verts_w[i]), tuple(verts_w[i + 1])))
            chords = flow_tools.compute_ngon_flow_chords(
                bm,
                f,
                preferred_dir=cut_d_w if props.flow_split_mode == 'PLANE_CUT' else None,
                align_to_fillets=props.flow_align_to_fillets,
            )
            for va, vb in chords:
                lines.append(tuple(mw @ va.co))
                lines.append(tuple(mw @ vb.co))

        for v in poles:
            points.append(tuple(mw @ v.co))

        hud = [
            f"CADOrigami N-Gon Flow Separator | Mode: {props.flow_split_mode} | Angle: {math.degrees(props.gizmo_flow_angle):.0f} deg",
            f"Detected: {len(ngons)} N-gon(s), {len(poles)} High-Valence Pole(s)",
            "LMB/Space: Split All N-gons | M: Cycle Mode | Wheel/R: Rotate Flow | Ctrl+Z: Undo | Enter: Commit | RMB/Esc: Cancel",
        ]
        overlay.set_tool_preview(
            lines=[((0.15, 0.95, 1.0, 0.95), lines, 2.5)] if lines else [],
            tris=[((1.0, 0.2, 0.55, 0.35), tris)] if tris else [],
            points=[((1.0, 0.85, 0.1, 0.95), points, 8.0)] if points else [],
            hud_lines=hud,
        )
        if context.area:
            context.area.tag_redraw()

    def _apply_split(self, context):
        props = context.scene.cad_origami
        bm = bmesh.from_edit_mesh(self._obj.data)
        self._undo.push(bm, "split_ngons")
        ngons, poles = flow_tools.find_ngons_and_poles(bm, props.flow_max_pole_valence)
        sel_ngons = [f for f in ngons if f.select]
        targets = sel_ngons if sel_ngons else ngons

        origin_w, cut_n_w, cut_d_w = props.get_flow_plane_frame()
        if props.flow_split_mode == 'POLE_REDIRECT':
            flow_tools.redirect_pole_flow(
                bm,
                verts=poles,
                max_pole_valence=props.flow_max_pole_valence,
                obj_matrix=self._obj.matrix_world,
                target_cache=self._cache,
                snap_strength=props.surface_snap_strength,
            )
        else:
            for f in list(targets):
                if f.is_valid:
                    flow_tools.split_ngon_face(
                        bm,
                        f,
                        mode=props.flow_split_mode,
                        cut_origin_world=origin_w,
                        cut_normal_world=cut_n_w,
                        preferred_dir_world=cut_d_w if props.flow_split_mode == 'PLANE_CUT' else None,
                        align_to_fillets=props.flow_align_to_fillets,
                        obj_matrix=self._obj.matrix_world,
                        target_cache=self._cache,
                        snap_strength=props.surface_snap_strength,
                    )
        bmesh.update_edit_mesh(self._obj.data)

    def _finish(self, context, cancel=False):
        overlay.clear_tool_preview()
        self._fsm.clear_status(context)
        if cancel:
            bm = bmesh.from_edit_mesh(self._obj.data)
            self._undo.rollback(bm)
            bmesh.update_edit_mesh(self._obj.data)
            _tag_redraw()
            return {'CANCELLED'}
        _sync_stats(context, self._obj)
        rf_core.UndoSession.push_blender_undo("CADOrigami N-Gon Flow Separator")
        _tag_redraw()
        return {'FINISHED'}

    def _on_main(self, context, event):
        props = context.scene.cad_origami
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return ('CANCELLED', None)
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            return ('FINISHED', None)
        if event.type == 'Z' and event.value == 'PRESS' and event.ctrl:
            bm = bmesh.from_edit_mesh(self._obj.data)
            self._undo.undo(bm)
            bmesh.update_edit_mesh(self._obj.data)
            self._update_preview(context)
            return {'RUNNING_MODAL'}
        if event.type == 'M' and event.value == 'PRESS':
            modes = ('AUTO_ALIGN', 'PLANE_CUT', 'QUAD_GRID', 'POLE_REDIRECT')
            idx = (modes.index(props.flow_split_mode) + 1) % len(modes)
            props.flow_split_mode = modes[idx]
            self._update_preview(context)
            return {'RUNNING_MODAL'}
        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'R'} and event.value == 'PRESS':
            step = math.radians(15.0) * (-1.0 if event.type == 'WHEELDOWNMOUSE' else 1.0)
            props.gizmo_flow_angle += step
            self._update_preview(context)
            return {'RUNNING_MODAL'}
        if event.type in {'LEFTMOUSE', 'SPACE'} and event.value == 'PRESS':
            self._apply_split(context)
            self._update_preview(context)
            return {'RUNNING_MODAL'}
        if event.type in {'MIDDLEMOUSE'} or event.alt:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def invoke(self, context, event):
        obj = _get_target_retopo_object(context)
        if obj is None:
            self.report({'WARNING'}, "No retopology mesh object active.")
            return {'CANCELLED'}

        self._obj = obj
        _ensure_edit_mode(context, obj)

        self._cache = rf_core.PatchTargetCache()
        self._cache.build_from_scene(context, visible_only=False)

        bm = bmesh.from_edit_mesh(obj.data)
        self._undo = rf_core.UndoSession(obj)
        self._undo.begin(bm)

        self._fsm = rf_core.ModalFSM("main")
        self._fsm.register_state(
            "main",
            self._on_main,
            status_hint="N-Gon Flow Separator: LMB/Space=Split | M=Mode | Wheel/R=Angle | Ctrl+Z=Undo | Enter=Commit | Esc=Cancel",
        )
        self._fsm.update_status(context)
        self._update_preview(context)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        ret = self._fsm.handle_event(context, event)
        if ret == 'FINISHED':
            return self._finish(context, cancel=False)
        if ret == 'CANCELLED':
            return self._finish(context, cancel=True)
        return ret

    def execute(self, context):
        return bpy.ops.cad_origami.split_ngons_batch()


class CADORIGAMI_OT_split_ngons_batch(bpy.types.Operator):
    """Detect and split selected (or all) N-gons along hard-surface quad flow."""
    bl_idname = "cad_origami.split_ngons_batch"
    bl_label = "Split Selected N-Gons"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        props = context.scene.cad_origami
        was_object = (context.mode != 'EDIT_MESH')
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a mesh object to split N-gons.")
            return {'CANCELLED'}

        cache = rf_core.PatchTargetCache()
        cache.build_from_scene(context, visible_only=False)

        bm = bmesh.from_edit_mesh(obj.data)
        ngons, poles = flow_tools.find_ngons_and_poles(bm, props.flow_max_pole_valence)
        sel_ngons = [f for f in ngons if f.select]
        targets = sel_ngons if sel_ngons else ngons

        origin_w, cut_n_w, cut_d_w = props.get_flow_plane_frame()
        total_splits = 0

        if props.flow_split_mode == 'POLE_REDIRECT':
            total_splits = flow_tools.redirect_pole_flow(
                bm,
                verts=poles,
                max_pole_valence=props.flow_max_pole_valence,
                obj_matrix=obj.matrix_world,
                target_cache=cache,
                snap_strength=props.surface_snap_strength,
            )
        else:
            for f in list(targets):
                if f.is_valid:
                    total_splits += flow_tools.split_ngon_face(
                        bm,
                        f,
                        mode=props.flow_split_mode,
                        cut_origin_world=origin_w,
                        cut_normal_world=cut_n_w,
                        preferred_dir_world=cut_d_w if props.flow_split_mode == 'PLANE_CUT' else None,
                        align_to_fillets=props.flow_align_to_fillets,
                        obj_matrix=obj.matrix_world,
                        target_cache=cache,
                        snap_strength=props.surface_snap_strength,
                    )

        bmesh.update_edit_mesh(obj.data)
        if was_object:
            bpy.ops.object.mode_set(mode='OBJECT')

        _sync_stats(context, obj)
        _tag_redraw()
        self.report({'INFO'}, f"N-Gon Flow Separator: applied {total_splits} split/redirect operation(s).")
        return {'FINISHED'}


class CADORIGAMI_OT_redirect_poles(bpy.types.Operator):
    """Redirect high-valence poles away from fillet borders."""
    bl_idname = "cad_origami.redirect_poles"
    bl_label = "Redirect Poles"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        props = context.scene.cad_origami
        was_object = (context.mode != 'EDIT_MESH')
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a mesh object to redirect poles.")
            return {'CANCELLED'}

        cache = rf_core.PatchTargetCache()
        cache.build_from_scene(context, visible_only=False)

        bm = bmesh.from_edit_mesh(obj.data)
        sel_verts = [v for v in bm.verts if v.select]
        moved = flow_tools.redirect_pole_flow(
            bm,
            verts=sel_verts if sel_verts else None,
            max_pole_valence=props.flow_max_pole_valence,
            obj_matrix=obj.matrix_world,
            target_cache=cache,
            snap_strength=props.surface_snap_strength,
        )
        bmesh.update_edit_mesh(obj.data)
        if was_object:
            bpy.ops.object.mode_set(mode='OBJECT')

        _sync_stats(context, obj)
        _tag_redraw()
        self.report({'INFO'}, f"Redirected {moved} high-valence pole(s).")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# 5. Edge Easing (Interactive Modal + Direct Apply) & Surface Snap
# ---------------------------------------------------------------------------

def _select_transition_edges_in_bm(bm):
    """Selects edges bordering FILLET/CHAMFER patches (or any patch border if no fillets)."""
    patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
    ptype_layer = bm.faces.layers.int.get("cad_origami_patch_type")
    if patch_layer is None:
        return []

    selected = []
    for e in bm.edges:
        e.select = False
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if f0[patch_layer] != f1[patch_layer]:
                is_fillet_border = True
                if ptype_layer is not None:
                    is_fillet_border = (f0[ptype_layer] in (2, 3)) or (f1[ptype_layer] in (2, 3))
                if is_fillet_border:
                    e.select = True
                    selected.append(e)

    if not selected:
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.link_faces[0][patch_layer] != e.link_faces[1][patch_layer]:
                e.select = True
                selected.append(e)

    bm.select_flush_mode()
    return selected


class CADORIGAMI_OT_select_fillet_transitions(bpy.types.Operator):
    """Select edge loops along flat-to-fillet and patch-to-patch transitions."""
    bl_idname = "cad_origami.select_fillet_transitions"
    bl_label = "Select Fillet Loops"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a mesh object to use this tool.")
            return {'CANCELLED'}
        context.tool_settings.mesh_select_mode = (False, True, False)
        bm = bmesh.from_edit_mesh(obj.data)
        sel = _select_transition_edges_in_bm(bm)
        bmesh.update_edit_mesh(obj.data)
        self.report({'INFO'}, f"Selected {len(sel)} patch transition edge(s).")
        return {'FINISHED'}


class CADORIGAMI_OT_edge_easing(bpy.types.Operator):
    """Ease edge spacing, tension, and transition curvature with live NURBS snapping."""
    bl_idname = "cad_origami.edge_easing"
    bl_label = "Edge Easing / Curve Ease"
    bl_options = {'REGISTER', 'UNDO'}

    interactive: BoolProperty(name="Interactive Modal", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def _apply_from_initial(self, context):
        props = context.scene.cad_origami
        bm = bmesh.from_edit_mesh(self._obj.data)
        # Restore baseline coords before re-applying eased spacing at current slider values
        bm.verts.ensure_lookup_table()
        for vi, co in enumerate(self._base_coords):
            if vi < len(bm.verts):
                bm.verts[vi].co = co.copy()

        edges = [e for e in bm.edges if e.select]
        if not edges:
            edges = _select_transition_edges_in_bm(bm)

        moved = flow_tools.ease_edge_chains(
            bm,
            edges,
            strength=props.ease_strength,
            tension=props.ease_tension,
            curvature_blend=props.ease_curvature_blend,
            iterations=props.ease_iterations,
            preserve_boundaries=props.ease_preserve_boundaries,
            obj_matrix=self._obj.matrix_world,
            target_cache=self._cache,
            snap_strength=props.surface_snap_strength,
        )
        bmesh.update_edit_mesh(self._obj.data)

        mw = self._obj.matrix_world
        line_pts = []
        for e in edges:
            if e.is_valid:
                line_pts.append(tuple(mw @ e.verts[0].co))
                line_pts.append(tuple(mw @ e.verts[1].co))
        overlay.set_tool_preview(
            lines=[((0.25, 0.95, 0.55, 0.95), line_pts, 3.0)] if line_pts else [],
            hud_lines=[
                f"CADOrigami Edge Easing | Strength: {props.ease_strength:.2f} | Tension: {props.ease_tension:+.2f} | Iters: {props.ease_iterations} | Moved: {moved}",
                "Drag X: Strength | Shift+Drag X: Tension | Wheel: Iterations | LMB/Enter: Commit | RMB/Esc: Cancel",
            ],
        )
        if context.area:
            context.area.tag_redraw()

    def _on_main(self, context, event):
        props = context.scene.cad_origami
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return ('CANCELLED', None)
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            return ('FINISHED', None)
        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.value == 'PRESS':
            delta = 1 if event.type == 'WHEELUPMOUSE' else -1
            props.ease_iterations = max(1, min(16, props.ease_iterations + delta))
            self._apply_from_initial(context)
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE':
            dx = (float(event.mouse_x) - self._start_x) * 0.003
            if event.shift:
                props.ease_tension = max(-1.0, min(1.0, self._start_tension + dx))
            else:
                props.ease_strength = max(0.0, min(1.0, self._start_strength + dx))
            self._apply_from_initial(context)
            return {'RUNNING_MODAL'}
        if event.type == 'MIDDLEMOUSE' or event.alt:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def invoke(self, context, event):
        if not self.interactive:
            return self.execute(context)

        obj = _resolve_retopo_object_for_edit(context, self.report)
        if obj is None:
            self.report({'WARNING'}, "Select a mesh object to use Curve Ease.")
            return {'CANCELLED'}
        self._obj = obj
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Could not enter Edit Mode for target mesh.")
            return {'CANCELLED'}

        self._cache = rf_core.PatchTargetCache()
        self._cache.build_from_scene(context, visible_only=False)

        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        self._base_coords = [v.co.copy() for v in bm.verts]
        self._undo = rf_core.UndoSession(obj)
        self._undo.begin(bm)

        props = context.scene.cad_origami
        self._start_x = float(event.mouse_x)
        self._start_strength = float(props.ease_strength)
        self._start_tension = float(props.ease_tension)

        self._fsm = rf_core.ModalFSM("main")
        self._fsm.register_state(
            "main",
            self._on_main,
            status_hint="Edge Easing: Drag=Strength | Shift+Drag=Tension | Wheel=Iters | LMB/Enter=Commit | Esc=Cancel",
        )
        self._fsm.update_status(context)
        self._apply_from_initial(context)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        ret = self._fsm.handle_event(context, event)
        if ret == 'FINISHED':
            overlay.clear_tool_preview()
            self._fsm.clear_status(context)
            _sync_stats(context, self._obj)
            rf_core.UndoSession.push_blender_undo("CADOrigami Edge Easing")
            _tag_redraw()
            return {'FINISHED'}
        if ret == 'CANCELLED':
            overlay.clear_tool_preview()
            self._fsm.clear_status(context)
            bm = bmesh.from_edit_mesh(self._obj.data)
            self._undo.rollback(bm)
            bmesh.update_edit_mesh(self._obj.data)
            _tag_redraw()
            return {'CANCELLED'}
        return ret

    def execute(self, context):
        obj = _get_target_retopo_object(context)
        if obj is None:
            self.report({'WARNING'}, "No retopology mesh object active.")
            return {'CANCELLED'}

        props = context.scene.cad_origami
        was_object = (context.mode != 'EDIT_MESH')
        _ensure_edit_mode(context, obj)

        cache = rf_core.PatchTargetCache()
        cache.build_from_scene(context, visible_only=False)

        bm = bmesh.from_edit_mesh(obj.data)
        edges = [e for e in bm.edges if e.select]
        if not edges:
            edges = _select_transition_edges_in_bm(bm)
        if not edges:
            edges = list(bm.edges)

        moved = flow_tools.ease_edge_chains(
            bm,
            edges,
            strength=props.ease_strength,
            tension=props.ease_tension,
            curvature_blend=props.ease_curvature_blend,
            iterations=props.ease_iterations,
            preserve_boundaries=props.ease_preserve_boundaries,
            obj_matrix=obj.matrix_world,
            target_cache=cache,
            snap_strength=props.surface_snap_strength,
        )
        bmesh.update_edit_mesh(obj.data)
        if was_object:
            bpy.ops.object.mode_set(mode='OBJECT')

        _sync_stats(context, obj)
        _tag_redraw()
        self.report({'INFO'}, f"Edge Easing updated {moved} vertex/vertices.")
        return {'FINISHED'}


class CADORIGAMI_OT_snap_to_nurbs(bpy.types.Operator):
    """Snap retopology mesh vertices back onto their owning NURBS surfaces."""
    bl_idname = "cad_origami.snap_to_nurbs"
    bl_label = "Snap to NURBS Surface"
    bl_options = {'REGISTER', 'UNDO'}

    selected_only: BoolProperty(name="Selected Only", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        props = context.scene.cad_origami
        was_object = (context.mode != 'EDIT_MESH')
        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Select a mesh object to snap.")
            return {'CANCELLED'}

        cache = rf_core.PatchTargetCache()
        if cache.build_from_scene(context, visible_only=False) == 0:
            if was_object:
                bpy.ops.object.mode_set(mode='OBJECT')
            self.report({'WARNING'}, "No NURBS surface patches available to snap onto. Import STEP or generate patches first.")
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(obj.data)
        moved = flow_tools.snap_bmesh_to_nurbs(
            bm,
            obj.matrix_world,
            cache,
            strength=props.surface_snap_strength,
            selected_only=self.selected_only,
        )
        bmesh.update_edit_mesh(obj.data)
        if was_object:
            bpy.ops.object.mode_set(mode='OBJECT')

        _sync_stats(context, obj)
        _tag_redraw()
        self.report({'INFO'}, f"Snapped {moved} vertex/vertices onto NURBS surfaces.")
        return {'FINISHED'}


class CADORIGAMI_OT_align_gizmo_to_selection(bpy.types.Operator):
    """Align the 3D CADOrigami gizmo frame to the current Edit Mode selection or active patch."""
    bl_idname = "cad_origami.align_gizmo_to_selection"
    bl_label = "Align Gizmo to Selection"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context.scene, 'cad_origami', None) is not None

    def execute(self, context):
        props = context.scene.cad_origami
        obj = _get_target_retopo_object(context)

        if obj is not None and context.mode == 'EDIT_MESH' and context.active_object == obj:
            bm = bmesh.from_edit_mesh(obj.data)
            mw = obj.matrix_world
            nmat = mw.inverted_safe().transposed().to_3x3()
            sel_verts = [v for v in bm.verts if v.select]
            sel_faces = [f for f in bm.faces if f.select]
            if sel_faces:
                cent = sum((mw @ f.calc_center_median() for f in sel_faces), Vector((0, 0, 0))) / len(sel_faces)
                norm = sum(((nmat @ f.normal).normalized() for f in sel_faces), Vector((0, 0, 0)))
                if norm.length > 1e-6:
                    norm.normalize()
                else:
                    norm = Vector((0, 0, 1))
                f0 = sel_faces[0]
                tang = (mw @ f0.verts[1].co - mw @ f0.verts[0].co)
                if tang.length > 1e-6:
                    tang.normalize()
                else:
                    tang = Vector((1, 0, 0))
                props.gizmo_offset = tuple(cent)
                props.gizmo_normal = tuple(norm)
                props.gizmo_tangent = tuple(tang)
                _tag_redraw()
                return {'FINISHED'}
            if sel_verts:
                cent = sum((mw @ v.co for v in sel_verts), Vector((0, 0, 0))) / len(sel_verts)
                props.gizmo_offset = tuple(cent)
                _tag_redraw()
                return {'FINISHED'}

        active = props.get_active_patch()
        if active is not None:
            props.gizmo_offset = active.center
            props.gizmo_normal = active.normal
            props.gizmo_tangent = active.tangent
            _tag_redraw()
            return {'FINISHED'}

        return {'CANCELLED'}


# ---------------------------------------------------------------------------
# 6. Validation & Inspection
# ---------------------------------------------------------------------------

class CADORIGAMI_OT_validate_retopo(bpy.types.Operator):
    """Validate quads, N-gons, poles, manifold integrity, and NURBS surface deviation."""
    bl_idname = "cad_origami.validate_retopo"
    bl_label = "Validate Retopology"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if obj is None:
            self.report({'WARNING'}, "No retopo mesh available for validation.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        try:
            rep = validation.validate_retopo_mesh(context, obj, props)
        except Exception as exc:
            self.report({'ERROR'}, f"Validation failed: {exc}")
            return {'CANCELLED'}

        validation.store_report_on_settings(props, rep)
        _tag_redraw()
        self.report(
            {'INFO'} if rep.status == 'PASS' else {'WARNING'},
            (
                f"[{rep.status}] Quads: {rep.quads}, Tris: {rep.tris}, N-gons: {rep.ngons}, "
                f"Poles>{props.flow_max_pole_valence}: {rep.high_valence_poles}, "
                f"MaxDev: {rep.max_dev_mm:.3f}mm"
            ),
        )
        return {'FINISHED'}


class CADORIGAMI_OT_select_validation_issue(bpy.types.Operator):
    """Select faces/verts/edges matching a validation or topology category."""
    bl_idname = "cad_origami.select_validation_issue"
    bl_label = "Select Issue Elements"
    bl_options = {'REGISTER', 'UNDO'}

    issue: EnumProperty(
        name="Issue",
        items=[
            ('NGONS', "N-gons", "Select faces with >4 vertices"),
            ('TRIS', "Triangles", "Select 3-sided faces"),
            ('QUADS', "Quads", "Select 4-sided faces"),
            ('HIGH_POLES', "High Poles", "Select vertices exceeding max pole valence"),
            ('NON_MANIFOLD', "Non-Manifold", "Select non-manifold or open edges"),
            ('FLIPPED_NORMALS', "Flipped Normals", "Select faces whose normals oppose NURBS surface"),
            ('HIGH_DEVIATION', "High Deviation", "Select faces exceeding NURBS deviation tolerance"),
        ],
        default='NGONS',
    )

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'}

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if obj is None:
            self.report({'WARNING'}, "No retopo mesh available.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        rep = validation.validate_retopo_mesh(context, obj, props)
        validation.store_report_on_settings(props, rep)

        if not _ensure_edit_mode(context, obj):
            self.report({'WARNING'}, "Could not enter Edit Mode for target mesh.")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False

        count = 0
        if self.issue == 'HIGH_POLES':
            context.tool_settings.mesh_select_mode = (True, False, False)
            for vi in rep.high_pole_vert_indices:
                if vi < len(bm.verts):
                    bm.verts[vi].select = True
                    count += 1
        elif self.issue == 'NON_MANIFOLD':
            context.tool_settings.mesh_select_mode = (False, True, False)
            for e in bm.edges:
                if len(e.link_faces) != 2:
                    e.select = True
                    count += 1
        else:
            context.tool_settings.mesh_select_mode = (False, False, True)
            if self.issue == 'QUADS':
                indices = [f.index for f in bm.faces if len(f.verts) == 4]
            elif self.issue == 'NGONS':
                indices = rep.ngon_face_indices
            elif self.issue == 'TRIS':
                indices = rep.tri_face_indices
            elif self.issue == 'FLIPPED_NORMALS':
                indices = rep.flipped_face_indices
            else:
                indices = rep.high_dev_face_indices

            for fi in indices:
                if fi < len(bm.faces):
                    bm.faces[fi].select = True
                    count += 1

        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        self.report({'INFO'}, f"Selected {count} element(s) for {self.issue}.")
        return {'FINISHED'}


class CADORIGAMI_OT_export_validation_csv(bpy.types.Operator, ExportHelper):
    """Export validation metrics and patch classification table to CSV."""
    bl_idname = "cad_origami.export_validation_csv"
    bl_label = "Export Validation CSV"

    filename_ext = ".csv"
    filter_glob: StringProperty(default="*.csv", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT','EDIT_MESH'} or getattr(context.scene.cad_origami, 'retopo_object', None) is not None

    def invoke(self, context, event):
        props = context.scene.cad_origami
        stem = os.path.splitext(props.step_filename)[0] if props.step_filename else "cad_origami"
        self.filepath = f"{stem}_validation.csv"
        return super().invoke(context, event)

    def execute(self, context):
        obj = _resolve_retopo_object_for_edit(context, self.report)
        if obj is None:
            self.report({'WARNING'}, "No retopo mesh available for export.")
            return {'CANCELLED'}
        props = context.scene.cad_origami
        rep = validation.validate_retopo_mesh(context, obj, props)
        validation.store_report_on_settings(props, rep)
        try:
            out_path = validation.write_validation_csv(self.filepath, props, rep)
        except OSError as exc:
            self.report({'ERROR'}, f"CSV export failed: {exc}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Exported validation report to {out_path}")
        return {'FINISHED'}


class CADORIGAMI_OT_refresh_overlays(bpy.types.Operator):
    """Rebuild and redraw CADOrigami GPU overlays."""
    bl_idname = "cad_origami.refresh_overlays"
    bl_label = "Refresh Overlays"

    def execute(self, context):
        _tag_redraw()
        return {'FINISHED'}


classes = (
    CADORIGAMI_OT_import_step,
    CADORIGAMI_OT_select_cad_face,
    CADORIGAMI_OT_clear_region_override,
    CADORIGAMI_OT_apply_face_density,
    CADORIGAMI_OT_relieve_face_edges,
    CADORIGAMI_OT_relieve_ngons,
    CADORIGAMI_OT_match_neighbor_density,
    CADORIGAMI_OT_select_patches,
    CADORIGAMI_OT_isolate_patch,
    CADORIGAMI_OT_override_patch_type,
    CADORIGAMI_OT_remesh_patches,
    CADORIGAMI_OT_ngon_flow_separator,
    CADORIGAMI_OT_split_ngons_batch,
    CADORIGAMI_OT_redirect_poles,
    CADORIGAMI_OT_select_fillet_transitions,
    CADORIGAMI_OT_edge_easing,
    CADORIGAMI_OT_snap_to_nurbs,
    CADORIGAMI_OT_align_gizmo_to_selection,
    CADORIGAMI_OT_validate_retopo,
    CADORIGAMI_OT_select_validation_issue,
    CADORIGAMI_OT_export_validation_csv,
    CADORIGAMI_OT_refresh_overlays,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
