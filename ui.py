"""
N-Panel UI for CADOrigami (`VIEW_3D` -> `UI` -> `CADOrigami`).
"""

import json

import bpy


def _patch_icon(patch_type):
    return {
        'PLANAR_FACE': 'MESH_PLANE',
        'CURVED_FACE': 'SPHERE',
        'FILLET': 'SURFACE_NCYLINDER',
        'CHAMFER': 'MOD_BEVEL',
        'CURVE': 'CURVE_NCURVE',
    }.get(patch_type, 'SURFACE_DATA')


def _resolve_icon(status):
    return {
        'OK': 'CHECKMARK',
        'FALLBACK': 'INFO',
        'REJECTED': 'REMOVE',
        'FAILED': 'ERROR',
    }.get(status, 'QUESTION')


def _region_icon(status):
    return {
        'READY': 'CHECKMARK',
        'OPEN': 'INFO',
        'JUNCTION': 'ERROR',
        'SELF_INTERSECT': 'ERROR',
        'LOOP': 'ERROR',
        'MULTI_FACE': 'ERROR',
        'DEGENERATE': 'ERROR',
        'UNSUPPORTED': 'ERROR',
    }.get(status, 'QUESTION')


def _json_ids(raw):
    """Parses a JSON edge-id list; anything malformed reads as empty."""
    try:
        return [int(e) for e in json.loads(raw or "[]")]
    except Exception:
        return []


def _owner_row(props, owner_id):
    """Returns the CAD face row for a patch id, or None."""
    try:
        owner_id = int(owner_id)
    except (TypeError, ValueError):
        return None
    if owner_id < 0:
        return None
    return next(
        (p for p in props.patches
         if p.patch_type != 'CURVE' and int(p.patch_id) == owner_id), None)


def _wrapped_label(layout, text, width=46):
    """Emits a long reason as short labels (`label()` does not wrap)."""
    line = ""
    for word in str(text).split():
        candidate = (line + " " + word).strip()
        if line and len(candidate) > width:
            layout.label(text=line)
            line = word
        else:
            line = candidate
    if line:
        layout.label(text=line)


class CADORIGAMI_UL_patches(bpy.types.UIList):
    """Patch & Curve list displaying semantic classification, selection, and visibility."""

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flt_flags = []
        flt_neworder = []
        filt = getattr(data, "patch_filter_type", 'ALL')

        for item in items:
            show = (filt == 'ALL') or (item.patch_type == filt)
            flt_flags.append(self.bitflag_filter_item if show else 0)
        return flt_flags, flt_neworder

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.prop(item, "selected", text="", emboss=True, icon='CHECKBOX_HLT' if item.selected else 'CHECKBOX_DEHLT')
            row.label(text=item.name, icon=_patch_icon(item.patch_type))
            row.label(text=item.surface_type)
            row.label(text="", icon=_resolve_icon(item.resolve_status))
            row.prop(item, "visible", text="", emboss=False, icon='HIDE_OFF' if item.visible else 'HIDE_ON')
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text="", icon=_patch_icon(item.patch_type))


class CADORIGAMI_PT_main(bpy.types.Panel):
    """STEP Import & Reference NURBS Settings."""
    bl_label = "1. STEP Import & Reference"
    bl_idname = "CADORIGAMI_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        box = layout.box()
        box.label(text="STEP Import and CAD Reference", icon='IMPORT')
        row = box.row()
        row.scale_y = 1.3
        row.operator("cad_origami.import_step", text="Import STEP (CAD Reference)", icon='FILE_3D')

        if props.step_filename:
            box.label(text=f"Source: {props.step_filename}", icon='CHECKMARK')
            box.label(
                text=(
                    f"Planar: {props.stat_patch_planar} | Curved: {props.stat_patch_curved} | "
                    f"Fillet/Chamfer: {props.stat_patch_fillet} | Edges: {props.stat_patch_curve}"
                )
            )

        col = box.column(align=True)
        col.prop(props, "display_mode", expand=True)
        col.prop(props, "scale_factor")
        row = col.row(align=True)
        row.prop(props, "cad_display_deflection")
        row.prop(props, "curve_resolution")

        box.separator(factor=0.3)
        box.prop(props, "retopo_object")


class CADORIGAMI_PT_region_builder(bpy.types.Panel):
    """Select a closed CAD loop, commit it, and build the enclosed region."""
    bl_label = "2. Region Builder"
    bl_idname = "CADORIGAMI_PT_region_builder"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 2

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        row = layout.row()
        row.scale_y = 1.3
        row.operator(
            "cad_origami.select_cad_face",
            text="Select CAD Face/Edge",
            icon='RESTRICT_SELECT_OFF',
        )

        status = props.region_status
        if not status:
            layout.label(text="No region yet: click CAD edges to close a loop.", icon='INFO')
        else:
            box = layout.box()
            head = box.row(align=True)
            head.label(text=f"Status: {status}", icon=_region_icon(status))
            if props.region_expected_route in ('PLANAR', 'COONS'):
                head.label(text=f"Route: {props.region_expected_route}", icon='MOD_BEVEL')
            n_edges = len(_json_ids(props.selection_edge_ids))
            if status == 'READY':
                box.label(text=f"{n_edges} edges · closed", icon='CHECKMARK')
            else:
                box.label(
                    text=f"{n_edges} edges · gap {props.region_gap_mm:.2f}mm",
                    icon='INFO',
                )
            if props.region_owner_patch_id >= 0:
                box.label(text=f"Owner face: {props.region_owner_patch_id}")

            # Committed-only notes. A READY status means a click landed, so the
            # panel never reports hover state -- hover writes nothing (M2b).
            if status == 'READY':
                owner = _owner_row(props, props.region_owner_patch_id)
                if owner is not None:
                    region = set(_json_ids(owner.region_edge_ids))
                    boundary = set(_json_ids(owner.edge_ids))
                    if region and boundary and region != boundary:
                        box.label(
                            text="Interior: face boundary retained, not built",
                            icon='INFO',
                        )
                if owner is not None and owner.region_seam_used:
                    box.label(
                        text="Seam-class boundary: projected layout",
                        icon='INFO',
                    )
            if props.region_reason:
                _wrapped_label(box, props.region_reason)

            # M3-feature: per-edge counts. Sorted by edge id so the list does
            # not reshuffle when the same loop is re-committed.
            if status == 'READY' and owner is not None:
                seg_rows = sorted(
                    (s for s in owner.region_edge_segments
                     if int(s.edge_id) >= 0),
                    key=lambda s: int(s.edge_id),
                )
                if seg_rows:
                    seg_box = layout.box()
                    seg_box.label(text="Per-edge segments:", icon='MOD_EDGESPLIT')
                    for seg in seg_rows:
                        seg_row = seg_box.row(align=True)
                        seg_row.label(text=f"edge {int(seg.edge_id)}")
                        seg_row.prop(seg, "segments", text="")

        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator(
            "cad_origami.clear_region_override",
            text="Clear Region Override",
            icon='X',
        )
        op = row.operator(
            "cad_origami.remesh_patches",
            text="Remesh Selected",
            icon='MOD_REMESH',
        )
        op.scope = 'SELECTED'


class CADORIGAMI_PT_patches(bpy.types.Panel):
    """Semantic Patch Classification, Filtering & Manual Override."""
    bl_label = "4. Patches & Curves"
    bl_idname = "CADORIGAMI_PT_patches"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 4
    bl_options = {'DEFAULT_CLOSED'}
    default_closed = True

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        row = layout.row(align=True)
        row.prop(props, "patch_filter_type", text="")
        row.operator(
            "cad_origami.isolate_patch",
            text="Restore All" if props.is_isolated else "Isolate",
            icon='HIDE_OFF' if props.is_isolated else 'RESTRICT_VIEW_OFF',
            depress=props.is_isolated,
        )

        layout.template_list(
            "CADORIGAMI_UL_patches",
            "",
            props,
            "patches",
            props,
            "active_patch_index",
            rows=5,
        )

        col = layout.column(align=True)
        row = col.row(align=True)
        for ptype, label in (
            ('PLANAR_FACE', "Planar"),
            ('CURVED_FACE', "Curved"),
            ('FILLET', "Fillet"),
            ('CURVE', "Curve"),
        ):
            op = row.operator("cad_origami.select_patches", text=label)
            op.mode = ptype

        row = col.row(align=True)
        op = row.operator("cad_origami.select_patches", text="From Curve/Active", icon='CURVE_DATA')
        op.mode = 'FROM_ACTIVE'
        op = row.operator("cad_origami.select_patches", text="All")
        op.mode = 'ALL'
        op = row.operator("cad_origami.select_patches", text="None")
        op.mode = 'NONE'

        active = props.get_active_patch()
        if active is not None:
            box = layout.box()
            box.label(text=f"Active: {active.name} ({active.surface_type})")
            if active.patch_type != 'CURVE':
                box.prop(active, "patch_type", text="Type")
                if active.patch_type in ('FILLET', 'CHAMFER'):
                    box.prop(active, "fillet_segments_override")
            row = box.row(align=True)
            row.label(text="Re-classify:")
            for ptype, lbl in (
                ('PLANAR_FACE', "Planar"),
                ('CURVED_FACE', "Curved"),
                ('FILLET', "Fillet"),
                ('CHAMFER', "Chamfer"),
            ):
                op = row.operator("cad_origami.override_patch_type", text=lbl)
                op.new_type = ptype

            # Read-only: the last remesh pass owns these fields.
            rbox = box.box()
            rrow = rbox.row(align=True)
            rrow.label(text="Resolve:", icon=_resolve_icon(active.resolve_status))
            rrow.label(text=active.resolve_status)
            rrow.label(text=active.resolve_strategy)
            rrow.label(text=f"{active.resolve_score:.2f}")
            if active.resolve_reason:
                rbox.label(text=active.resolve_reason, icon='INFO')


class CADORIGAMI_PT_remesh(bpy.types.Panel):
    """Patch-Aware Quad Remesher."""
    bl_label = "3. Patch-Aware Quad Remesher"
    bl_idname = "CADORIGAMI_PT_remesh"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 3

    def draw(self, context):
        layout = self.layout

        row = layout.row(align=True)
        row.scale_y = 1.25
        op = row.operator("cad_origami.remesh_patches", text="Remesh All Visible", icon='MOD_REMESH')
        op.scope = 'ALL_VISIBLE'

        row = layout.row(align=True)
        op = row.operator("cad_origami.remesh_patches", text="Remesh Selected")
        op.scope = 'SELECTED'
        op = row.operator("cad_origami.remesh_patches", text="Remesh From Curve")
        op.scope = 'FROM_CURVE'


class CADORIGAMI_PT_remesh_density(bpy.types.Panel):
    """Global density policy; a committed region may override it per edge."""
    bl_label = "Density fallbacks"
    bl_idname = "CADORIGAMI_PT_remesh_density"
    bl_parent_id = "CADORIGAMI_PT_remesh"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_options = {'DEFAULT_CLOSED'}
    default_closed = True

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        layout.label(
            text="Used where no per-edge region count is set.",
            icon='INFO',
        )
        col = layout.column(align=True)
        col.prop(props, "fillet_segments")
        col.prop(props, "curve_segments")
        col.prop(props, "quad_density")
        col.prop(props, "surface_snap_strength")
        col.prop(props, "relax_iterations")
        col.prop(props, "auto_merge_threshold")
        col.prop(props, "respect_patch_boundaries")
        col.prop(props, "hole_collar")


class CADORIGAMI_PT_retopo_tools(bpy.types.Panel):
    """Hard-Surface Manual Retopo Tools, 3D Gizmos & Overlays."""
    bl_label = "5. Hard-Surface Retopo & Gizmos"
    bl_idname = "CADORIGAMI_PT_retopo_tools"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 5

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        # N-Gon Flow Separator
        box = layout.box()
        box.label(text="N-Gon Flow Separator", icon='FACE_MAPS')
        box.prop(props, "flow_split_mode", text="Mode")
        row = box.row(align=True)
        row.prop(props, "flow_align_to_fillets")
        row.prop(props, "flow_max_pole_valence")
        row = box.row()
        row.scale_y = 1.15
        row.operator("cad_origami.ngon_flow_separator", text="Interactive Flow Cut", icon='SCULPTMODE_HLT')
        row = box.row(align=True)
        row.operator("cad_origami.split_ngons_batch", text="Split Selected N-Gons", icon='MOD_TRIANGULATE')
        row.operator("cad_origami.redirect_poles", text="Redirect Poles", icon='VERTEXSEL')
        if context.mode != 'EDIT_MESH':
            box.label(text="Tip: Select a retopo mesh. Edit Mode opens automatically.", icon='INFO')

        # Edge Easing
        box = layout.box()
        box.label(text="Edge Easing & NURBS Snap", icon='SMOOTHCURVE')
        col = box.column(align=True)
        col.prop(props, "ease_strength")
        col.prop(props, "ease_tension")
        col.prop(props, "ease_curvature_blend")
        row = col.row(align=True)
        row.prop(props, "ease_iterations")
        row.prop(props, "ease_preserve_boundaries")
        row = box.row()
        row.operator("cad_origami.select_fillet_transitions", text="Select Fillet Loops", icon='EDGESEL')
        row = box.row(align=True)
        op = row.operator("cad_origami.edge_easing", text="Interactive Curve Ease", icon='MOD_SMOOTH')
        op.interactive = True
        op = row.operator("cad_origami.edge_easing", text="Apply Easing")
        op.interactive = False
        row = box.row()
        op = row.operator("cad_origami.snap_to_nurbs", text="Snap to NURBS", icon='SNAP_ON')
        op.selected_only = False
        if context.mode != 'EDIT_MESH':
            box.label(text="Tip: Works on active retopo mesh; Edit Mode opens automatically.", icon='INFO')

        # Face Retopo Gizmo & Viewport
        box = layout.box()
        row = box.row(align=True)
        row.prop(props, "gizmo_enabled", text="Enable Face Retopo Gizmo", icon='GIZMO', toggle=True)
        row.prop(props, "show_overlay", text="Show CAD Overlay", icon='OVERLAY', toggle=True)
        box.prop(props, "display_mode", text="Display Mode")
        if props.gizmo_enabled:
            box.prop(props, "gizmo_mode", text="Gizmo Mode")
            row = box.row(align=True)
            row.operator("cad_origami.select_cad_face", text="Select CAD Face", icon='RESTRICT_SELECT_OFF')
            row.operator("cad_origami.align_gizmo_to_selection", text="Align Gizmo to Selection", icon='ORIENTATION_NORMAL')
            if props.selected_cad_face_id >= 0:
                box.label(text=f"Selected CAD Face: {props.selected_cad_face_id}", icon='MESH_DATA')
            row = box.row(align=True)
            row.prop(props, "face_density", text="Quad Density")
            row.operator("cad_origami.apply_face_density", text="Apply Quad Density")
            row = box.row(align=True)
            row.prop(props, "face_relief", text="Relieve Edges")
            row.operator("cad_origami.relieve_face_edges", text="Relieve Edges")
            row = box.row(align=True)
            row.prop(props, "ngon_relief_enabled", text="N-Gon Relief")
            row.operator("cad_origami.relieve_ngons", text="N-Gon Relief")
            row = box.row(align=True)
            row.prop(props, "lock_shared_boundaries", text="Lock Shared Boundaries")
            row.prop(props, "match_neighbor_density", text="Match Neighbor Density")
            box.operator("cad_origami.match_neighbor_density", text="Match Neighbor Density")

        if props.show_overlay:
            box.prop(props, "overlay_opacity")
            row = box.row(align=True)
            row.prop(props, "show_cad_faces", text="CAD Faces", toggle=True)
            row.prop(props, "show_cad_edges", text="CAD Edges", toggle=True)
            row = box.row(align=True)
            row.prop(props, "show_planar_faces", text="Planar", toggle=True)
            row.prop(props, "show_curved_faces", text="Curved", toggle=True)
            row = box.row(align=True)
            row.prop(props, "show_fillets", text="Fillets", toggle=True)
            row.prop(props, "show_curves", text="Curves", toggle=True)
            row = box.row(align=True)
            row.prop(props, "show_ngon_highlights", text="N-Gon Overlay", toggle=True)
            row.prop(props, "show_pole_highlights", text="Pole Overlay", toggle=True)
            box.operator("cad_origami.refresh_overlays", text="Refresh Overlays", icon='FILE_REFRESH')


class CADORIGAMI_PT_validation(bpy.types.Panel):
    """Hard-Surface Validation & Diagnostics."""
    bl_label = "6. Validation"
    bl_idname = "CADORIGAMI_PT_validation"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADOrigami"
    bl_order = 6

    def draw(self, context):
        layout = self.layout
        props = context.scene.cad_origami

        layout.prop(props, "validation_dev_tol_mm")
        row = layout.row()
        row.scale_y = 1.25
        row.operator("cad_origami.validate_retopo", text="Validate Hard-Surface Mesh", icon='CHECKMARK')

        box = layout.box()
        status_icon = 'CHECKMARK' if props.stat_status == 'PASS' else ('ERROR' if props.stat_status.startswith('FAIL') else 'INFO')
        box.label(text=f"Status: {props.stat_status}", icon=status_icon)
        box.label(text=f"Quads: {props.stat_quads} | Tris: {props.stat_tris} | N-gons: {props.stat_ngons}")
        box.label(text=f"High Poles: {props.stat_high_poles} | Non-Manifold: {props.stat_non_manifold} | Open: {props.stat_open_edges}")
        box.label(text=f"Unbuilt Patches: {props.stat_resolve_unbuilt} | Flipped: {props.stat_flipped_normals} | MaxDev: {props.stat_max_dev_mm:.3f}mm (Avg {props.stat_avg_dev_mm:.3f}mm)")

        col = layout.column(align=True)
        row = col.row(align=True)
        for issue, lbl in (('NGONS', "N-gons"), ('TRIS', "Tris"), ('HIGH_POLES', "Poles"), ('QUADS', "Quads")):
            op = row.operator("cad_origami.select_validation_issue", text=lbl)
            op.issue = issue
        row = col.row(align=True)
        for issue, lbl in (('NON_MANIFOLD', "Non-Manifold"), ('FLIPPED_NORMALS', "Flipped"), ('HIGH_DEVIATION', "High Dev")):
            op = row.operator("cad_origami.select_validation_issue", text=lbl)
            op.issue = issue

        layout.operator("cad_origami.export_validation_csv", text="Export Validation CSV...", icon='EXPORT')


classes = (
    CADORIGAMI_UL_patches,
    CADORIGAMI_PT_main,
    CADORIGAMI_PT_region_builder,
    CADORIGAMI_PT_remesh,
    CADORIGAMI_PT_remesh_density,
    CADORIGAMI_PT_patches,
    CADORIGAMI_PT_retopo_tools,
    CADORIGAMI_PT_validation,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
