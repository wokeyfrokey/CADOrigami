"""
Scene & Patch State Properties for CADOrigami (`scene.cad_origami`).
"""

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
import json
from mathutils import Vector

from . import diagnostics


PATCH_TYPE_ITEMS = [
    ('PLANAR_FACE', "Planar Face", "Planar CAD surface patch"),
    ('CURVED_FACE', "Curved Face", "Curved non-fillet CAD surface patch"),
    ('FILLET', "Fillet", "Tangent fillet/blend CAD patch"),
    ('CHAMFER', "Chamfer", "Planar bevel/chamfer CAD patch"),
    ('CURVE', "Curve", "Feature, boundary, or tangent CAD curve"),
]


def _tag_view3d_redraw():
    try:
        from . import overlay
        overlay.invalidate_cache()
    except Exception:
        pass
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _on_patch_visible_update(self, context):
    for obj in (self.surface_object, self.curve_object):
        if obj is not None:
            try:
                obj.hide_viewport = not self.visible
            except Exception:
                pass
    _tag_view3d_redraw()


def _on_patch_type_override(self, context):
    for obj in (self.surface_object, self.curve_object):
        if obj is not None:
            try:
                if obj.type == 'SURFACE':
                    obj["cad_origami_patch_type"] = self.patch_type
                elif obj.type == 'CURVE':
                    obj["cad_origami_curve_role"] = self.patch_type
            except Exception:
                pass
    _tag_view3d_redraw()


def _on_active_patch_change(self, context):
    idx = self.active_patch_index
    if 0 <= idx < len(self.patches):
        item = self.patches[idx]
        self.gizmo_offset = item.center
        self.gizmo_normal = item.normal
        self.gizmo_tangent = item.tangent
        # keep CAD selection context in sync for contextual gizmo/UI
        try:
            if item.patch_type == 'CURVE':
                self["selected_entity_type"] = 2  # EDGE
                eids = json.loads(item.edge_ids) if item.edge_ids else []
                self["selected_edge_id"] = int(eids[0]) if eids else -1
                self["selected_cad_face_id"] = -1
            else:
                self["selected_entity_type"] = 1  # FACE
                self["selected_cad_face_id"] = int(item.patch_id)
                self["selected_edge_id"] = -1
        except Exception:
            pass
    else:
        try:
            self["selected_entity_type"] = 0
            self["selected_cad_face_id"] = -1
            self["selected_edge_id"] = -1
        except Exception:
            pass
    _tag_view3d_redraw()


def _on_overlay_setting_update(self, context):
    _tag_view3d_redraw()


def _on_nurbs_res_update(self, context):
    col = self.nurbs_collection
    if col is None:
        return
    for obj in col.all_objects:
        if obj.type == 'SURFACE' and obj.data and obj.data.splines:
            for sp in obj.data.splines:
                sp.resolution_u = self.nurbs_resolution
                sp.resolution_v = self.nurbs_resolution
        elif obj.type == 'CURVE' and obj.data:
            obj.data.resolution_u = self.curve_resolution
            for sp in obj.data.splines:
                sp.resolution_u = self.curve_resolution
    _tag_view3d_redraw()


class CADOrigamiRegionEdgeSegment(bpy.types.PropertyGroup):
    """Per-edge segment count for a committed interior region loop.

    M3-feature renders these as spinners; M3-UI creates the storage so
    `Clear Region Override` can drop the override and its counts atomically.
    The mapping lives on the owner patch item keyed by CAD edge id, which
    keeps two faces that share an edge from fighting over one count.
    """

    edge_id: IntProperty(name="Edge ID", default=-1, min=-1)
    segments: IntProperty(name="Segments", default=4, min=1, max=64)


class CADOrigamiPatchItem(bpy.types.PropertyGroup):
    """Metadata and Blender object links for a single classified NURBS patch or curve."""

    patch_id: IntProperty(name="Patch ID", default=0)
    name: StringProperty(name="Patch Name", default="Patch")

    patch_type: EnumProperty(
        name="Classification",
        items=PATCH_TYPE_ITEMS,
        default='PLANAR_FACE',
        update=_on_patch_type_override,
    )
    auto_patch_type: StringProperty(name="Auto Class", default="PLANAR_FACE")
    surface_type: StringProperty(name="Surface / Role", default="Plane")
    radius_mm: FloatProperty(name="Radius (mm)", default=0.0)
    area_mm2: FloatProperty(name="Area (mm^2)", default=0.0)

    surface_object: PointerProperty(name="NURBS Surface", type=bpy.types.Object)
    curve_object: PointerProperty(name="NURBS Curve", type=bpy.types.Object)

    visible: BoolProperty(
        name="Visible",
        default=True,
        update=_on_patch_visible_update,
    )
    selected: BoolProperty(
        name="Selected",
        default=False,
        update=_on_overlay_setting_update,
    )
    locked: BoolProperty(name="Locked", default=False)

    fillet_segments_override: IntProperty(
        name="Fillet Segments Override",
        description="Per-patch fillet segment count (0 uses global Fillet Segments)",
        default=0,
        min=0,
        max=32,
    )

    adj_patch_ids: StringProperty(name="Adjacent Patches (JSON)", default="[]")
    edge_ids: StringProperty(name="Edge IDs (JSON)", default="[]")
    # M2c interior region: when non-empty, the build uses this loop instead of
    # the imported boundary in `edge_ids`. The loop defines the ENCLOSED AREA,
    # not the complement -- the region is built and the rest of the face is
    # deliberately left unbuilt. `edge_ids` keeps the imported boundary for
    # display, isolation and adjacency. Patch ids are positional, so this is
    # valid for the current CAD import only (cleared on re-import).
    region_edge_ids: StringProperty(
        name="Region Edges (JSON)",
        description="Committed region loop; when set the build uses it instead of the imported face boundary. Defines the enclosed area, not the complement. Valid for the current CAD import only (cleared on re-import).",
        default="[]",
    )
    # M3: per-edge segment counts for the region loop only. Meaningless unless
    # `region_edge_ids` is non-empty and contains the edge; a boundary build
    # ignores the collection entirely, so the two cannot disagree.
    region_edge_segments: CollectionProperty(type=CADOrigamiRegionEdgeSegment)
    # Per-face, not scene: two faces can hold committed regions at once, and
    # the panel must report the owner's seam state, not the last commit's.
    region_seam_used: BoolProperty(name="Region Uses Seam Boundary", default=False)

    center: FloatVectorProperty(name="Center", size=3, subtype='TRANSLATION', default=(0.0, 0.0, 0.0))
    normal: FloatVectorProperty(name="Normal", size=3, subtype='DIRECTION', default=(0.0, 0.0, 1.0))
    tangent: FloatVectorProperty(name="Tangent", size=3, subtype='DIRECTION', default=(1.0, 0.0, 0.0))

    # --- Remesh resolution (M0 observability; written by remesher.py) ---
    # Rows outside the last remesh scope keep their previous values, so an
    # untouched row is not implied to have succeeded. A row that was never
    # remeshed shows REJECTED / NONE / score 0.
    #
    # Overwrite semantics: every field below is replaced by the next build of
    # this face (including a region build that rewrote its `edge_ids`). It is
    # that build's diag, not an aggregate across builds.
    resolve_status: EnumProperty(
        name="Resolve Status",
        description="Result of the last remesh attempt for this patch (overwritten by the next build, including region builds)",
        items=[
            (s, {'OK': "OK", 'FALLBACK': "Fallback",
                 'REJECTED': "Rejected", 'FAILED': "Failed"}.get(s, s),
             "Resolve status %s" % s)
            for s in diagnostics.RESOLVE_STATUSES
        ],
        default='REJECTED',
    )
    resolve_strategy: EnumProperty(
        name="Resolve Strategy",
        description="Route that produced this patch's geometry in the last build (overwritten, not merged)",
        items=[
            (s, {'PLANAR': "Planar", 'COONS': "Coons", 'NURBS_UV': "NURBS UV",
                 'NONE': "None"}.get(s, s), "Strategy %s" % s)
            for s in diagnostics.RESOLVE_STRATEGIES
        ],
        default='NONE',
    )
    resolve_reason: StringProperty(
        name="Resolve Reason",
        description="Why the last build ended this way (failure text or fallback cause)",
        default="",
    )
    resolve_quality: StringProperty(
        name="Resolve Quality (JSON)",
        description="Per-patch score breakdown from the last build only: deviation and topology terms, never an aggregate",
        default="",
    )
    resolve_score: FloatProperty(
        name="Resolve Score",
        description="Per-patch quality 0..1 for the last build (0.7 deviation + 0.3 topology)",
        default=0.0,
        min=0.0,
        max=1.0,
    )


class CADOrigamiSettings(bpy.types.PropertyGroup):
    """Scene-level CADOrigami settings, patch registry, remesher, tool, and validation state."""

    # --- STEP Import & CAD Reference ---
    step_filepath: StringProperty(name="STEP Filepath", default="")
    step_filename: StringProperty(name="Loaded STEP", default="")

    scale_factor: FloatProperty(
        name="Scale",
        description="STEP-to-Blender unit scale factor (0.001 = mm to meters)",
        default=0.001,
        min=0.000001,
        max=1000.0,
        precision=6,
    )
    curve_resolution: IntProperty(
        name="Curve Resolution",
        description="CAD edge sampling resolution for reference display",
        default=16,
        min=4,
        max=128,
    )
    cad_display_deflection: FloatProperty(
        name="CAD Display Deflection",
        description="Tessellation deflection (mm) for CAD reference viewport display/picking",
        default=0.2,
        min=0.01,
        max=5.0,
        precision=3,
        update=_on_overlay_setting_update,
    )
    nurbs_resolution: IntProperty(name="NURBS Resolution", description="Legacy compatibility setting", default=8, min=2, max=64)
    nurbs_u_samples: IntProperty(name="NURBS U Samples", default=8, min=2, max=24)
    nurbs_v_samples: IntProperty(name="NURBS V Samples", default=8, min=2, max=24)

    nurbs_collection: PointerProperty(name="Reference Collection", type=bpy.types.Collection)
    retopo_object: PointerProperty(name="Retopo Mesh", type=bpy.types.Object)

    # --- Display Modes ---
    def _apply_display_mode(self, context):
        obj = self.retopo_object
        # Apply retopo mesh visibility for the selected comparison mode.
        if obj is not None and getattr(obj, "name", None) in bpy.data.objects:
            show_mesh = self.display_mode in ('LIVE_PREVIEW', 'BOTH')
            try:
                obj.hide_viewport = not show_mesh
                obj.hide_set(not show_mesh)
            except Exception:
                try:
                    obj.hide_viewport = not show_mesh
                except Exception:
                    pass
        # CAD overlay is the CAD representation; keep it on for CAD/Both.
        if self.display_mode == 'CAD_REFERENCE':
            self["show_overlay"] = True
        elif self.display_mode == 'BOTH':
            self["show_overlay"] = True
        # LIVE_PREVIEW leaves overlay preference as-is (user may still want diagnostics)
        _on_overlay_setting_update(self, context)

    display_mode: EnumProperty(
        name="Display Mode",
        items=[
            ('CAD_REFERENCE', "CAD View", "Show the authoritative CAD B-Rep reference"),
            ('LIVE_PREVIEW', "Poly View", "Show the live retopology mesh preview"),
            ('BOTH', "Both", "Show CAD reference and live retopology mesh together"),
        ],
        default='BOTH',
        update=lambda self, ctx: self._apply_display_mode(ctx),
    )

    # --- Patch Registry ---
    patches: CollectionProperty(type=CADOrigamiPatchItem)
    active_patch_index: IntProperty(
        name="Active Patch",
        default=0,
        update=_on_active_patch_change,
    )
    patch_filter_type: EnumProperty(
        name="Filter",
        items=[('ALL', "All", "Show all patches")] + PATCH_TYPE_ITEMS,
        default='ALL',
    )
    is_isolated: BoolProperty(name="Isolated", default=False)

    # --- Viewport Overlays & Color Filters ---
    show_overlay: BoolProperty(
        name="Show CAD Overlay",
        default=True,
        update=_on_overlay_setting_update,
    )
    show_cad_faces: BoolProperty(name="Show CAD Faces", default=True, update=_on_overlay_setting_update)
    show_cad_edges: BoolProperty(name="Show CAD Edges", default=True, update=_on_overlay_setting_update)
    overlay_opacity: FloatProperty(
        name="Overlay Opacity",
        default=0.22,
        min=0.02,
        max=0.9,
        update=_on_overlay_setting_update,
    )
    show_planar_faces: BoolProperty(name="Planar", default=True, update=_on_overlay_setting_update)
    show_curved_faces: BoolProperty(name="Curved", default=True, update=_on_overlay_setting_update)
    show_fillets: BoolProperty(name="Fillets/Chamfers", default=True, update=_on_overlay_setting_update)
    show_curves: BoolProperty(name="Curves", default=True, update=_on_overlay_setting_update)
    show_nurbs_guides: BoolProperty(name="NURBS Guides", default=True, update=_on_overlay_setting_update)
    show_ngon_highlights: BoolProperty(name="Highlight N-gons", default=True, update=_on_overlay_setting_update)
    show_pole_highlights: BoolProperty(name="Highlight Poles", default=True, update=_on_overlay_setting_update)

    color_planar: FloatVectorProperty(
        name="Planar Color",
        subtype='COLOR',
        size=4,
        default=(0.20, 0.55, 0.95, 1.0),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )
    color_curved: FloatVectorProperty(
        name="Curved Color",
        subtype='COLOR',
        size=4,
        default=(0.20, 0.82, 0.48, 1.0),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )
    color_fillet: FloatVectorProperty(
        name="Fillet/Chamfer Color",
        subtype='COLOR',
        size=4,
        default=(0.95, 0.42, 0.22, 1.0),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )
    color_curve: FloatVectorProperty(
        name="Curve Color",
        subtype='COLOR',
        size=4,
        default=(0.98, 0.85, 0.20, 1.0),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )
    color_region_ready: FloatVectorProperty(
        name="Region Ready Color",
        description="Chain/region color when the selected edge loop can be resolved",
        subtype='COLOR',
        size=4,
        default=(0.15, 0.95, 0.55, 0.35),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )
    color_region_blocked: FloatVectorProperty(
        name="Region Blocked Color",
        description="Chain/region color when the selection is not a closed single-face region",
        subtype='COLOR',
        size=4,
        default=(1.0, 0.35, 0.20, 0.25),
        min=0.0, max=1.0,
        update=_on_overlay_setting_update,
    )

    # --- Patch-Aware Quad Remesher ---
    fillet_segments: IntProperty(
        name="Fillet Segments",
        description="Quad segments across each fillet or chamfer arc",
        default=3,
        min=1,
        max=24,
    )
    fillet_proportional: BoolProperty(
        name="Proportional Fillets",
        description="Scale fillet segments proportionally by radius/arc angle",
        default=True,
    )
    curve_segments: IntProperty(
        name="Curve Segments",
        description="Segments per 360-degree turn for curved faces and boundary circles",
        default=24,
        min=4,
        max=128,
    )
    quad_density: IntProperty(
        name="Patch Grid Density",
        description="Target subdivisions along curved/planar patch spans",
        default=4,
        min=1,
        max=32,
    )
    surface_snap_strength: FloatProperty(
        name="Surface Snap Strength",
        description="Projection weight keeping retopo vertices snapped to NURBS surfaces",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    respect_patch_boundaries: BoolProperty(
        name="Respect Patch Boundaries",
        description="Preserve hard edges / seams along CAD patch borders",
        default=True,
    )
    auto_merge_threshold: FloatProperty(
        name="Boundary Weld Tol",
        description="Distance threshold (Blender meters) for welding shared patch boundary vertices",
        default=0.0005,
        min=0.00001,
        max=0.05,
        precision=5,
    )
    hole_collar: BoolProperty(
        name="Hole Quad Collar",
        description="Add a concentric quad ring around holes on planar patches",
        default=True,
    )
    relax_iterations: IntProperty(
        name="Quad Relaxation",
        description="Planar quad relaxation passes on flat patches",
        default=6,
        min=0,
        max=24,
    )

    # --- Face Retopo Gizmo & Manual Tools ---
    gizmo_enabled: BoolProperty(
        name="Enable Face Retopo Gizmo",
        default=True,
        update=_on_overlay_setting_update,
    )
    gizmo_mode: EnumProperty(
        name="Gizmo Mode",
        items=[
            ('FACE_RETOPO', "Face Retopo", "Adjust Quad Density, Edge Relief, and N-Gon Relief on selected face"),
            ('PATCH_FRAME', "Patch Frame", "Adjust active patch frame and offset (T1/T2/N)"),
            ('CURVE_EASE', "Curve Ease", "3D easing handle aligned to selected loop/curve context"),
            ('PLANE_FLOW', "Plane Flow Cut", "3D plane-aligned flow-cut gizmo for N-gons and loops"),
        ],
        default='FACE_RETOPO',
        update=_on_overlay_setting_update,
    )
    face_density: IntProperty(name="Quad Density", description="Quad grid density for the selected face", default=4, min=1, max=64)
    face_relief: FloatProperty(name="Relieve Edges", description="Edge relief / transition slack for selected face boundaries", default=0.25, min=0.0, max=1.0)
    ngon_relief_enabled: BoolProperty(name="N-Gon Relief", description="Allow N-gon relief/split on selected face", default=True)
    lock_shared_boundaries: BoolProperty(name="Lock Shared Boundaries", description="Lock shared boundary edges during face retopo edits", default=True)
    match_neighbor_density: BoolProperty(name="Match Neighbor Density", description="Match/sync density with adjacent faces where possible", default=True)
    selected_entity_type: EnumProperty(
        name="Selected Entity",
        items=[
            ('NONE', "None", "No CAD entity selected"),
            ('FACE', "Face", "CAD face selected"),
            ('EDGE', "Edge", "CAD edge/curve selected"),
        ],
        default='NONE',
    )
    selected_cad_face_id: IntProperty(name="Selected CAD Face ID", default=-1, min=-1)
    selected_edge_id: IntProperty(name="Selected CAD Edge ID", default=-1, min=-1)

    # M2b region selection: written only by a click (never by hover), so the
    # panel/HUD always describe what the user committed. `selection_edge_ids`
    # is the active committed edge union (JSON, transient); a READY region is
    # committed to its owner face's per-patch `region_edge_ids`, which is what
    # the remesh dispatch consults before the imported `edge_ids`.
    # Read-only from the UI; the operator owns the values.
    selection_edge_ids: StringProperty(name="Selection Edges (JSON)", default="[]")
    region_status: StringProperty(name="Region Status", default="")
    region_reason: StringProperty(name="Region Reason", default="")
    region_owner_patch_id: IntProperty(name="Region Owner Face", default=-1, min=-1)
    region_gap_mm: FloatProperty(name="Region Gap (mm)", default=0.0, min=0.0)
    region_expected_route: StringProperty(name="Region Route", default="")
    gizmo_offset: FloatVectorProperty(
        name="Gizmo Origin",
        size=3,
        subtype='TRANSLATION',
        default=(0.0, 0.0, 0.0),
        update=_on_overlay_setting_update,
    )
    gizmo_normal: FloatVectorProperty(
        name="Gizmo Normal",
        size=3,
        subtype='DIRECTION',
        default=(0.0, 0.0, 1.0),
        update=_on_overlay_setting_update,
    )
    gizmo_tangent: FloatVectorProperty(
        name="Gizmo Tangent",
        size=3,
        subtype='DIRECTION',
        default=(1.0, 0.0, 0.0),
        update=_on_overlay_setting_update,
    )
    gizmo_flow_angle: FloatProperty(
        name="Flow Plane Angle",
        description="Rotation angle (radians) of the Flow Cut Plane around patch normal",
        default=0.0,
        subtype='ANGLE',
        update=_on_overlay_setting_update,
    )

    # N-Gon Flow Separator
    flow_split_mode: EnumProperty(
        name="Flow Split Mode",
        items=[
            ('AUTO_ALIGN', "Auto Align to Fillets", "Split N-gons along dominant fillet/boundary quad flow"),
            ('PLANE_CUT', "3D Flow Plane Cut", "Split N-gons using the active 3D Flow Plane gizmo"),
            ('QUAD_GRID', "Quad Grid Fill", "Fill planar N-gons with balanced quad strips/grid"),
            ('POLE_REDIRECT', "Redirect Poles", "Reroute high-valence poles away from fillet borders"),
        ],
        default='AUTO_ALIGN',
    )
    flow_align_to_fillets: BoolProperty(
        name="Align Flow to Fillets",
        default=True,
    )
    flow_max_pole_valence: IntProperty(
        name="Max Pole Valence",
        description="Vertices with valence strictly greater than this are flagged as high-valence poles",
        default=5,
        min=4,
        max=12,
        update=_on_overlay_setting_update,
    )

    # Edge Easing
    ease_strength: FloatProperty(
        name="Ease Strength",
        description="Blend weight for spacing & curvature easing along edge chains",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    ease_tension: FloatProperty(
        name="Ease Tension",
        description="Bias spacing toward chain ends (+1) or center (-1), 0 = uniform arc-length",
        default=0.0,
        min=-1.0,
        max=1.0,
        subtype='FACTOR',
        update=_on_overlay_setting_update,
    )
    ease_curvature_blend: FloatProperty(
        name="Transition Curvature",
        description="Cross-loop Hermite curvature easing across flat-to-fillet transitions",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    ease_iterations: IntProperty(
        name="Ease Iterations",
        default=3,
        min=1,
        max=16,
    )
    ease_preserve_boundaries: BoolProperty(
        name="Preserve Corners & Seams",
        description="Keep sharp patch corners pinned while sliding edge loops smoothly",
        default=True,
    )

    # --- Validation ---
    validation_dev_tol_mm: FloatProperty(
        name="Surface Dev Tol (mm)",
        default=0.5,
        min=0.01,
        max=25.0,
        precision=3,
    )

    stat_patch_planar: IntProperty(name="Planar Patches", default=0)
    stat_patch_curved: IntProperty(name="Curved Patches", default=0)
    stat_patch_fillet: IntProperty(name="Fillet/Chamfer Patches", default=0)
    stat_patch_curve: IntProperty(name="Curves", default=0)

    stat_verts: IntProperty(name="Vertices", default=0)
    stat_quads: IntProperty(name="Quads", default=0)
    stat_tris: IntProperty(name="Tris", default=0)
    stat_ngons: IntProperty(name="N-gons", default=0)
    stat_high_poles: IntProperty(name="High Poles", default=0)
    stat_non_manifold: IntProperty(name="Non-Manifold Edges", default=0)
    stat_open_edges: IntProperty(name="Open Edges", default=0)
    stat_resolve_unbuilt: IntProperty(
        name="Unbuilt Patches",
        description="Patches whose last remesh committed no geometry (FAILED or REJECTED)",
        default=0,
    )
    stat_flipped_normals: IntProperty(name="Flipped Normals", default=0)
    stat_max_dev_mm: FloatProperty(name="Max Dev (mm)", default=0.0)
    stat_avg_dev_mm: FloatProperty(name="Avg Dev (mm)", default=0.0)
    stat_status: StringProperty(name="Validation Status", default="NOT_VALIDATED")

    def get_active_patch(self):
        if 0 <= self.active_patch_index < len(self.patches):
            return self.patches[self.active_patch_index]
        return None

    def get_flow_plane_frame(self):
        """Returns `(origin, cut_normal, tangent_dir)` from gizmo state and flow angle."""
        origin = Vector(self.gizmo_offset)
        n = Vector(self.gizmo_normal)
        if n.length < 1e-6:
            n = Vector((0.0, 0.0, 1.0))
        else:
            n.normalize()

        t = Vector(self.gizmo_tangent)
        t = t - n * t.dot(n)
        if t.length < 1e-6:
            ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
            t = ref.cross(n)
        t.normalize()
        b = n.cross(t).normalized()

        import math
        c = math.cos(self.gizmo_flow_angle)
        s = math.sin(self.gizmo_flow_angle)
        cut_dir = (t * c + b * s).normalized()
        cut_normal = n.cross(cut_dir).normalized()
        return origin, cut_normal, cut_dir


classes = (
    CADOrigamiRegionEdgeSegment,
    CADOrigamiPatchItem,
    CADOrigamiSettings,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cad_origami = PointerProperty(type=CADOrigamiSettings)


def unregister():
    if hasattr(bpy.types.Scene, "cad_origami"):
        del bpy.types.Scene.cad_origami
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
