"""
Interactive 3D Viewport Gizmos & Custom Handles for CADOrigami.

Provides three 3D manipulator modes in `CADORIGAMI_GGT_viewport_gizmos`:
  - `PATCH_FRAME` : 3D tangent/normal frame arrows + orientation dial for active patch
  - `CURVE_EASE`  : Curve/fillet easing handle (tension + depth bias) aligned to patch frame
  - `PLANE_FLOW`  : Plane-aligned flow-cut handle (T1/T2 slide, N depth, dial rotation)
"""

import math
import bpy
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# Custom 3D Plane/Diamond Handle Gizmo (inspired by RetopoFlow rfwidgets)
# ---------------------------------------------------------------------------

class CADORIGAMI_GT_plane_handle(bpy.types.Gizmo):
    """Custom 3D interactive plane handle widget for flow cut planes & easing handles."""
    bl_idname = "CADORIGAMI_GT_plane_handle"
    bl_target_properties = (
        {"id": "offset", "type": 'FLOAT', "array_length": 1},
    )

    __slots__ = (
        "custom_shape_tris",
        "custom_shape_lines",
        "init_mouse_y",
        "init_offset",
    )

    def setup(self):
        tris = (
            (-0.45, -0.25, 0.0), (0.45, -0.25, 0.0), (0.45, 0.25, 0.0),
            (-0.45, -0.25, 0.0), (0.45, 0.25, 0.0), (-0.45, 0.25, 0.0),
        )
        lines = (
            (-0.45, -0.25, 0.0), (0.45, -0.25, 0.0),
            (0.45, -0.25, 0.0), (0.45, 0.25, 0.0),
            (0.45, 0.25, 0.0), (-0.45, 0.25, 0.0),
            (-0.45, 0.25, 0.0), (-0.45, -0.25, 0.0),
            (-0.45, 0.0, 0.0), (0.45, 0.0, 0.0),
        )
        self.custom_shape_tris = self.new_custom_shape('TRIS', tris)
        self.custom_shape_lines = self.new_custom_shape('LINES', lines)

    def draw(self, context):
        self.draw_custom_shape(self.custom_shape_tris)
        self.draw_custom_shape(self.custom_shape_lines)

    def draw_select(self, context, select_id):
        self.draw_custom_shape(self.custom_shape_tris, select_id=select_id)

    def invoke(self, context, event):
        self.init_mouse_y = float(event.mouse_y)
        val = self.target_get_value("offset")
        self.init_offset = float(val[0] if isinstance(val, (tuple, list)) else val)
        return {'RUNNING_MODAL'}

    def modal(self, context, event, tweak):
        delta = (float(event.mouse_y) - self.init_mouse_y) * 0.004
        if 'PRECISE' in tweak:
            delta *= 0.2
        self.target_set_value("offset", (self.init_offset + delta,))
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def exit(self, context, cancel):
        if cancel:
            self.target_set_value("offset", (self.init_offset,))


# ---------------------------------------------------------------------------
# 3D Gizmo Group
# ---------------------------------------------------------------------------

def _orthonormal_frame(normal_vec, tangent_vec):
    n = Vector(normal_vec)
    if n.length < 1e-6:
        n = Vector((0.0, 0.0, 1.0))
    else:
        n.normalize()

    t = Vector(tangent_vec)
    t = t - n * t.dot(n)
    if t.length < 1e-6:
        ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        t = ref.cross(n)
    t.normalize()
    b = n.cross(t).normalized()
    return t, b, n


def _basis_matrix(origin, x_axis, y_axis, z_axis):
    mat = Matrix.Identity(4)
    mat[0][0], mat[1][0], mat[2][0] = x_axis.x, x_axis.y, x_axis.z
    mat[0][1], mat[1][1], mat[2][1] = y_axis.x, y_axis.y, y_axis.z
    mat[0][2], mat[1][2], mat[2][2] = z_axis.x, z_axis.y, z_axis.z
    mat[0][3], mat[1][3], mat[2][3] = origin.x, origin.y, origin.z
    return mat


class CADORIGAMI_GGT_viewport_gizmos(bpy.types.GizmoGroup):
    """Persistent 3D Viewport GizmoGroup for CADOrigami patch frames, easing, and flow cuts."""
    bl_idname = "CADORIGAMI_GGT_viewport_gizmos"
    bl_label = "CADOrigami 3D Gizmos"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        scene = getattr(context, "scene", None)
        if scene is None or not hasattr(scene, "cad_origami"):
            return False
        props = scene.cad_origami
        return props.gizmo_enabled and (len(props.patches) > 0 or props.retopo_object is not None)

    def setup(self, context):
        # 1. Normal / primary slide arrow
        gz_n = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz_n.draw_style = 'NORMAL'
        gz_n.color = (0.25, 0.72, 1.0)
        gz_n.color_highlight = (0.55, 0.9, 1.0)
        gz_n.alpha = 0.85
        gz_n.scale_basis = 0.75
        gz_n.target_set_handler(
            "offset",
            get=lambda: self._get_slide_along_normal(),
            set=lambda v: self._set_slide_along_normal(v),
        )
        self.gz_normal = gz_n

        # 2. Tangent slide / ease tension arrow
        gz_t = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz_t.draw_style = 'BOX'
        gz_t.color = (1.0, 0.55, 0.2)
        gz_t.color_highlight = (1.0, 0.8, 0.4)
        gz_t.alpha = 0.85
        gz_t.scale_basis = 0.65
        gz_t.target_set_handler(
            "offset",
            get=lambda: self._get_tangent_param(),
            set=lambda v: self._set_tangent_param(v),
        )
        self.gz_tangent = gz_t

        # 3. Orientation / flow angle dial
        gz_d = self.gizmos.new("GIZMO_GT_dial_3d")
        gz_d.draw_options = {'ANGLE_VALUE'}
        gz_d.color = (0.25, 0.92, 0.6)
        gz_d.color_highlight = (0.6, 1.0, 0.8)
        gz_d.alpha = 0.75
        gz_d.scale_basis = 0.85
        gz_d.target_set_handler(
            "offset",
            get=lambda: self._get_flow_angle(),
            set=lambda v: self._set_flow_angle(v),
        )
        self.gz_dial = gz_d

        # 4. Custom 3D plane handle
        gz_p = self.gizmos.new(CADORIGAMI_GT_plane_handle.bl_idname)
        gz_p.color = (0.2, 0.88, 1.0)
        gz_p.color_highlight = (0.6, 1.0, 1.0)
        gz_p.alpha = 0.35
        gz_p.alpha_highlight = 0.6
        gz_p.scale_basis = 0.95
        gz_p.target_set_handler(
            "offset",
            get=lambda: self._get_plane_handle_param(),
            set=lambda v: self._set_plane_handle_param(v),
        )
        self.gz_plane = gz_p

    # --- Handlers (always single-element tuples!) ---

    @staticmethod
    def _props():
        scene = getattr(bpy.context, "scene", None)
        if scene is None or not hasattr(scene, "cad_origami"):
            return None
        return scene.cad_origami

    def _get_slide_along_normal(self):
        props = self._props()
        if props is None:
            return (0.0,)
        o = Vector(props.gizmo_offset)
        n = Vector(props.gizmo_normal)
        if n.length < 1e-6:
            return (0.0,)
        return (o.dot(n.normalized()),)

    def _set_slide_along_normal(self, value):
        props = self._props()
        if props is None:
            return
        target_proj = float(value[0] if isinstance(value, (tuple, list)) else value)
        n = Vector(props.gizmo_normal)
        if n.length < 1e-6:
            return
        n.normalize()
        o = Vector(props.gizmo_offset)
        cur_proj = o.dot(n)
        props.gizmo_offset = tuple(o + n * (target_proj - cur_proj))

    def _get_tangent_param(self):
        props = self._props()
        if props is None:
            return (0.0,)
        if props.gizmo_mode == 'CURVE_EASE':
            return (float(props.ease_tension) * 0.05,)
        o = Vector(props.gizmo_offset)
        t, _b, _n = _orthonormal_frame(props.gizmo_normal, props.gizmo_tangent)
        return (o.dot(t),)

    def _set_tangent_param(self, value):
        props = self._props()
        if props is None:
            return
        val = float(value[0] if isinstance(value, (tuple, list)) else value)
        if props.gizmo_mode == 'CURVE_EASE':
            props.ease_tension = max(-1.0, min(1.0, val / 0.05))
            return
        t, _b, _n = _orthonormal_frame(props.gizmo_normal, props.gizmo_tangent)
        o = Vector(props.gizmo_offset)
        cur = o.dot(t)
        props.gizmo_offset = tuple(o + t * (val - cur))

    def _get_flow_angle(self):
        props = self._props()
        if props is None:
            return (0.0,)
        return (float(props.gizmo_flow_angle),)

    def _set_flow_angle(self, value):
        props = self._props()
        if props is None:
            return
        val = float(value[0] if isinstance(value, (tuple, list)) else value)
        props.gizmo_flow_angle = val

    def _get_plane_handle_param(self):
        props = self._props()
        if props is None:
            return (0.0,)
        if props.gizmo_mode == 'CURVE_EASE':
            # Plane handle maps to curvature/bulge blend for curve easing.
            return (float(props.ease_curvature_blend) * 0.05,)
        # PLANE_FLOW / PATCH_FRAME: planar slide along T2 (bitangent) axis.
        o = Vector(props.gizmo_offset)
        _t, b, _n = _orthonormal_frame(props.gizmo_normal, props.gizmo_tangent)
        return (o.dot(b),)

    def _set_plane_handle_param(self, value):
        props = self._props()
        if props is None:
            return
        val = float(value[0] if isinstance(value, (tuple, list)) else value)
        if props.gizmo_mode == 'CURVE_EASE':
            props.ease_curvature_blend = max(0.0, min(1.0, val / 0.05))
            return
        _t, b, _n = _orthonormal_frame(props.gizmo_normal, props.gizmo_tangent)
        o = Vector(props.gizmo_offset)
        cur = o.dot(b)
        props.gizmo_offset = tuple(o + b * (val - cur))

    def refresh(self, context):
        # Strictly read-only: NEVER mutate scene properties inside refresh()!
        props = getattr(context.scene, "cad_origami", None)
        if props is None:
            return

        origin = Vector(props.gizmo_offset)
        t, b, n = _orthonormal_frame(props.gizmo_normal, props.gizmo_tangent)
        c = math.cos(props.gizmo_flow_angle)
        s = math.sin(props.gizmo_flow_angle)
        t_rot = (t * c + b * s).normalized()
        b_rot = n.cross(t_rot).normalized()

        # N axis handle (normal / depth / projection stepping)
        self.gz_normal.matrix_basis = _basis_matrix(origin, t_rot, b_rot, n)
        # T1 handle (slide along tangent / fillet direction; tension in CURVE_EASE)
        self.gz_tangent.matrix_basis = _basis_matrix(origin, b_rot, n, t_rot)
        # Rotation dial around patch normal (flow angle / frame orientation)
        self.gz_dial.matrix_basis = _basis_matrix(origin, t, b, n)
        # T2 planar handle (across-fillet/planar slide; curvature blend in CURVE_EASE)
        self.gz_plane.matrix_basis = _basis_matrix(origin, t_rot, n, b_rot)

        mode = props.gizmo_mode
        # Face retopo mode exposes all handles: N=depth/projection, T1=tangent/relief axis,
        # T2=across-face axis, Dial=flow angle.
        self.gz_normal.hide = False
        self.gz_tangent.hide = False
        self.gz_dial.hide = False
        self.gz_plane.hide = False
        if mode == 'FACE_RETOPO':
            # keep all visible
            pass


classes = (
    CADORIGAMI_GT_plane_handle,
    CADORIGAMI_GGT_viewport_gizmos,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
