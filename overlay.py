"""
GPU Viewport Overlay for CADOrigami.

Draws authoritative CAD B-Rep reference (tessellated triangles/edge polylines)
and live retopo diagnostics. No bgl; uses gpu/gpu_extras only.
"""
import json

import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import cad_reference

_DRAW_HANDLE_3D = None
_DRAW_HANDLE_2D = None

_OVERLAY_CACHE = {"dirty": True, "face_batches": [], "edge_batches": [], "active_edge": []}
_TOOL_PREVIEW = {"active": False, "lines": [], "tris": [], "points": [], "hud_lines": []}


def invalidate_cache():
    _OVERLAY_CACHE["dirty"] = True
    try:
        cad_reference.get_cache().batches_dirty = True
    except Exception:
        pass


def set_tool_preview(lines=None, tris=None, points=None, hud_lines=None):
    _TOOL_PREVIEW["active"] = bool(lines or tris or points or hud_lines)
    _TOOL_PREVIEW["lines"] = list(lines or [])
    _TOOL_PREVIEW["tris"] = list(tris or [])
    _TOOL_PREVIEW["points"] = list(points or [])
    _TOOL_PREVIEW["hud_lines"] = list(hud_lines or [])


def clear_tool_preview():
    _TOOL_PREVIEW["active"] = False
    _TOOL_PREVIEW["lines"].clear(); _TOOL_PREVIEW["tris"].clear(); _TOOL_PREVIEW["points"].clear(); _TOOL_PREVIEW["hud_lines"].clear()


def _region_preview_parts(build, props, alpha=0.95, width=1.0, skip_ids=None):
    """(lines, tris, points) for one RegionBuild at the given styling."""
    ready = build.status == 'READY'
    base = tuple(props.color_region_ready if ready else props.color_region_blocked)
    line_col = (base[0], base[1], base[2], alpha)
    skip = skip_ids or set()
    lines = []
    for idx, pl in enumerate(build.polylines):
        eid = None
        if idx < len(build.edge_ids):
            try:
                eid = int(build.edge_ids[idx])
            except (TypeError, ValueError):
                eid = None
        if eid is not None and eid in skip:
            continue
        coords = []
        for a, b in zip(pl, pl[1:]):
            coords.extend([tuple(a), tuple(b)])
        if coords:
            lines.append((line_col, coords, (3.0 if ready else 2.0) * width))

    # Open selection: connect the two open ends so the gap is legible.
    ends = list(getattr(build, 'open_ends', []) or [])
    if build.status == 'OPEN' and len(ends) == 2:
        lines.append((line_col, [tuple(ends[0]), tuple(ends[1])], 1.5 * width))

    tris = []
    if ready and len(build.points_2d) >= 4 and \
            len(build.points_3d) == len(build.points_2d):
        try:
            from mathutils.geometry import tessellate_polygon
            poly = [Vector((p[0], p[1], 0.0)) for p in build.points_2d[:-1]]
            coords = []
            for tri in tessellate_polygon([poly]):
                for idx in tri:
                    coords.append(tuple(build.points_3d[idx]))
            if coords:
                tris.append((base, coords))
        except Exception:
            tris = []

    points = []
    if build.markers:
        points.append(((base[0], base[1], base[2], 1.0),
                       [tuple(p) for p in build.markers], 7.0))
    return lines, tris, points


def set_region_preview(build, props, hover=None):
    """Renders a committed `RegionBuild` plus an optional hover candidate.

    `build` is the committed union (thick); `hover` is the build a click would
    produce. Only hover edges that are not already committed are drawn, thin
    (1.2), so the ghost separates "already clicked" from "would add". The HUD
    reports the hover result when there is one: it is the next commit.
    """
    committed_ids = set()
    if build is not None:
        for e in (build.edge_ids or []):
            try:
                committed_ids.add(int(e))
            except (TypeError, ValueError):
                pass
    have_committed = build is not None and build.status not in ('', 'EMPTY')
    have_hover = hover is not None and hover.status not in ('', 'EMPTY')
    if not have_committed and not have_hover:
        clear_tool_preview()
        return

    lines, tris, points = [], [], []
    if have_committed:
        cl, ct, cp = _region_preview_parts(build, props)
        lines.extend(cl); tris.extend(ct); points.extend(cp)
    if have_hover:
        hl, _ht, _hp = _region_preview_parts(
            hover, props, alpha=0.45, width=0.4, skip_ids=committed_ids)
        lines.extend(hl)

    shown = hover if have_hover else build
    route = str(getattr(shown, 'expected_route', '') or '')
    head = "CADOrigami Region | %s | %d edge(s) | face %s" % (
        shown.status, len(shown.edge_ids),
        shown.owner_patch_id if shown.owner_patch_id >= 0 else '-')
    # Only name a route that exists: NONE means "not closed yet", not "never".
    if route in ('PLANAR', 'COONS'):
        head += " | route %s" % route
    hud = [
        head,
        shown.reason,
        "LMB: add chain | Shift+LMB: remove | RMB finish | Esc cancel",
    ]
    if have_hover and have_committed:
        new_ids = [e for e in hover.edge_ids if int(e) not in committed_ids]
        if new_ids:
            hud.append("hover: +%d edge(s) -> %s" % (len(new_ids), hover.status))
    if shown.seam_used:
        hud.append("Seam-class boundary: resolution will use projected layout")
    # Interior region: the loop is not the face's imported boundary, so what
    # gets built is only the enclosed area and the rest of the face stays
    # unbuilt. Name it before the user builds, not after.
    if shown.status == 'READY' and int(shown.owner_patch_id) >= 0:
        owner_item = next(
            (p for p in props.patches
             if p.patch_type != 'CURVE'
             and int(p.patch_id) == int(shown.owner_patch_id)), None)
        if owner_item is not None:
            try:
                boundary = set(int(e) for e in json.loads(owner_item.edge_ids or "[]"))
            except Exception:
                boundary = set()
            loop = set(int(e) for e in shown.edge_ids)
            if loop and boundary and loop != boundary:
                hud.append("interior: face boundary retained, not built")
    set_tool_preview(lines=lines, tris=tris, points=points, hud_lines=hud)


def _patch_color(props, patch_type, is_active=False, is_selected=False):
    if patch_type == 'PLANAR_FACE': col = tuple(props.color_planar)
    elif patch_type == 'CURVED_FACE': col = tuple(props.color_curved)
    elif patch_type in ('FILLET', 'CHAMFER'): col = tuple(props.color_fillet)
    else: col = tuple(props.color_curve)
    if is_active:
        return (min(1.0,col[0]+0.35), min(1.0,col[1]+0.35), min(1.0,col[2]+0.35), 1.0)
    if is_selected:
        return (min(1.0,col[0]+0.2), min(1.0,col[1]+0.2), min(1.0,col[2]+0.2), 1.0)
    return col


def _is_patch_type_visible(props, patch_type):
    if patch_type == 'PLANAR_FACE': return props.show_planar_faces
    if patch_type == 'CURVED_FACE': return props.show_curved_faces
    if patch_type in ('FILLET', 'CHAMFER'): return props.show_fillets
    return props.show_curves


def _rebuild_patch_overlay_cache(context):
    _OVERLAY_CACHE["face_batches"].clear(); _OVERLAY_CACHE["edge_batches"].clear(); _OVERLAY_CACHE["active_edge"].clear(); _OVERLAY_CACHE["dirty"] = False
    scene = getattr(context, "scene", None)
    if scene is None or not hasattr(scene, "cad_origami"):
        return
    props = scene.cad_origami
    if not props.show_overlay:
        return
    cache = cad_reference.get_cache()
    if not cache.faces:
        return
    active_id = None
    ap = props.get_active_patch()
    if ap is not None and ap.patch_type != 'CURVE':
        active_id = int(ap.patch_id)

    for pid, rec in cache.faces.items():
        item = None
        # find patch item visibility/selection
        for it in props.patches:
            if it.patch_type != 'CURVE' and int(it.patch_id) == int(pid):
                item = it; break
        if item is not None:
            if not item.visible or not _is_patch_type_visible(props, item.patch_type): continue
            is_selected = bool(item.selected)
        else:
            if not _is_patch_type_visible(props, rec.patch_type): continue
            is_selected = False
        is_active = (active_id == int(pid))
        base = _patch_color(props, rec.patch_type, is_active=is_active, is_selected=is_selected)
        if props.show_cad_faces and rec.tri_coords and rec.tri_indices:
            alpha = min(0.35, props.overlay_opacity * (1.2 if is_active else 0.8))
            _OVERLAY_CACHE["face_batches"].append(((base[0],base[1],base[2],alpha), rec.tri_coords, rec.tri_indices))
        if props.show_cad_edges and rec.edge_polylines:
            # draw boundary polylines; active gets stronger
            width = 2.0 if is_active else 1.0
            alpha = 0.95 if is_active else 0.55
            col = (base[0],base[1],base[2],alpha)
            for pl in rec.edge_polylines:
                if len(pl) >= 2:
                    coords = []
                    for i in range(len(pl)-1):
                        coords.append(tuple(pl[i])); coords.append(tuple(pl[i+1]))
                    if coords:
                        (_OVERLAY_CACHE["active_edge"] if is_active else _OVERLAY_CACHE["edge_batches"]).append((col, coords, width))


def _get_uniform_shader():
    return gpu.shader.from_builtin('UNIFORM_COLOR')


def _draw_lines(coords, color, width=1.5, region=None):
    if not coords: return
    if width > 1.2 and region is not None:
        try:
            shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
            batch = batch_for_shader(shader, 'LINES', {"pos": coords})
            shader.bind()
            shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
            shader.uniform_float("lineWidth", float(width))
            shader.uniform_float("color", color)
            batch.draw(shader)
            return
        except Exception:
            pass
    shader = _get_uniform_shader()
    batch = batch_for_shader(shader, 'LINES', {"pos": coords})
    shader.bind(); shader.uniform_float("color", color)
    try: gpu.state.line_width_set(float(width))
    except Exception: pass
    batch.draw(shader)


def _draw_retopo_diagnostics(context, props):
    obj = props.retopo_object or context.active_object
    if obj is None or getattr(obj,'type','') != 'MESH' or obj.data is None:
        return
    try:
        if obj.name not in bpy.data.objects: return
    except Exception:
        return
    if not (props.show_ngon_highlights or props.show_pole_highlights):
        return
    mw = obj.matrix_world
    ngon_tris=[]; pole_pts=[]
    if context.mode == 'EDIT_MESH' and obj == context.active_object:
        bm = bmesh.from_edit_mesh(obj.data)
        if props.show_ngon_highlights:
            for f in bm.faces:
                if len(f.verts) > 4:
                    verts=[tuple(mw @ v.co) for v in f.verts]
                    for i in range(1,len(verts)-1): ngon_tris.extend((verts[0],verts[i],verts[i+1]))
        if props.show_pole_highlights:
            max_v = props.flow_max_pole_valence
            for v in bm.verts:
                if len(v.link_edges) > max_v: pole_pts.append(tuple(mw @ v.co))
    else:
        mesh=obj.data; verts=mesh.vertices
        if props.show_ngon_highlights:
            for p in mesh.polygons:
                if len(p.vertices) > 4:
                    pts=[tuple(mw @ verts[vi].co) for vi in p.vertices]
                    for i in range(1,len(pts)-1): ngon_tris.extend((pts[0],pts[i],pts[i+1]))
        if props.show_pole_highlights and len(verts)>0:
            val=[0]*len(verts)
            for e in mesh.edges: val[e.vertices[0]]+=1; val[e.vertices[1]]+=1
            max_v=props.flow_max_pole_valence
            for vi,vv in enumerate(val):
                if vv>max_v: pole_pts.append(tuple(mw @ verts[vi].co))
    shader=_get_uniform_shader()
    if ngon_tris:
        batch=batch_for_shader(shader,'TRIS',{"pos":ngon_tris}); shader.bind(); shader.uniform_float("color",(1.0,0.15,0.55,0.30)); batch.draw(shader)
    if pole_pts:
        try: gpu.state.point_size_set(7.0)
        except Exception: pass
        batch=batch_for_shader(shader,'POINTS',{"pos":pole_pts}); shader.bind(); shader.uniform_float("color",(1.0,0.85,0.1,0.95)); batch.draw(shader)


def _draw_callback_3d():
    context=bpy.context
    scene=getattr(context,'scene',None)
    if scene is None or not hasattr(scene,'cad_origami'): return
    props=scene.cad_origami
    region=getattr(context,'region',None)
    if _OVERLAY_CACHE["dirty"]:
        _rebuild_patch_overlay_cache(context)

    mode = getattr(props,'display_mode','BOTH')
    show_cad = mode in ('CAD_REFERENCE','BOTH') and props.show_overlay
    show_preview = mode in ('LIVE_PREVIEW','BOTH')

    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('LESS_EQUAL')
        shader=_get_uniform_shader()

        if show_cad:
            gpu.state.depth_mask_set(False)
            for col, coords, tri_idx in _OVERLAY_CACHE["face_batches"]:
                try:
                    batch=batch_for_shader(shader,'TRIS',{"pos":coords}, indices=tri_idx)
                    shader.bind(); shader.uniform_float("color",col); batch.draw(shader)
                except Exception:
                    pass
            for col, coords, width in _OVERLAY_CACHE["edge_batches"]:
                _draw_lines(coords,col,width=width,region=region)
            for col, coords, width in _OVERLAY_CACHE["active_edge"]:
                _draw_lines(coords,col,width=width,region=region)

        # Always draw diagnostics when preview is relevant
        if show_preview or mode=='BOTH':
            _draw_retopo_diagnostics(context, props)

        # Flow plane gizmo preview
        if props.gizmo_enabled and props.gizmo_mode == 'PLANE_FLOW' and show_preview:
            origin, cut_norm, cut_dir = props.get_flow_plane_frame()
            n_vec = Vector(props.gizmo_normal)
            if n_vec.length < 1e-6: n_vec = Vector((0.0,0.0,1.0))
            n_vec.normalize(); half=0.03
            p0=origin-cut_dir*half-n_vec*(half*0.5); p1=origin+cut_dir*half-n_vec*(half*0.5)
            p2=origin+cut_dir*half+n_vec*(half*0.5); p3=origin-cut_dir*half+n_vec*(half*0.5)
            plane_tris=[tuple(p0),tuple(p1),tuple(p2),tuple(p0),tuple(p2),tuple(p3)]
            batch=batch_for_shader(shader,'TRIS',{"pos":plane_tris}); shader.bind(); shader.uniform_float("color",(0.2,0.9,1.0,0.18)); batch.draw(shader)
            _draw_lines([tuple(p0),tuple(p1),tuple(p1),tuple(p2),tuple(p2),tuple(p3),tuple(p3),tuple(p0)], (0.2,0.95,1.0,0.9), width=2.0, region=region)

        # Active tool preview
        if _TOOL_PREVIEW["active"]:
            gpu.state.depth_test_set('NONE')
            for col, tris in _TOOL_PREVIEW["tris"]:
                if tris:
                    batch=batch_for_shader(shader,'TRIS',{"pos":tris}); shader.bind(); shader.uniform_float("color",col); batch.draw(shader)
            for col, lines, width in _TOOL_PREVIEW["lines"]:
                _draw_lines(lines,col,width=width,region=region)
            for col, pts, psize in _TOOL_PREVIEW["points"]:
                if pts:
                    try: gpu.state.point_size_set(float(psize))
                    except Exception: pass
                    batch=batch_for_shader(shader,'POINTS',{"pos":pts}); shader.bind(); shader.uniform_float("color",col); batch.draw(shader)

    except Exception:
        pass
    finally:
        try:
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set('NONE')
            gpu.state.blend_set('NONE')
            gpu.state.line_width_set(1.0)
            gpu.state.point_size_set(1.0)
        except Exception:
            pass


def _draw_callback_2d():
    context=bpy.context
    scene=getattr(context,'scene',None)
    if scene is None or not hasattr(scene,'cad_origami'): return
    props=scene.cad_origami
    try:
        import blf
        font_id=0
        y=40
        mode = getattr(props,'display_mode','BOTH')
        label = {'CAD_REFERENCE':'CAD View','LIVE_PREVIEW':'Poly View','BOTH':'Both'}.get(mode, mode)
        blf.size(font_id, 14)
        blf.color(font_id, 0.9,0.95,1.0,0.9)
        blf.position(font_id, 14, y, 0)
        blf.draw(font_id, f"CADOrigami: {label}")
        y += 18
        if props.show_ngon_highlights or props.show_pole_highlights:
            blf.size(font_id, 12)
            blf.color(font_id, 1.0,0.85,0.3,0.9)
            blf.position(font_id, 14, y, 0)
            blf.draw(font_id, f"Quads:{props.stat_quads} Tris:{props.stat_tris} N-Gons:{props.stat_ngons} Poles:{props.stat_poles}")
            y += 18
        if _TOOL_PREVIEW.get('hud_lines'):
            blf.size(font_id, 12)
            blf.color(font_id, 0.8,1.0,0.9,0.95)
            for line in _TOOL_PREVIEW['hud_lines'][:4]:
                blf.position(font_id, 14, y, 0); blf.draw(font_id, str(line)); y += 16
    except Exception:
        pass


def register():
    global _DRAW_HANDLE_3D, _DRAW_HANDLE_2D
    if _DRAW_HANDLE_3D is None:
        _DRAW_HANDLE_3D = bpy.types.SpaceView3D.draw_handler_add(_draw_callback_3d, (), 'WINDOW', 'POST_VIEW')
    if _DRAW_HANDLE_2D is None:
        _DRAW_HANDLE_2D = bpy.types.SpaceView3D.draw_handler_add(_draw_callback_2d, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _DRAW_HANDLE_3D, _DRAW_HANDLE_2D
    if _DRAW_HANDLE_3D is not None:
        try: bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_3D, 'WINDOW')
        except Exception: pass
        _DRAW_HANDLE_3D = None
    if _DRAW_HANDLE_2D is not None:
        try: bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_2D, 'WINDOW')
        except Exception: pass
        _DRAW_HANDLE_2D = None
    invalidate_cache(); clear_tool_preview()
