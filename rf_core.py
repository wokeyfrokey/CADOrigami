"""
RetopoFlow-inspired core infrastructure for CADOrigami:
  - ModalFSM: lightweight finite-state machine for interactive modal operators.
  - UndoSession: BMesh-level undo snapshot stack for in-session Ctrl+Z and rollback.
  - PatchTargetCache: BVHTree-backed spatial projection cache over native Blender NURBS surfaces.
"""

from dataclasses import dataclass, field
import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Modal Finite-State Machine (inspired by retopoflow/rf/rf_fsm.py)
# ---------------------------------------------------------------------------

class ModalFSM:
    """Finite-state machine for modal viewport tools with state callbacks and status hints."""

    def __init__(self, initial_state="main"):
        self.state = initial_state
        self._states = {}
        self._on_enter = {}
        self._on_exit = {}
        self._status_hints = {}

    def register_state(self, name, handler, on_enter=None, on_exit=None, status_hint=""):
        """Registers a state handler `fn(context, event) -> str | None`."""
        self._states[name] = handler
        if on_enter is not None:
            self._on_enter[name] = on_enter
        if on_exit is not None:
            self._on_exit[name] = on_exit
        self._status_hints[name] = status_hint

    def transition(self, next_state, context=None, event=None):
        """Transitions from the current state to `next_state`, firing exit/enter hooks."""
        if next_state == self.state:
            return
        exit_fn = self._on_exit.get(self.state)
        if exit_fn is not None:
            exit_fn(context, event)
        self.state = next_state
        enter_fn = self._on_enter.get(next_state)
        if enter_fn is not None:
            enter_fn(context, event)
        self.update_status(context)

    def update_status(self, context):
        """Updates Blender's workspace status bar with the active state's hint."""
        if context is None or context.workspace is None:
            return
        hint = self._status_hints.get(self.state, "")
        try:
            context.workspace.status_text_set(hint if hint else None)
        except Exception:
            pass

    def clear_status(self, context):
        if context is None or context.workspace is None:
            return
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass

    def handle_event(self, context, event):
        """Dispatches `event` to the current state handler and handles state transitions."""
        handler = self._states.get(self.state)
        if handler is None:
            return {'PASS_THROUGH'}
        result = handler(context, event)
        if isinstance(result, tuple):
            ret_flag, next_state = result
            if next_state and next_state != self.state:
                self.transition(next_state, context, event)
            return ret_flag
        return result


# ---------------------------------------------------------------------------
# BMesh Undo Snapshot Session (inspired by retopoflow/rf/rf_undo.py)
# ---------------------------------------------------------------------------

@dataclass
class _BMeshSnapshot:
    label: str
    verts: list
    edges: list
    faces: list
    face_patch_ids: list
    face_patch_types: list
    sel_verts: list
    sel_edges: list
    sel_faces: list


class UndoSession:
    """In-session BMesh undo stack supporting Ctrl+Z, rollback on cancel, and final undo push."""

    def __init__(self, obj, max_steps=32):
        self.obj = obj
        self.max_steps = max_steps
        self._stack = []
        self._initial = None

    def _capture(self, bm, label="step"):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
        ptype_layer = bm.faces.layers.int.get("cad_origami_patch_type")

        verts = [(v.co.x, v.co.y, v.co.z) for v in bm.verts]
        edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
        faces = [tuple(v.index for v in f.verts) for f in bm.faces]
        patch_ids = [f[patch_layer] if patch_layer else -1 for f in bm.faces]
        ptype_ids = [f[ptype_layer] if ptype_layer else 0 for f in bm.faces]
        sel_v = [v.index for v in bm.verts if v.select]
        sel_e = [e.index for e in bm.edges if e.select]
        sel_f = [f.index for f in bm.faces if f.select]
        return _BMeshSnapshot(
            label=label,
            verts=verts,
            edges=edges,
            faces=faces,
            face_patch_ids=patch_ids,
            face_patch_types=ptype_ids,
            sel_verts=sel_v,
            sel_edges=sel_e,
            sel_faces=sel_f,
        )

    def _restore(self, bm, snap):
        bm.clear()
        new_verts = [bm.verts.new(co) for co in snap.verts]
        bm.verts.ensure_lookup_table()

        created_edges = {}
        for v0, v1 in snap.edges:
            if 0 <= v0 < len(new_verts) and 0 <= v1 < len(new_verts) and v0 != v1:
                try:
                    e = bm.edges.new((new_verts[v0], new_verts[v1]))
                    created_edges[(min(v0, v1), max(v0, v1))] = e
                except ValueError:
                    pass

        patch_layer = bm.faces.layers.int.get("cad_origami_patch_id")
        if patch_layer is None:
            patch_layer = bm.faces.layers.int.new("cad_origami_patch_id")
        ptype_layer = bm.faces.layers.int.get("cad_origami_patch_type")
        if ptype_layer is None:
            ptype_layer = bm.faces.layers.int.new("cad_origami_patch_type")

        for idx, f_idx in enumerate(snap.faces):
            f_verts = [new_verts[vi] for vi in f_idx if 0 <= vi < len(new_verts)]
            if len(f_verts) < 3:
                continue
            try:
                f = bm.faces.new(f_verts)
                f[patch_layer] = snap.face_patch_ids[idx]
                f[ptype_layer] = snap.face_patch_types[idx]
            except ValueError:
                pass

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        for vi in snap.sel_verts:
            if vi < len(bm.verts):
                bm.verts[vi].select = True
        for ei in snap.sel_edges:
            if ei < len(bm.edges):
                bm.edges[ei].select = True
        for fi in snap.sel_faces:
            if fi < len(bm.faces):
                bm.faces[fi].select = True
        bm.select_flush_mode()
        bm.normal_update()

    def begin(self, bm):
        self._initial = self._capture(bm, label="initial")
        self._stack = []

    def push(self, bm, label="action"):
        snap = self._capture(bm, label=label)
        self._stack.append(snap)
        if len(self._stack) > self.max_steps:
            self._stack.pop(0)

    def undo(self, bm):
        if not self._stack:
            if self._initial is not None:
                self._restore(bm, self._initial)
                return True
            return False
        snap = self._stack.pop()
        self._restore(bm, snap)
        return True

    def rollback(self, bm):
        if self._initial is not None:
            self._restore(bm, self._initial)
            return True
        return False

    @staticmethod
    def push_blender_undo(message="CADOrigami Tool"):
        try:
            bpy.ops.ed.undo_push(message=message)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Spatial Projection Cache over CAD B-Rep reference faces (no NURBS objects)
# ---------------------------------------------------------------------------

@dataclass
class _CachedPatchSurface:
    patch_id: int
    patch_type: str
    obj_name: str
    bvh: object
    matrix_world: Matrix
    matrix_inv: Matrix
    normal_matrix: Matrix
    bbox_min: Vector
    bbox_max: Vector
    mesh_verts: list = field(default_factory=list)
    mesh_polys: list = field(default_factory=list)


class PatchTargetCache:
    """
    Builds per-face BVHs from the authoritative CAD reference tessellation for
    point projection, deviation queries, and snapping. No Blender NURBS objects.
    """

    def __init__(self):
        self._patches = {}       # patch_id -> _CachedPatchSurface
        self._all_ids = []

    @property
    def patch_ids(self):
        return list(self._all_ids)

    def has_patch(self, patch_id):
        return patch_id in self._patches

    def get_patch_entry(self, patch_id):
        return self._patches.get(patch_id)

    def build_from_scene(self, context, scene=None, visible_only=False):
        """Build BVHs from CAD reference cache faces."""
        scn = scene or context.scene
        settings = getattr(scn, "cad_origami", None)
        if settings is None:
            return 0
        try:
            from . import cad_reference
            cache = cad_reference.get_cache()
        except Exception:
            cache = None
        self._patches.clear()
        self._all_ids.clear()
        count = 0
        if cache is not None and cache.faces:
            vis_map = {}
            if settings is not None:
                for item in settings.patches:
                    if item.patch_type != 'CURVE':
                        vis_map[int(item.patch_id)] = bool(item.visible)
            for pid, rec in cache.faces.items():
                if visible_only and not vis_map.get(int(pid), True):
                    continue
                coords = [Vector(c) for c in rec.tri_coords]
                polys = [tuple(p) for p in rec.tri_indices]
                if not coords or not polys:
                    continue
                bvh = BVHTree.FromPolygons(coords, polys, epsilon=1e-6)
                if bvh is None:
                    continue
                xs=[v.x for v in coords]; ys=[v.y for v in coords]; zs=[v.z for v in coords]
                bmin=Vector((min(xs),min(ys),min(zs))); bmax=Vector((max(xs),max(ys),max(zs)))
                self._patches[int(pid)] = _CachedPatchSurface(
                    patch_id=int(pid), patch_type=rec.patch_type, obj_name=f"CAD_{pid}",
                    bvh=bvh, matrix_world=Matrix.Identity(4), matrix_inv=Matrix.Identity(4),
                    normal_matrix=Matrix.Identity(3), bbox_min=bmin, bbox_max=bmax,
                    mesh_verts=coords, mesh_polys=polys,
                )
                self._all_ids.append(int(pid))
                count += 1
            return count

        # Legacy fallback: evaluated NURBS surface objects
        depsgraph = context.evaluated_depsgraph_get()
        for item in settings.patches:
            if item.patch_type == 'CURVE' or (visible_only and not item.visible):
                continue
            obj = item.surface_object
            if obj is None or getattr(obj, 'type', '') != 'SURFACE':
                continue
            try:
                eval_obj = obj.evaluated_get(depsgraph)
                me = eval_obj.to_mesh()
            except Exception:
                continue
            if me is None:
                continue
            try:
                if len(me.vertices) == 0 or len(me.polygons) == 0:
                    continue
                mw = obj.matrix_world.copy(); mi = mw.inverted_safe(); nmat = mi.transposed().to_3x3()
                world_pts = [mw @ v.co for v in me.vertices]
                polys = [tuple(p.vertices) for p in me.polygons]
                bvh = BVHTree.FromPolygons(world_pts, polys, epsilon=1e-6)
                if bvh is None:
                    continue
                xs=[p.x for p in world_pts]; ys=[p.y for p in world_pts]; zs=[p.z for p in world_pts]
                bmin=Vector((min(xs),min(ys),min(zs))); bmax=Vector((max(xs),max(ys),max(zs)))
                self._patches[item.patch_id]=_CachedPatchSurface(item.patch_id,item.patch_type,obj.name,bvh,mw,mi,nmat,bmin,bmax,world_pts,polys)
                self._all_ids.append(item.patch_id); count+=1
            finally:
                try: eval_obj.to_mesh_clear()
                except Exception: pass
        return count

    def project_point(self, world_co, patch_id=None, max_dist=1e9):
        """
        Projects `world_co` onto specified CAD patch (or nearest). 
        Returns `(snapped_world_co, world_normal, dist, matched_patch_id)` or `None`.
        """
        co = Vector(world_co)
        if patch_id is not None:
            try:
                from . import cad_step
                scn = getattr(bpy.context, 'scene', None)
                sf = getattr(getattr(scn,'cad_origami',None),'scale_factor',0.001) if scn else 0.001
                res = cad_step.project_point_ocp(patch_id, co, scale_factor=sf)
                if res is not None:
                    snapped, norm, _dist_mm = res
                    n = Vector(norm)
                    return Vector(snapped), (n.normalized() if n.length > 1e-9 else Vector((0,0,1))), (Vector(snapped)-co).length, int(patch_id)
            except Exception:
                pass

        if patch_id is not None and patch_id in self._patches:
            entry = self._patches[patch_id]
            local_co = entry.matrix_inv @ co
            loc, norm, _idx, _d = entry.bvh.find_nearest(local_co, max_dist)
            if loc is not None:
                w_loc = entry.matrix_world @ loc
                w_norm = (entry.normal_matrix @ norm).normalized() if norm.length>1e-9 else Vector((0,0,1))
                return w_loc, w_norm, (w_loc - co).length, patch_id

        best = None
        best_dist = max_dist
        for pid in self._all_ids:
            entry = self._patches[pid]
            dx = max(entry.bbox_min.x - co.x, 0.0, co.x - entry.bbox_max.x)
            dy = max(entry.bbox_min.y - co.y, 0.0, co.y - entry.bbox_max.y)
            dz = max(entry.bbox_min.z - co.z, 0.0, co.z - entry.bbox_max.z)
            if (dx * dx + dy * dy + dz * dz) > best_dist * best_dist:
                continue
            local_co = entry.matrix_inv @ co
            loc, norm, _idx, _d = entry.bvh.find_nearest(local_co, best_dist)
            if loc is not None:
                w_loc = entry.matrix_world @ loc
                w_dist = (w_loc - co).length
                if w_dist < best_dist:
                    best_dist = w_dist
                    w_norm = (entry.normal_matrix @ norm).normalized() if norm.length>1e-9 else Vector((0,0,1))
                    best = (w_loc, w_norm, w_dist, pid)
        return best

    def sample_patch_surface(self, patch_id, world_co, strength=1.0):
        """Blends `world_co` toward the CAD surface by `strength in [0, 1]`."""
        co = Vector(world_co)
        res = self.project_point(co, patch_id=patch_id)
        if res is None:
            return co, Vector((0.0, 0.0, 1.0)), 0.0
        w_loc, w_norm, dist, _matched = res
        if strength >= 0.999:
            return w_loc, w_norm, dist
        if strength <= 0.001:
            return co, w_norm, dist
        return co.lerp(w_loc, strength), w_norm, dist
