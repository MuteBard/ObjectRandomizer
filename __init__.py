# SPDX-License-Identifier: MIT
"""
Shelf-style linear array: random per-item scale and tilt with a minimum gap (margin)
between items. Default: along a world axis. Optional: follow a curve (spline) by arc length.
"""

bl_info = {
    "name": "Object Randomizer",
    "author": "",
    "version": (0, 2, 2),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Shelf Array",
    "description": "Randomized row along an axis or along a curve",
    "category": "Object",
}

import math
import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
)
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Quaternion, Vector
from mathutils.geometry import interpolate_bezier


def _world_axis_range(obj: bpy.types.Object, axis: int) -> tuple[float, float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    vals = [c[axis] for c in corners]
    return min(vals), max(vals)


_OR_DIR_AXIS_SIGN = {
    "POS_X": (0, 1),
    "NEG_X": (0, -1),
    "POS_Y": (1, 1),
    "NEG_Y": (1, -1),
    "POS_Z": (2, 1),
    "NEG_Z": (2, -1),
}


def _poll_curve(_self, obj: bpy.types.Object) -> bool:
    return obj is None or obj.type == "CURVE"


class _SeededUniform:
    """Deterministic uniform floats from an int seed (xorshift32). Avoids stdlib random."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        s = seed & 0xFFFFFFFF
        self._state = s if s != 0 else 0x9E3779B9

    def uniform(self, a: float, b: float) -> float:
        if b <= a:
            return a
        x = self._state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17)
        x ^= (x << 5) & 0xFFFFFFFF
        self._state = x & 0xFFFFFFFF
        u = self._state / 4294967296.0
        return a + (b - a) * u


class _CurvePath:
    """Polyline in world space with arc-length lookup."""

    __slots__ = ("points", "cumlen", "total")

    def __init__(self, points: list[Vector]) -> None:
        if len(points) < 2:
            self.points = []
            self.cumlen = [0.0]
            self.total = 0.0
            return
        self.points = points
        cl = [0.0]
        acc = 0.0
        for i in range(len(points) - 1):
            acc += (points[i + 1] - points[i]).length
            cl.append(acc)
        self.cumlen = cl
        self.total = acc

    def position_tangent_at_length(self, s: float) -> tuple[Vector, Vector]:
        """Clamp s to [0, total]. Return (position, unit tangent)."""
        if not self.points:
            return Vector((0.0, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))
        if self.total <= 1e-20:
            p0 = self.points[0]
            return p0.copy(), Vector((1.0, 0.0, 0.0))
        s = max(0.0, min(s, self.total))
        for i in range(len(self.cumlen) - 1):
            if s <= self.cumlen[i + 1] + 1e-9:
                seg_start = self.cumlen[i]
                seg_end = self.cumlen[i + 1]
                denom = seg_end - seg_start
                if denom < 1e-20:
                    t = 0.0
                else:
                    t = (s - seg_start) / denom
                p0 = self.points[i]
                p1 = self.points[i + 1]
                seg = p1 - p0
                ln = seg.length
                tan = seg / ln if ln > 1e-20 else Vector((1.0, 0.0, 0.0))
                return p0 + seg * t, tan
        p0 = self.points[-2]
        p1 = self.points[-1]
        seg = p1 - p0
        ln = seg.length
        tan = seg / ln if ln > 1e-20 else Vector((1.0, 0.0, 0.0))
        return p1.copy(), tan

    def advance_length(self, s: float, delta: float) -> float:
        """Walk forward by delta along the polyline (distance in world units)."""
        if delta <= 0.0:
            return max(0.0, min(s, self.total))
        target = s + delta
        return max(0.0, min(target, self.total))

    def closest_length_to_point(self, p: Vector) -> float:
        """Arc length at closest point on the polyline to p."""
        if len(self.points) < 2:
            return 0.0
        best_d = 1e30
        best_s = 0.0
        for i in range(len(self.points) - 1):
            a = self.points[i]
            b = self.points[i + 1]
            ab = b - a
            lab = ab.length
            if lab < 1e-20:
                continue
            t = max(0.0, min(1.0, (p - a).dot(ab) / (lab * lab)))
            closest = a + ab * t
            d = (p - closest).length
            if d < best_d:
                best_d = d
                seg_len = lab * t
                best_s = self.cumlen[i] + seg_len
        return best_s


def _sample_bezier_spline(mw: Matrix, spline: bpy.types.Spline, res: int) -> list[Vector]:
    pts = spline.bezier_points
    n = len(pts)
    if n < 2:
        return []
    out: list[Vector] = []
    for i in range(n - 1):
        p0 = mw @ pts[i].co
        p1 = mw @ pts[i].handle_right
        p2 = mw @ pts[i + 1].handle_left
        p3 = mw @ pts[i + 1].co
        seg = interpolate_bezier(p0, p1, p2, p3, res + 1)
        if not out:
            out.extend(seg)
        else:
            out.extend(seg[1:])
    if spline.use_cyclic_u and n > 2:
        p0 = mw @ pts[-1].co
        p1 = mw @ pts[-1].handle_right
        p2 = mw @ pts[0].handle_left
        p3 = mw @ pts[0].co
        seg = interpolate_bezier(p0, p1, p2, p3, res + 1)
        out.extend(seg[1:])
    return out


def _sample_poly_spline(mw: Matrix, spline: bpy.types.Spline) -> list[Vector]:
    return [mw @ p.co.xyz for p in spline.points]


def _sample_nurbs_as_poly(mw: Matrix, spline: bpy.types.Spline) -> list[Vector]:
    return [mw @ p.co.xyz for p in spline.points]


def build_curve_path(curve_obj: bpy.types.Object, depsgraph, res: int) -> _CurvePath | None:
    ev = curve_obj.evaluated_get(depsgraph)
    if ev.type != "CURVE" or not ev.data or not ev.data.splines:
        return None
    mw = ev.matrix_world
    samples: list[Vector] = []
    for sp in ev.data.splines:
        if sp.type == "BEZIER":
            samples.extend(_sample_bezier_spline(mw, sp, res))
        elif sp.type == "POLY":
            seg = _sample_poly_spline(mw, sp)
            if samples and seg:
                samples.extend(seg[1:])
            else:
                samples.extend(seg)
        elif sp.type == "NURBS":
            seg = _sample_nurbs_as_poly(mw, sp)
            if samples and seg:
                samples.extend(seg[1:])
            else:
                samples.extend(seg)
    if len(samples) < 2:
        return None
    return _CurvePath(samples)


def _quat_axis_along_tangent(
    tangent: Vector,
    align_axis: str,
    tilt_rad: float,
    flip_along_path: bool,
    roll_rad: float,
    up_hint: str,
) -> Quaternion:
    """Right-handed basis: chosen local axis → tangent (optionally flipped). Tilt around local +X, then roll around tangent."""
    t = tangent.normalized()
    if t.length < 1e-8:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    if flip_along_path:
        t = -t
    if up_hint == "Y":
        up = Vector((0.0, 1.0, 0.0))
    elif up_hint == "X":
        up = Vector((1.0, 0.0, 0.0))
    else:
        up = Vector((0.0, 0.0, 1.0))
    if abs(t.dot(up)) > 0.995:
        if up_hint == "Z":
            up = Vector((0.0, 1.0, 0.0))
        elif up_hint == "Y":
            up = Vector((0.0, 0.0, 1.0))
        else:
            up = Vector((0.0, 1.0, 0.0))
    v1 = up - t * up.dot(t)
    if v1.length < 1e-8:
        alt = Vector((1.0, 0.0, 0.0))
        v1 = alt - t * alt.dot(t)
    if v1.length < 1e-8:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    v1.normalize()
    v2 = t.cross(v1)
    # Columns = world directions of local +X, +Y, +Z
    if align_axis == "X":
        c0, c1, c2 = t, v1, v2
    elif align_axis == "Y":
        c0, c1, c2 = -v1, t, v2
    else:
        c0, c1, c2 = v1, v2, t
    m = Matrix(
        (
            (c0.x, c1.x, c2.x),
            (c0.y, c1.y, c2.y),
            (c0.z, c1.z, c2.z),
        )
    )
    q_align = m.to_quaternion()
    q_tilt = Quaternion(Vector((1.0, 0.0, 0.0)), tilt_rad)
    q = q_align @ q_tilt
    if abs(roll_rad) > 1e-12:
        q = Quaternion(t, roll_rad) @ q
    return q


def _bbox_extent_along_tangent(obj: bpy.types.Object, tangent: Vector) -> tuple[float, float]:
    t = tangent.normalized()
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    projs = [c.dot(t) for c in corners]
    return min(projs), max(projs)


class OR_ShelfProps(PropertyGroup):
    path_curve: PointerProperty(
        name="Path curve",
        description="Optional curve to follow; leave empty for straight axis mode",
        type=bpy.types.Object,
        poll=_poll_curve,
    )
    curve_res_per_segment: IntProperty(
        name="Curve smoothness",
        description="Bezier samples per segment (higher = smoother path sampling)",
        default=12,
        min=2,
        soft_max=48,
    )
    align_tangent: BoolProperty(
        name="Align to tangent",
        description="Rotate each copy so the chosen local axis follows the curve",
        default=True,
    )
    curve_align_axis: EnumProperty(
        name="Axis along path",
        description="Which local axis of the mesh points along the path tangent",
        items=(
            ("X", "Local X", "Local +X follows the path"),
            ("Y", "Local Y", "Local +Y follows the path"),
            ("Z", "Local Z", "Local +Z follows the path"),
        ),
        default="X",
    )
    curve_align_flip: BoolProperty(
        name="Flip along path",
        description="Point the mesh along the tangent in the opposite direction (180° along the path)",
        default=False,
    )
    curve_roll_deg: FloatProperty(
        name="Roll",
        description="Spin around the path tangent after alignment (banking), in degrees",
        default=0.0,
        soft_min=-180.0,
        soft_max=180.0,
    )
    curve_up_axis: EnumProperty(
        name="Up hint",
        description="Which world axis is used to resolve roll when the path is not parallel to it",
        items=(
            ("Z", "World Z", "Prefer world +Z as up (default shelf)"),
            ("Y", "World Y", "Prefer world +Y as up"),
            ("X", "World X", "Prefer world +X as up"),
        ),
        default="Z",
    )
    margin: FloatProperty(
        name="Margin",
        description="Minimum gap between books along the row (scene units)",
        default=0.01,
        min=0.0,
        soft_max=1.0,
        unit="LENGTH",
    )
    count: IntProperty(
        name="Count",
        default=8,
        min=1,
        soft_max=100,
    )
    seed: IntProperty(
        name="Seed",
        default=0,
        min=0,
    )
    array_direction: EnumProperty(
        name="Direction",
        description="World axis (only when Path curve is empty)",
        items=(
            ("POS_X", "+X", "Toward world +X"),
            ("NEG_X", "-X", "Toward world -X"),
            ("POS_Y", "+Y", "Toward world +Y"),
            ("NEG_Y", "-Y", "Toward world -Y"),
            ("POS_Z", "+Z", "Toward world +Z"),
            ("NEG_Z", "-Z", "Toward world -Z"),
        ),
        default="POS_X",
    )
    width_min: FloatProperty(
        name="Width min",
        description="Scale along X (row direction)",
        default=0.08,
        min=0.0001,
        soft_max=2.0,
    )
    width_max: FloatProperty(
        name="Width max",
        default=0.14,
        min=0.0001,
        soft_max=2.0,
    )
    height_min: FloatProperty(
        name="Height min",
        description="Scale along Z (up)",
        default=0.2,
        min=0.0001,
        soft_max=3.0,
    )
    height_max: FloatProperty(
        name="Height max",
        default=0.28,
        min=0.0001,
        soft_max=3.0,
    )
    depth_min: FloatProperty(
        name="Depth min",
        description="Scale along Y (spine thickness)",
        default=0.02,
        min=0.0001,
        soft_max=1.0,
    )
    depth_max: FloatProperty(
        name="Depth max",
        default=0.04,
        min=0.0001,
        soft_max=1.0,
    )
    tilt_min: FloatProperty(
        name="Tilt min",
        description="Lean around local X (degrees); positive tips top toward +Y",
        default=-8.0,
        min=-89.0,
        max=89.0,
    )
    tilt_max: FloatProperty(
        name="Tilt max",
        default=8.0,
        min=-89.0,
        max=89.0,
    )


class OR_OT_GenerateShelfArray(Operator):
    bl_idname = "or.generate_shelf_array"
    bl_label = "Generate shelf array"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        src = context.active_object
        p = context.scene.or_shelf
        if p.width_min > p.width_max:
            self.report({"ERROR"}, "Width min must be ≤ width max")
            return {"CANCELLED"}
        if p.height_min > p.height_max:
            self.report({"ERROR"}, "Height min must be ≤ height max")
            return {"CANCELLED"}
        if p.depth_min > p.depth_max:
            self.report({"ERROR"}, "Depth min must be ≤ depth max")
            return {"CANCELLED"}
        if p.tilt_min > p.tilt_max:
            self.report({"ERROR"}, "Tilt min must be ≤ tilt max")
            return {"CANCELLED"}

        rng = _SeededUniform(p.seed)
        margin = p.margin

        coll_name = "OR_ShelfArray"
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            coll = bpy.data.collections.new(coll_name)
            context.scene.collection.children.link(coll)

        depsgraph = context.evaluated_depsgraph_get()
        context.view_layer.update()

        use_curve = p.path_curve is not None
        if use_curve:
            path = build_curve_path(p.path_curve, depsgraph, p.curve_res_per_segment)
            if path is None or path.total < 1e-6:
                self.report(
                    {"ERROR"},
                    "Path curve has no usable splines or zero length (try Bezier or Poly)",
                )
                return {"CANCELLED"}
            self._execute_curve(context, src, p, rng, margin, coll, path)
        else:
            self._execute_linear(context, src, p, rng, margin, coll)

        self.report({"INFO"}, f"Created {p.count} objects in collection '{coll_name}'")
        return {"FINISHED"}

    def _execute_linear(
        self,
        context,
        src: bpy.types.Object,
        p,
        rng: _SeededUniform,
        margin: float,
        coll: bpy.types.Collection,
    ) -> None:
        axis, sign = _OR_DIR_AXIS_SIGN[p.array_direction]
        src_min, src_max = _world_axis_range(src, axis)
        if sign > 0:
            cumulative = src_max + margin
        else:
            cumulative = src_min - margin

        for i in range(p.count):
            dup = src.copy()
            dup.data = src.data.copy()
            coll.objects.link(dup)

            w = rng.uniform(p.width_min, p.width_max)
            h = rng.uniform(p.height_min, p.height_max)
            d = rng.uniform(p.depth_min, p.depth_max)
            dup.scale = (w, d, h)

            tilt_deg = rng.uniform(p.tilt_min, p.tilt_max)
            dup.rotation_euler.x = src.rotation_euler.x + math.radians(tilt_deg)

            dup.location = src.location.copy()
            dup.rotation_euler.y = src.rotation_euler.y
            dup.rotation_euler.z = src.rotation_euler.z

            context.view_layer.update()
            mn, mx = _world_axis_range(dup, axis)
            if sign > 0:
                dup.location[axis] += cumulative - mn
            else:
                dup.location[axis] += cumulative - mx
            context.view_layer.update()

            mn, mx = _world_axis_range(dup, axis)
            if sign > 0:
                cumulative = mx + margin
            else:
                cumulative = mn - margin

            dup.name = f"{src.name}_or_{i + 1:03d}"
            dup.select_set(False)

    def _execute_curve(
        self,
        context,
        src: bpy.types.Object,
        p,
        rng: _SeededUniform,
        margin: float,
        coll: bpy.types.Collection,
        path: _CurvePath,
    ) -> None:
        context.view_layer.update()
        s_near = path.closest_length_to_point(src.matrix_world.translation)
        pos0, tang0 = path.position_tangent_at_length(s_near)
        t0 = tang0.normalized()
        corners = [src.matrix_world @ Vector(c) for c in src.bound_box]
        projs = [c.dot(t0) for c in corners]
        span = max(projs) - min(projs)
        s_cursor = path.advance_length(s_near, span + margin)

        for i in range(p.count):
            dup = src.copy()
            dup.data = src.data.copy()
            coll.objects.link(dup)

            w = rng.uniform(p.width_min, p.width_max)
            h = rng.uniform(p.height_min, p.height_max)
            d = rng.uniform(p.depth_min, p.depth_max)
            dup.scale = (w, d, h)

            tilt_deg = rng.uniform(p.tilt_min, p.tilt_max)
            tilt_rad = math.radians(tilt_deg)

            pos, tang = path.position_tangent_at_length(s_cursor)
            t = tang.normalized()

            if p.align_tangent:
                dup.rotation_mode = "QUATERNION"
                dup.rotation_quaternion = _quat_axis_along_tangent(
                    t,
                    p.curve_align_axis,
                    tilt_rad,
                    p.curve_align_flip,
                    math.radians(p.curve_roll_deg),
                    p.curve_up_axis,
                )
            else:
                dup.rotation_euler.x = src.rotation_euler.x + tilt_rad
                dup.rotation_euler.y = src.rotation_euler.y
                dup.rotation_euler.z = src.rotation_euler.z

            dup.location = pos
            context.view_layer.update()

            mn, mx = _bbox_extent_along_tangent(dup, t)
            shift = pos.dot(t) - mn
            dup.location += t * shift
            context.view_layer.update()

            mn, mx = _bbox_extent_along_tangent(dup, t)
            extent = mx - mn
            s_cursor = path.advance_length(s_cursor, extent + margin)

            dup.name = f"{src.name}_or_{i + 1:03d}"
            dup.select_set(False)


class OR_PT_ShelfPanel(Panel):
    bl_label = "Shelf array"
    bl_idname = "OR_PT_shelf"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Shelf Array"

    def draw(self, context):
        layout = self.layout
        p = context.scene.or_shelf
        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(p, "path_curve")
        col = layout.column()
        col.enabled = p.path_curve is not None
        col.prop(p, "curve_res_per_segment")
        col.prop(p, "align_tangent")
        sub = col.column()
        sub.enabled = p.align_tangent
        sub.prop(p, "curve_align_axis")
        sub.prop(p, "curve_align_flip")
        sub.prop(p, "curve_roll_deg")
        sub.prop(p, "curve_up_axis")

        layout.separator()
        layout.prop(p, "margin")
        row = layout.row()
        row.enabled = p.path_curve is None
        row.prop(p, "array_direction")
        layout.separator()
        layout.prop(p, "count")
        layout.prop(p, "seed")
        layout.separator()
        col = layout.column(align=True)
        col.prop(p, "width_min")
        col.prop(p, "width_max")
        col = layout.column(align=True)
        col.prop(p, "height_min")
        col.prop(p, "height_max")
        col = layout.column(align=True)
        col.prop(p, "depth_min")
        col.prop(p, "depth_max")
        col = layout.column(align=True)
        col.prop(p, "tilt_min")
        col.prop(p, "tilt_max")

        layout.separator()
        layout.operator("or.generate_shelf_array", icon="MOD_ARRAY")
        row = layout.row()
        row.enabled = context.active_object and context.active_object.type == "MESH"
        if p.path_curve:
            row.label(text="Follows curve; Direction is ignored", icon="INFO")
        else:
            row.label(
                text="Copies grow along Direction after the active object",
                icon="INFO",
            )


classes = (
    OR_ShelfProps,
    OR_OT_GenerateShelfArray,
    OR_PT_ShelfPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.or_shelf = PointerProperty(type=OR_ShelfProps)


def unregister():
    del bpy.types.Scene.or_shelf
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
