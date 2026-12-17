"""Draw authored body collision capsules in the 3D viewport."""

import math

import bpy
from mathutils import Vector

_draw_handle = None
_shader = None
_AUTO_COLLIDER_CACHE = []


def clear_auto_colliders():
    _AUTO_COLLIDER_CACHE.clear()


def refresh_auto_colliders(context):
    """Recompute auto hair-body collision spheres and cache them for viewport drawing."""
    _AUTO_COLLIDER_CACHE.clear()
    scene = getattr(context, "scene", None)
    props = getattr(scene, "xxmi_custom_physics_props", None) if scene else None
    if not props or not getattr(props, "enable_hair_body_collision", True):
        return 0
    try:
        from ..bone.data import physical_bone_items
        from ..bone.frames import authored_chains
        from ..core.hair_colliders import fit_hair_colliders

        active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
        if not active_bones:
            return 0
        chains = authored_chains(props, active_bones)
        if not chains:
            return 0
        spheres = fit_hair_colliders(context, props, chains)
        _AUTO_COLLIDER_CACHE.extend(spheres)
    except Exception:
        return 0
    return len(_AUTO_COLLIDER_CACHE)


def sphere_wire(center, radius):
    """Return pairs of vertices for 3 orthogonal great circles (XY, YZ, XZ)."""
    c = Vector(center)
    r = float(radius)
    lines = []
    steps = 24
    for i in range(steps):
        a0 = i * math.tau / steps
        a1 = ((i + 1) % steps) * math.tau / steps
        c0, s0 = math.cos(a0) * r, math.sin(a0) * r
        c1, s1 = math.cos(a1) * r, math.sin(a1) * r
        lines.extend((c + Vector((c0, s0, 0.0)), c + Vector((c1, s1, 0.0))))
        lines.extend((c + Vector((0.0, c0, s0)), c + Vector((0.0, c1, s1))))
        lines.extend((c + Vector((c0, 0.0, s0)), c + Vector((c1, 0.0, s1))))
    return lines


def capsule_wire(start, end, radius):
    """Return pairs of vertices for rings, sides, and hemisphere arcs."""
    axis = end - start
    length = axis.length
    axis = axis / length if length > 1e-8 else Vector((0.0, 0.0, 1.0))
    hint = Vector((0.0, 1.0, 0.0)) if abs(axis.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = axis.cross(hint).normalized()
    v = axis.cross(u)
    circle = [u * math.cos(i * math.tau / 24) + v * math.sin(i * math.tau / 24) for i in range(24)]
    lines = []
    for origin in (start, end) if length > 1e-8 else (start,):
        for i, side in enumerate(circle):
            lines.extend((origin + radius * side, origin + radius * circle[(i + 1) % len(circle)]))
    for side in circle[::3]:
        if length > 1e-8:
            lines.extend((start + side * radius, end + side * radius))
        for center, pole in ((start, -axis), (end, axis)):
            previous = center + side * radius
            for i in range(1, 7):
                theta = i * math.pi / 12
                point = center + radius * (side * math.cos(theta) + pole * math.sin(theta))
                lines.extend((previous, point))
                previous = point
    return lines


def draw():
    import gpu
    from gpu_extras.batch import batch_for_shader
    from .data import capsule_endpoints

    context = bpy.context
    space = context.space_data
    props = getattr(context.scene, "xxmi_custom_physics_props", None)
    if not props or space is None or not space.overlay.show_overlays:
        return
    items = getattr(props, "body_colliders", ())
    show_auto = bool(
        getattr(props, "enable_hair_body_collision", True)
        and getattr(props, "show_auto_collider_gizmo", False)
        and _AUTO_COLLIDER_CACHE
    )
    if not items and not show_auto:
        return
    active = getattr(props, "body_collider_index", -1)
    colors = (
        (0.13, 0.75, 0.86, 1.0),
        (1.0, 0.61, 0.17, 1.0),
        (0.57, 0.57, 0.57, 1.0),
        (0.25, 0.90, 0.45, 0.85),
    )
    lines = [[], [], [], []]
    for i, item in enumerate(items):
        handle = item.handle
        if not handle or not handle.visible_get(view_layer=context.view_layer, viewport=space):
            continue
        endpoints = capsule_endpoints(item)
        if endpoints is None:
            continue
        kind = 2 if not item.enabled else int(i == active)
        lines[kind].extend(capsule_wire(*endpoints, item.radius))
    if show_auto:
        for cx, cy, cz, r in _AUTO_COLLIDER_CACHE:
            lines[3].extend(sphere_wire((cx, cy, cz), r))
    if not any(lines):
        return

    global _shader
    if _shader is None:
        identifier = "UNIFORM_COLOR" if bpy.app.version >= (4, 0, 0) else "3D_UNIFORM_COLOR"
        _shader = gpu.shader.from_builtin(identifier)
    depth = gpu.state.depth_test_get()
    gpu.state.depth_test_set("NONE")
    try:
        _shader.bind()
        for color, vertices in zip(colors, lines):
            if vertices:
                _shader.uniform_float("color", color)
                batch_for_shader(_shader, "LINES", {"pos": vertices}).draw(_shader)
    finally:
        gpu.state.depth_test_set(depth)


def register():
    global _draw_handle
    if not bpy.app.background and _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _draw_handle, _shader
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    _shader = None
