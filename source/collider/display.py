"""Draw authored body collision capsules in the 3D viewport."""

import math

import bpy
from mathutils import Vector

_draw_handle = None
_shader = None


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
    if not items:
        return
    active = getattr(props, "body_collider_index", -1)
    colors = ((0.13, 0.75, 0.86, 1.0), (1.0, 0.61, 0.17, 1.0), (0.57, 0.57, 0.57, 1.0))
    lines = [[], [], []]
    for i, item in enumerate(items):
        handle = item.handle
        if not handle or not handle.visible_get(view_layer=context.view_layer, viewport=space):
            continue
        endpoints = capsule_endpoints(item)
        if endpoints is None:
            continue
        kind = 2 if not item.enabled else int(i == active)
        lines[kind].extend(capsule_wire(*endpoints, item.radius))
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
