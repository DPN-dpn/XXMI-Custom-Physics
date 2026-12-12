"""Body collision capsule data model, endpoint tracking, and capsule projection math."""

import bpy
import numpy as np
from mathutils import Vector

MAX_BODY_COLLIDERS = 8


def _is_mesh(self, obj):
    return obj.type == "MESH"


def _is_empty(self, obj):
    return obj.type == "EMPTY"


def _on_collider_name_update(self, context):
    if self.handle and self.handle.type == "EMPTY" and self.name.strip():
        try:
            self.handle.name = self.name.strip()
        except Exception:
            pass


class XXMI_PG_body_collider(bpy.types.PropertyGroup):
    """두 메쉬 정점을 실시간 추종하는 신체 충돌 캡슐 슬롯."""
    name: bpy.props.StringProperty(
        name="충돌체 이름",
        default="신체 캡슐",
        update=_on_collider_name_update,
    )
    enabled: bpy.props.BoolProperty(
        name="사용",
        description="이 충돌 캡슐을 프리뷰와 인게임 충돌 판정에 포함합니다",
        default=True,
    )
    handle: bpy.props.PointerProperty(
        name="캡슐 핸들",
        type=bpy.types.Object,
        poll=_is_empty,
        description="뷰포트에서 캡슐의 위치와 방향을 조절하는 Empty 오브젝트입니다",
    )
    anchor_mesh: bpy.props.PointerProperty(
        name="기준 메쉬",
        type=bpy.types.Object,
        poll=_is_mesh,
        description="캡슐이 따라갈 기준 정점 두 개가 속한 메쉬입니다",
    )
    anchor_vertices: bpy.props.IntVectorProperty(
        name="기준 정점",
        size=2,
        default=(-1, -1),
        description="인게임 스키닝에서 캡슐을 추적할 메쉬 정점 인덱스 두 개",
    )
    radius: bpy.props.FloatProperty(
        name="반경",
        description="충돌 캡슐의 반지름 (m)",
        default=0.05,
        min=0.005,
        max=0.5,
        step=0.5,
        precision=3,
        subtype="DISTANCE",
    )
    axis_length: bpy.props.FloatProperty(
        name="축 길이",
        description="양 끝 구 중심 사이의 축 길이 (m)",
        default=0.20,
        min=0.0,
        max=1.5,
        step=1.0,
        precision=3,
        subtype="DISTANCE",
    )


def capsule_endpoints(item):
    """Return world-space (start, end) Vector tuple for a collider item, or None."""
    handle = getattr(item, "handle", None)
    if not handle or handle.type != "EMPTY":
        return None
    transform = handle.matrix_world
    axis = transform.to_3x3() @ Vector((0.0, 0.0, 1.0))
    if axis.length < 1e-6:
        return None
    offset = axis.normalized() * (0.5 * float(item.axis_length))
    center = transform.translation
    return center - offset, center + offset


def _rotation_between(a, b):
    """Return 3x3 rotation matrix aligning unit vector a to unit vector b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    la = np.linalg.norm(a)
    lb = np.linalg.norm(b)
    if la < 1e-8 or lb < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = a / la
    b = b / lb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-7:
        hint = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, hint)
        axis = axis / max(np.linalg.norm(axis), 1e-8)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / max(s * s, 1e-12))


def follow_endpoints(rest_anchors, live_anchors, rest_endpoints):
    """Transform rest capsule endpoints using two tracked rest->live anchor points."""
    ra0, ra1 = np.asarray(rest_anchors[0], dtype=np.float64), np.asarray(rest_anchors[1], dtype=np.float64)
    la0, la1 = np.asarray(live_anchors[0], dtype=np.float64), np.asarray(live_anchors[1], dtype=np.float64)
    rest_vec = ra1 - ra0
    live_vec = la1 - la0
    if np.linalg.norm(rest_vec) < 1e-6 or np.linalg.norm(live_vec) < 1e-6:
        return None
    rot = _rotation_between(rest_vec, live_vec)
    rest_mid = 0.5 * (ra0 + ra1)
    live_mid = 0.5 * (la0 + la1)
    e0 = live_mid + rot @ (np.asarray(rest_endpoints[0], dtype=np.float64) - rest_mid)
    e1 = live_mid + rot @ (np.asarray(rest_endpoints[1], dtype=np.float64) - rest_mid)
    return e0, e1


def project_point_outside_capsule(point, cap_start, cap_end, radius):
    """Push a 3D point outside a capsule if penetrating. Returns (new_point, normal_or_None)."""
    p = np.asarray(point, dtype=np.float64)
    a = np.asarray(cap_start, dtype=np.float64)
    b = np.asarray(cap_end, dtype=np.float64)
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    t = 0.0 if ab_len_sq < 1e-10 else float(np.clip(np.dot(p - a, ab) / ab_len_sq, 0.0, 1.0))
    closest = a + ab * t
    diff = p - closest
    dist = float(np.linalg.norm(diff))
    if dist >= radius:
        return p, None
    if dist < 1e-7:
        normal = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        normal = diff / dist
    return closest + normal * radius, normal


def collider_specs(props):
    """Return validated world-space specs for all enabled body colliders."""
    specs = []
    for item in getattr(props, "body_colliders", ()):
        if not item.enabled:
            continue
        mesh = item.anchor_mesh
        handle = item.handle
        if not mesh or mesh.type != "MESH" or not handle or handle.type != "EMPTY":
            continue
        indices = tuple(int(i) for i in item.anchor_vertices)
        if len(set(indices)) != 2 or any(i < 0 or i >= len(mesh.data.vertices) for i in indices):
            continue
        endpoints = capsule_endpoints(item)
        if endpoints is None:
            continue
        anchors_world = [
            np.array(mesh.matrix_world @ mesh.data.vertices[i].co, dtype=np.float64)
            for i in indices
        ]
        start_w = np.array(endpoints[0], dtype=np.float64)
        end_w = np.array(endpoints[1], dtype=np.float64)
        radius = float(item.radius)
        if not np.isfinite(np.r_[start_w, end_w, anchors_world[0], anchors_world[1], radius]).all():
            continue
        specs.append(
            {
                "name": item.name,
                "item": item,
                "anchor_mesh": mesh,
                "anchor_vertices": indices,
                "anchors_world": anchors_world,
                "start_world": start_w,
                "end_world": end_w,
                "radius": radius,
            }
        )
    return specs[:MAX_BODY_COLLIDERS]


def preview_body_colliders(props, depsgraph=None):
    """Return list of (name, start_world, end_world, radius) for viewport preview."""
    result = []
    for spec in collider_specs(props):
        mesh = spec["anchor_mesh"]
        indices = spec["anchor_vertices"]
        if depsgraph is not None:
            evaluated = mesh.evaluated_get(depsgraph)
            if len(evaluated.data.vertices) == len(mesh.data.vertices):
                live = [
                    np.array(evaluated.matrix_world @ evaluated.data.vertices[i].co, dtype=np.float64)
                    for i in indices
                ]
                ends = follow_endpoints(spec["anchors_world"], live, (spec["start_world"], spec["end_world"]))
                if ends is not None:
                    result.append((spec["name"], ends[0], ends[1], spec["radius"]))
                    continue
        result.append((spec["name"], spec["start_world"], spec["end_world"], spec["radius"]))
    return result


# Registered by source/properties.py before XXMI_PG_custom_physics_props
classes = ()


def register():
    pass


def unregister():
    pass
