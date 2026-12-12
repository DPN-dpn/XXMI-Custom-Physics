"""Keep physics masks outside Blender's skeletal weight normalization.

POINT attributes survive .blend saving and mesh editing. Vertex groups are a
temporary authoring interface when parked; preview/export read either representation.
"""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json

import bpy
import numpy as np

KEY = "_xxmi_physics_weights"
PARKED = "_xxmi_physics_weight_parked"
EDIT = "_xxmi_physics_weight_editing"
AUTO = "_xxmi_previous_auto_normalize"
_depth = 0


def id_is_editable(block):
    """Older Blender lacks ID.is_editable; keep linked/evaluated data protected."""
    editable = getattr(block, "is_editable", None)
    if editable is not None:
        return bool(editable)
    return block.library is None and not getattr(block, "is_evaluated", False)


def _entries(obj):
    raw = obj.get(KEY)
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
        if data["version"] != 1 or not isinstance(data["groups"], dict):
            raise ValueError()
        for name, item in data["groups"].items():
            attr = obj.data.attributes.get(item["attribute"])
            if (
                not name.startswith("XXMI_")
                or not isinstance(item["locked"], bool)
                or not attr
                or attr.domain != "POINT"
                or attr.data_type != "FLOAT"
            ):
                raise ValueError()
        return data["groups"]
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"{obj.name}: 보관된 물리 가중치 데이터가 올바르지 않습니다.") from error


def _write_entries(obj, entries):
    if entries:
        obj[KEY] = json.dumps({"version": 1, "groups": entries}, ensure_ascii=False)
    elif KEY in obj:
        del obj[KEY]


def is_parked_mode(scene):
    """Return True when the user explicitly parked weights and is not editing them."""
    return bool(scene and scene.get(PARKED, False) and not scene.get(EDIT, False))


def has_stored_weights(obj):
    return obj.type == "MESH" and KEY in obj


def group_names(obj):
    if obj.type != "MESH":
        return set()
    return set(_entries(obj)) | {g.name for g in obj.vertex_groups if g.name.startswith("XXMI_")}


def has_group(obj, name):
    if obj.type != "MESH":
        return False
    return obj.vertex_groups.get(name) is not None or name in _entries(obj)


def has_any_xxmi_group(obj):
    if obj.type != "MESH":
        return False
    if any(g.name.startswith("XXMI_") for g in obj.vertex_groups):
        return True
    return bool(_entries(obj))


def read_weights(obj, names):
    """Read all requested masks in one membership pass; live vertex groups take priority."""
    names = list(names)
    entries = _entries(obj)
    if obj.mode == "EDIT":
        import bmesh

        mesh = bmesh.from_edit_mesh(obj.data)
        deform = mesh.verts.layers.deform.active
        result = {}
        for name in names:
            group = obj.vertex_groups.get(name)
            attribute = mesh.verts.layers.float.get(entries[name]["attribute"]) if name in entries else None
            if group is not None and deform is not None:
                result[name] = np.fromiter(
                    (v[deform].get(group.index, 0.0) for v in mesh.verts),
                    dtype=np.float32,
                    count=len(mesh.verts),
                )
            elif group is None and attribute is not None:
                result[name] = np.fromiter(
                    (v[attribute] for v in mesh.verts),
                    dtype=np.float32,
                    count=len(mesh.verts),
                )
            else:
                result[name] = np.zeros(len(mesh.verts), dtype=np.float32)
        return result

    n_verts = len(obj.data.vertices)
    result = {name: np.zeros(n_verts, dtype=np.float32) for name in names}
    live = {}
    for name in names:
        vg = obj.vertex_groups.get(name)
        if vg is not None:
            live[vg.index] = name
        elif name in entries:
            obj.data.attributes[entries[name]["attribute"]].data.foreach_get("value", result[name])
    if live:
        for vertex in obj.data.vertices:
            for member in vertex.groups:
                name = live.get(member.group)
                if name is not None:
                    result[name][vertex.index] = member.weight
    return result


def group_is_locked(obj, name):
    vg = obj.vertex_groups.get(name)
    if vg is not None:
        return bool(vg.lock_weight)
    return bool(_entries(obj).get(name, {}).get("locked", False))


def write_weights(obj, arrays):
    """Update existing masks in place without exposing parked groups or touching skin."""
    entries = _entries(obj)
    values = {}
    for name, data in arrays.items():
        if not name.startswith("XXMI_") or not has_group(obj, name):
            raise ValueError(f"{obj.name}: 기존 물리 가중치만 수정할 수 있습니다: {name}")
        value = np.asarray(data, dtype=np.float32)
        if value.shape != (len(obj.data.vertices),) or not np.isfinite(value).all() or (value < 0).any() or (value > 1).any():
            raise ValueError(f"{obj.name}: 물리 가중치 범위가 올바르지 않습니다.")
        values[name] = np.ascontiguousarray(value)
    previous = read_weights(obj, values)
    for name, value in values.items():
        changed = np.flatnonzero(value != previous[name])
        if not len(changed):
            continue
        vg = obj.vertex_groups.get(name)
        if vg is not None:
            for index in changed:
                if value[index] > 0.0:
                    vg.add([int(index)], float(value[index]), "REPLACE")
                else:
                    vg.remove([int(index)])
        if name in entries:
            obj.data.attributes[entries[name]["attribute"]].data.foreach_set("value", value)
    obj.data.update()


def _targets():
    return [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH" and (KEY in obj or any(g.name.startswith("XXMI_") for g in obj.vertex_groups))
    ]


def _validate(objects):
    for obj in objects:
        _entries(obj)
        if obj.data.users > 1 or not id_is_editable(obj) or not id_is_editable(obj.data):
            raise ValueError(f"{obj.name}: 공유/읽기 전용 메시입니다. 메시를 단일 사용자로 만든 뒤 다시 실행해주세요.")
        for group in obj.vertex_groups:
            if group.name.startswith("XXMI_"):
                attr = obj.data.attributes.get("_xxmiw_" + hashlib.sha1(group.name.encode()).hexdigest())
                if attr is not None and (attr.domain != "POINT" or attr.data_type != "FLOAT"):
                    raise ValueError(f"{obj.name}: 물리 가중치 속성 이름이 다른 데이터와 충돌합니다.")


@contextmanager
def _object_mode(context):
    """Flush edit data, then preserve the caller's resulting mode/selection."""
    active = context.view_layer.objects.active
    mode = active.mode if active else "OBJECT"
    editing = list(context.objects_in_mode) if mode == "EDIT" else []
    if mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        yield
    finally:
        if active and active.name in context.view_layer.objects:
            context.view_layer.objects.active = active
            if mode != "OBJECT":
                for obj in editing:
                    obj.select_set(True)
                bpy.ops.object.mode_set(mode=mode)


def _restore(objects):
    for obj in objects:
        entries = _entries(obj)
        arrays = read_weights(obj, entries)
        for name, item in entries.items():
            if obj.vertex_groups.get(name) is not None:
                continue
            vg = obj.vertex_groups.new(name=name)
            for index in np.flatnonzero(arrays[name]):
                vg.add([int(index)], float(arrays[name][index]), "REPLACE")
            vg.lock_weight = item["locked"]


def _park(objects):
    for obj in objects:
        old = _entries(obj)
        groups = [g for g in obj.vertex_groups if g.name.startswith("XXMI_")]
        arrays = read_weights(obj, [g.name for g in groups])
        entries = {}
        for vg in groups:
            attr_name = old.get(vg.name, {}).get("attribute") or "_xxmiw_" + hashlib.sha1(vg.name.encode()).hexdigest()
            attr = obj.data.attributes.get(attr_name)
            if attr is None:
                attr = obj.data.attributes.new(attr_name, "FLOAT", "POINT")
            elif attr.domain != "POINT" or attr.data_type != "FLOAT":
                raise ValueError(f"{obj.name}: 물리 가중치 속성 이름이 다른 데이터와 충돌합니다.")
            attr.data.foreach_set("value", arrays[vg.name])
            entries[vg.name] = {"attribute": attr.name, "locked": bool(vg.lock_weight)}
        _write_entries(obj, entries)
        for vg in groups:
            obj.vertex_groups.remove(vg)
        used = {item["attribute"] for item in entries.values()}
        for item in old.values():
            if item["attribute"] not in used:
                attr = obj.data.attributes.get(item["attribute"])
                if attr is not None:
                    obj.data.attributes.remove(attr)


def park(context):
    objects = _targets()
    _validate(objects)
    with _object_mode(context):
        if not context.scene.get(EDIT, False):
            _restore(objects)
        _park(objects)


def restore(context):
    objects = _targets()
    _validate(objects)
    with _object_mode(context):
        _restore(objects)


def rename_group(obj, old, new):
    if obj.type != "MESH" or KEY not in obj:
        return
    entries = _entries(obj)
    if old in entries:
        if new in entries or obj.vertex_groups.get(new) is not None:
            raise ValueError("같은 이름의 물리 가중치가 이미 있습니다.")
        entries[new] = entries.pop(old)
        _write_entries(obj, entries)


def clear_stored(obj):
    """Remove all stored XXMI physics attributes and metadata from a mesh object."""
    if obj.type != "MESH" or KEY not in obj:
        return
    raw = obj.get(KEY)
    try:
        data = json.loads(raw)
        groups = data.get("groups", {}) if isinstance(data, dict) else {}
    except Exception:
        groups = {}
    for item in groups.values():
        attr_name = item.get("attribute") if isinstance(item, dict) else None
        if attr_name:
            attr = obj.data.attributes.get(attr_name)
            if attr is not None:
                obj.data.attributes.remove(attr)
    if KEY in obj:
        del obj[KEY]


def protected_execute(function):
    """Temporarily restore parked groups while authoring operators run, then re-park."""
    if getattr(function, "_xxmi_protected", False):
        return function

    @wraps(function)
    def execute(self, context):
        global _depth
        if _depth:
            return function(self, context)
        scene = context.scene
        keep_parked = is_parked_mode(scene)
        has_any_stored = any(has_stored_weights(o) for o in bpy.data.objects)
        if not keep_parked and not has_any_stored:
            return function(self, context)
        try:
            if scene.get(EDIT, False):
                _validate(_targets())
            elif has_any_stored:
                restore(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _depth += 1
        try:
            return function(self, context)
        finally:
            _depth -= 1
            if keep_parked:
                objects = _targets()
                if objects:
                    _validate(objects)
                    with _object_mode(context):
                        _park(objects)

    execute._xxmi_protected = True
    return execute


class XXMI_OT_store_physics_weights(bpy.types.Operator):
    bl_idname = "object.xxmi_store_physics_weights"
    bl_label = "모델 편집용으로 보관"
    bl_description = "물리 가중치를 메시 속성에 보관해 일반 본 웨이트 정규화(Normalize All)에서 제외합니다"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            park(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        scene = context.scene
        if scene.get(EDIT, False):
            scene.tool_settings.use_auto_normalize = bool(scene.get(AUTO, False))
        scene[PARKED] = True
        scene[EDIT] = False
        if AUTO in scene:
            del scene[AUTO]
        self.report({"INFO"}, "물리 가중치를 보관했습니다. 일반 정규화·프리뷰·내보내기를 그대로 사용할 수 있습니다.")
        return {"FINISHED"}


class XXMI_OT_edit_physics_weights(bpy.types.Operator):
    bl_idname = "object.xxmi_edit_physics_weights"
    bl_label = "물리 웨이트 직접 편집"
    bl_description = "보관된 물리 버텍스 그룹을 꺼내 직접 웨이트 페인트합니다. 끝나면 다시 보관을 눌러주세요"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            if not context.scene.get(EDIT, False):
                restore(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        scene = context.scene
        if not scene.get(EDIT, False):
            scene[AUTO] = scene.tool_settings.use_auto_normalize
        scene[EDIT] = True
        scene.tool_settings.use_auto_normalize = False
        self.report({"INFO"}, "물리 웨이트 직접 편집 모드입니다. 완료 후 [편집 완료 · 다시 보관]을 눌러주세요.")
        return {"FINISHED"}


classes = (
    XXMI_OT_store_physics_weights,
    XXMI_OT_edit_physics_weights,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
