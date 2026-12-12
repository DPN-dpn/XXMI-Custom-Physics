"""Normalize registered physics masks only, including parked POINT attributes."""

import bpy
import numpy as np

from ..core import weight_storage as storage
from .data import physical_bone_items


def normalize_matrix(weights, locked, selected=None, mode="SUM_ONE"):
    original = np.asarray(weights, dtype=np.float32)
    if original.ndim != 2 or not np.isfinite(original).all() or (original < 0).any() or (original > 1).any():
        raise ValueError("물리 가중치에 유효하지 않은 수치가 있습니다.")
    if mode not in {"SUM_ONE", "LIMIT_ONE"}:
        raise ValueError("지원하지 않는 정규화 방식입니다.")
    locked = np.asarray(locked, dtype=bool)
    if locked.shape != (original.shape[1],):
        raise ValueError("물리 그룹 잠금 정보가 다릅니다.")
    selected = np.ones(len(original), dtype=bool) if selected is None else np.asarray(selected, dtype=bool)
    if selected.shape != (len(original),):
        raise ValueError("선택 정점 정보가 다릅니다.")

    result = original.copy()
    values = original.astype(np.float64)
    total = values.sum(1)
    fixed = values[:, locked].sum(1)
    free = values[:, ~locked].sum(1)
    eligible = selected & ((abs(total - 1.0) > 1e-7) if mode == "SUM_ONE" else (total > 1.0 + 1e-7)) & (total > 0.0)
    blocked = eligible & ((fixed > 1.0 + 1e-7) | (free <= 0.0))
    rows = np.flatnonzero(eligible & ~blocked)
    if len(rows) and (~locked).any():
        columns = np.flatnonzero(~locked)
        result[np.ix_(rows, columns)] = (
            values[np.ix_(rows, columns)] * (np.maximum(0.0, 1.0 - fixed[rows]) / free[rows])[:, None]
        ).astype(np.float32)
    return result, int(np.any(result != original, axis=1).sum()), int(blocked.sum())


def normalize_physics(context, scope="SELECTED", mode="SUM_ONE", selected_vertices_only=False):
    props = context.scene.xxmi_custom_physics_props
    if props.is_preview_running:
        raise ValueError("물리 프리뷰를 멈춘 뒤 정규화해주세요.")
    registered = []
    seen = set()
    for item in physical_bone_items(props):
        if item.name:
            vg_name = "XXMI_" + item.name
            if vg_name not in seen:
                seen.add(vg_name)
                registered.append(vg_name)
    if not registered:
        raise ValueError("등록된 물리 본이 없습니다.")
    if scope not in {"SELECTED", "REGISTERED"}:
        raise ValueError("지원하지 않는 정규화 대상입니다.")
    source = context.selected_objects if scope == "SELECTED" else context.scene.objects
    objects = [o for o in source if o.type == "MESH" and any(storage.has_group(o, name) for name in registered)]
    if not objects:
        raise ValueError("대상 메쉬에 등록된 커스텀 피직스 가중치가 없습니다.")
    storage._validate(objects)

    plans = []
    changed = 0
    blocked = 0
    with storage._object_mode(context):
        for obj in objects:
            names = [name for name in registered if storage.has_group(obj, name)]
            arrays = storage.read_weights(obj, names)
            before = np.column_stack([arrays[name] for name in names])
            selection = np.array([v.select for v in obj.data.vertices], dtype=bool) if selected_vertices_only else None
            after, count, skipped = normalize_matrix(
                before, [storage.group_is_locked(obj, n) for n in names], selection, mode
            )
            blocked += skipped
            if count:
                plans.append((obj, arrays, {name: after[:, i].copy() for i, name in enumerate(names)}))
                changed += count

        written = []
        try:
            for obj, before, after in plans:
                written.append((obj, before))
                storage.write_weights(obj, after)
        except BaseException:
            for obj, before in reversed(written):
                storage.write_weights(obj, before)
            raise
    return {"objects": len(plans), "vertices": changed, "locked_vertices": blocked}


class XXMI_OT_normalize_physics_weights(bpy.types.Operator):
    bl_idname = "object.xxmi_normalize_physics_weights"
    bl_label = "커스텀 피직스만 노멀라이즈"
    bl_description = (
        "프리뷰를 멈춘 뒤 사용하세요. 등록된 물리 본끼리만 정점별 가중치 합을 맞추며 "
        "일반 본·강체 표시 그룹과 잠긴 물리 그룹은 유지합니다"
    )
    bl_options = {"REGISTER", "UNDO"}

    scope: bpy.props.EnumProperty(
        name="대상",
        items=[
            ("SELECTED", "선택한 메쉬", "선택한 메쉬의 물리 가중치만 처리"),
            ("REGISTERED", "씬의 등록된 메쉬 전체", "현재 씬에서 등록된 물리 가중치가 있는 모든 메쉬 처리"),
        ],
        default="SELECTED",
    )
    mode: bpy.props.EnumProperty(
        name="방식",
        items=[
            ("SUM_ONE", "합계를 1로 맞춤", "가중치가 있는 정점의 물리 본 합계를 1로 정규화"),
            ("LIMIT_ONE", "합계 1 초과만 줄임", "1 이하의 기존 강도는 유지하고, 초과한 합계만 비율대로 줄임"),
        ],
        default="SUM_ONE",
    )
    selected_vertices_only: bpy.props.BoolProperty(
        name="선택한 정점만",
        description="선택된 정점에만 적용합니다. 편집 모드에서 실행하면 기본으로 켜집니다",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and len(props.bone_items) and not props.is_preview_running)

    def invoke(self, context, event):
        self.selected_vertices_only = context.mode == "EDIT_MESH"
        if not any(o.type == "MESH" for o in context.selected_objects):
            self.scope = "REGISTERED"
        return context.window_manager.invoke_props_dialog(self, width=400)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "scope")
        layout.prop(self, "mode")
        layout.prop(self, "selected_vertices_only")
        if self.mode == "SUM_ONE":
            layout.label(text="합계 0.3 → 1.0처럼 약한 가중치도 커집니다.")
        else:
            layout.label(text="합계 1 이하의 가중치는 그대로 유지합니다.")
        layout.label(text="일반 본·강체 표시·잠긴 물리 그룹은 유지합니다.")

    def execute(self, context):
        try:
            stats = normalize_physics(context, self.scope, self.mode, self.selected_vertices_only)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        message = f"커스텀 피직스 정규화: {stats['objects']}개 메쉬, {stats['vertices']}개 정점"
        if stats["locked_vertices"]:
            message += f" · 잠금으로 {stats['locked_vertices']}개 정점 유지"
        self.report({"INFO"}, message)
        return {"FINISHED"}


classes = (XXMI_OT_normalize_physics_weights,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
