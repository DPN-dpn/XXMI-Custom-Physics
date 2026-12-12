import json
import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree
from ..utils import world_vertex_positions


def get_bone_vg_name(bname):
    """모핑 본의 버텍스 그룹 이름을 반환합니다. (규칙: XXMI_<본이름>)"""
    return f"XXMI_{bname}"


def handle_bone_item_rename(item, context=None):
    """
    모핑 본 슬롯의 이름(item.name)이 변경되었을 때:
    1. 관련 메쉬들의 버텍스 그룹 이름을 XXMI_<이전이름>에서 XXMI_<새이름>으로 일괄 변경
    2. 물리 리그(XXMI_Physics_Rig / XXMI_Breast_Rig) 내의 본 이름 변경
    3. item.prev_name 갱신
    """
    if not item:
        return

    new_name = item.name.strip()
    if not new_name:
        return

    prev_name = getattr(item, "prev_name", "")
    if not prev_name:
        item.prev_name = new_name
        return

    if prev_name == new_name:
        return

    old_vg_name = get_bone_vg_name(prev_name)
    new_vg_name = get_bone_vg_name(new_name)

    # 1. 씬 내 모든 메쉬 오브젝트의 버텍스 그룹(및 보관 속성) 이름 일괄 변경
    from ..core import weight_storage
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            vg = obj.vertex_groups.get(old_vg_name)
            if vg:
                vg.name = new_vg_name
            try:
                weight_storage.rename_group(obj, old_vg_name, new_vg_name)
            except ValueError:
                pass

    # 2. 물리 리그 내의 본 이름 변경
    props = getattr(bpy.context.scene, "xxmi_custom_physics_props", None) if bpy.context else None
    rig = None
    if props and props.anchor_obj:
        rig = props.anchor_obj
    else:
        rig = bpy.data.objects.get("XXMI_Physics_Rig") or bpy.data.objects.get("XXMI_Breast_Rig")

    if rig and rig.type == 'ARMATURE':
        from ..utils import ensure_object_visible
        was_mode = bpy.context.mode
        orig_active = bpy.context.view_layer.objects.active
        ensure_object_visible(bpy.context, rig)
        if was_mode != 'OBJECT':
            try:
                bpy.ops.object.mode_set(mode='OBJECT')
            except Exception:
                pass

        try:
            bpy.context.view_layer.objects.active = rig
            bpy.ops.object.mode_set(mode='EDIT')
            target_eb = rig.data.edit_bones.get(prev_name)
            if not target_eb:
                p_low = prev_name.lower()
                for eb in rig.data.edit_bones:
                    if eb.name.lower() == p_low:
                        target_eb = eb
                        break
            if target_eb:
                target_eb.name = new_name
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass

        if orig_active and orig_active.name in bpy.data.objects:
            try:
                ensure_object_visible(bpy.context, orig_active)
                bpy.context.view_layer.objects.active = orig_active
                if was_mode == 'EDIT_MESH':
                    bpy.ops.object.mode_set(mode='EDIT')
            except Exception:
                pass

    item.prev_name = new_name

    # 강체 슬롯의 지정 본 목록에도 이름 변경을 반영합니다.
    scene_props = getattr(context.scene, "xxmi_custom_physics_props", None) if (context and getattr(context, "scene", None)) else None
    if scene_props is not None and hasattr(scene_props, "rigid_items"):
        from ..rigid.data import get_rigid_target_bones, set_rigid_target_bones
        for rit in scene_props.rigid_items:
            t_bones = get_rigid_target_bones(rit)
            if prev_name in t_bones:
                set_rigid_target_bones(rit, [new_name if n == prev_name else n for n in t_bones])


def get_bone_data(item):
    """BoneItem의 JSON 문자열 데이터를 딕셔너리로 파싱합니다."""
    if not item or not item.data_json:
        return {}
    try:
        return json.loads(item.data_json)
    except Exception:
        return {}


def set_bone_data(item, data):
    """BoneItem의 JSON 문자열 데이터를 갱신하고 정점 수를 동기화합니다."""
    if not item:
        return
    from .types import get_bone_plugin
    if get_bone_data(item) != data:
        get_bone_plugin(item.bone_type).update_registered_region(item, data)
    item.data_json = json.dumps(data)
    item.vert_count = sum(len(v) for v in data.values())


def physical_bone_items(props):
    from .types import get_bone_plugin
    return [part for slot in getattr(props, "bone_items", ())
            for part in get_bone_plugin(slot.bone_type).physical_items(slot)]


def get_bone_item(props, bname):
    """본 이름 또는 버텍스 그룹 이름에 해당하는 슬롯을 반환합니다."""
    if not props or not hasattr(props, "bone_items"):
        return None

    b_lower = bname.lower()
    for item in physical_bone_items(props):
        if item.name.lower() == b_lower:
            return item

    # XXMI_ 접두사가 붙어있는 경우 제거 후 검색
    if b_lower.startswith("xxmi_"):
        stripped = b_lower[5:]
        for item in physical_bone_items(props):
            if item.name.lower() == stripped:
                return item

    return None


def apply_bone_type_defaults(target, bone_type=None, chain_segments=None):
    """
    지정된 본 종류 플러그인(source/bone/types/)의 apply_defaults를 호출하여
    본 종류에 최적화된 가중치 및 물리 초기값을 적용합니다.
    """
    from .types import get_bone_plugin

    btype = bone_type or getattr(target, "bone_type", None) or 'MORPH'
    if chain_segments is not None and hasattr(target, "chain_segments"):
        try:
            target._suppress_plugin_update = True
            target.chain_segments = int(chain_segments)
        finally:
            target._suppress_plugin_update = False

    target.lock_registered_verts = True
    if (btype.startswith("HAIR_") and hasattr(target, "preserve_native_skinning")
            and not target.is_property_set("preserve_native_skinning")):
        target.preserve_native_skinning = False
    plugin = get_bone_plugin(btype)
    plugin.apply_defaults(target)


def get_bone_params(props, bname):
    """
    지정된 본의 개별 가중치 및 물리 파라미터를 dict로 반환합니다.
    공통 파라미터 외의 본 종류별 추가 파라미터는 BoneTypePlugin.extract_extra_params()에 위임합니다.
    """
    from .types import get_bone_plugin

    item = get_bone_item(props, bname)
    src = item if item else props
    btype = str(getattr(src, "bone_type", "MORPH"))
    plugin = get_bone_plugin(btype)

    base = {
        "name": getattr(item, "name", bname) if item else bname,
        "bone_type": btype,
        "radius_scale": float(getattr(src, "radius_scale", getattr(props, "radius_scale", 1.15))),
        "peak_weight": float(getattr(src, "peak_weight", getattr(props, "peak_weight", 0.40))),
        "falloff_power": float(getattr(src, "falloff_power", getattr(props, "falloff_power", 1.0))),
        "smooth_iterations": int(getattr(src, "smooth_iterations", getattr(props, "smooth_iterations", 2))),
        "lock_registered_verts": bool(getattr(src, "lock_registered_verts", getattr(props, "lock_registered_verts", True))),
        "strength": float(getattr(src, "strength", getattr(props, "strength", 1.0))),
        "vertical_strength": float(getattr(src, "vertical_strength", 1.0)),
        "lateral_strength": float(getattr(src, "lateral_strength", 1.0)),
        "directional_3d_inertia": bool(getattr(src, "directional_3d_inertia", True)),
        "root_anchor_mode": str(getattr(src, "root_anchor_mode", "AUTO")),
        "root_anchor_mesh": getattr(src, "root_anchor_mesh", None),
        "root_anchor_vertices": tuple(int(v) for v in getattr(src, "root_anchor_vertices", (-1, -1, -1))),
        "speed": float(getattr(src, "speed", getattr(props, "speed", 1.1))),
        "damping": float(getattr(src, "damping", getattr(props, "damping", 0.85))),
        "inertia": float(getattr(src, "inertia", getattr(props, "inertia", 1.2))),
        "idle_motion": float(getattr(src, "idle_motion", getattr(props, "idle_motion", 0.4))),
    }
    extra = plugin.extract_extra_params(src)
    if extra:
        base.update(extra)
    return base


def get_all_rigid_verts_by_obj(props):
    """등록된 모든 강체 슬롯에서 강체 정점 목록을 오브젝트별 set으로 수집합니다."""
    rigid_verts_by_obj = {}
    from ..rigid.data import get_rigid_data
    for r_item in props.rigid_items:
        r_dict = get_rigid_data(r_item)
        if not r_dict:
            continue
        for oname, r_vis in r_dict.items():
            rigid_verts_by_obj.setdefault(oname, set()).update(r_vis)
    return rigid_verts_by_obj


def subtract_rigid_from_bone_slot_data(item, rigid_verts_by_obj, keep_boundary=True):
    """
    물리 본 슬롯 item의 정점 목록에서 등록된 강체 정점들을 제외합니다.
    keep_boundary=True일 경우, 비-강체(물리 메인 표면) 정점과 엣지로 직접 연결되어 있거나
    공간상 맞닿아 있는 경계 접합 정점은 제외하지 않고 유지합니다.

    반환값: (subtracted_count, kept_boundary_count)
    """
    data = get_bone_data(item)
    if not data:
        return 0, 0

    new_data = {}
    subtracted_count = 0
    kept_boundary_count = 0

    for obj_name, v_indices in data.items():
        obj = bpy.data.objects.get(obj_name)
        if not obj or obj.type != 'MESH':
            new_data[obj_name] = v_indices
            continue

        rigid_set = rigid_verts_by_obj.get(obj_name, set())
        slot_set = set(v_indices)

        overlap = slot_set & rigid_set
        if not overlap:
            new_data[obj_name] = v_indices
            continue

        mesh = obj.data

        boundary_verts = set()
        if keep_boundary:
            # 1. 엣지 토폴로지 연결 검사: overlap 정점 중 비-강체 정점과 엣지로 연결된 정점 유지
            edge_neighbors = {v: [] for v in overlap}
            for e in mesh.edges:
                v1, v2 = e.vertices[0], e.vertices[1]
                if v1 in edge_neighbors:
                    edge_neighbors[v1].append(v2)
                if v2 in edge_neighbors:
                    edge_neighbors[v2].append(v1)

            for v, nbrs in edge_neighbors.items():
                if any(nbr not in rigid_set for nbr in nbrs):
                    boundary_verts.add(v)

            # 2. 메쉬가 분리되어 있어 엣지가 없는 경우를 위한 공간 근접성(KDTree) 보정
            non_rigid_slot = [v for v in slot_set if v not in rigid_set]
            if non_rigid_slot and (len(boundary_verts) < len(overlap)):
                wpos = world_vertex_positions(obj)
                kd = KDTree(len(non_rigid_slot))
                for idx, vi in enumerate(non_rigid_slot):
                    kd.insert(Vector(wpos[vi]), idx)
                kd.balance()

                for v in overlap:
                    if v not in boundary_verts:
                        pt = Vector(wpos[v])
                        hits = kd.find_range(pt, 0.0015)
                        if hits:
                            boundary_verts.add(v)

        # 최종 남길 정점: (slot_set - overlap) + boundary_verts
        to_remove = overlap - boundary_verts
        remaining = [v for v in v_indices if v not in to_remove]

        new_data[obj_name] = remaining
        subtracted_count += len(to_remove)
        kept_boundary_count += len(boundary_verts)

        # 오브젝트의 버텍스 그룹에서도 제거된 정점 제외
        vg_name = get_bone_vg_name(item.name)
        vg = obj.vertex_groups.get(vg_name)
        if vg and to_remove:
            vg.remove(list(to_remove))

    set_bone_data(item, new_data)
    return subtracted_count, kept_boundary_count


def ensure_default_bone_items(props):
    """
    props.bone_items가 비어있으면 기본 물리 본 슬롯 쌍을 생성합니다.
    """
    if not props or not hasattr(props, "bone_items"):
        return

    if len(props.bone_items) == 0:
        from ..core import get_all_bone_plugins
        plugins = get_all_bone_plugins()
        default_plugin = next((p for p in plugins if p.type_id == 'MORPH'), None) or (plugins[0] if plugins else None)
        default_type = default_plugin.type_id if default_plugin else 'MORPH'
        default_pfx = getattr(default_plugin, 'default_prefix', '물리 본') if default_plugin else '모핑 본'

        item_1 = props.bone_items.add()
        item_1.name = f"{default_pfx} 1"
        item_1.bone_type = default_type
        item_1.peak_weight = getattr(props, "peak_weight", 0.40)
        item_1.falloff_power = getattr(props, "falloff_power", 1.0)
        item_1.smooth_iterations = getattr(props, "smooth_iterations", 2)
        item_1.lock_registered_verts = getattr(props, "lock_registered_verts", True)
        item_1.strength = getattr(props, "strength", 1.0)
        item_1.speed = getattr(props, "speed", 1.1)
        item_1.damping = getattr(props, "damping", 0.85)
        item_1.inertia = getattr(props, "inertia", 1.2)
        item_1.idle_motion = getattr(props, "idle_motion", 0.4)

        item_2 = props.bone_items.add()
        item_2.name = f"{default_pfx} 2"
        item_2.bone_type = default_type
        item_2.peak_weight = getattr(props, "peak_weight", 0.40)
        item_2.falloff_power = getattr(props, "falloff_power", 1.0)
        item_2.smooth_iterations = getattr(props, "smooth_iterations", 2)
        item_2.lock_registered_verts = getattr(props, "lock_registered_verts", True)
        item_2.strength = getattr(props, "strength", 1.0)
        item_2.speed = getattr(props, "speed", 1.1)
        item_2.damping = getattr(props, "damping", 0.85)
        item_2.inertia = getattr(props, "inertia", 1.2)
        item_2.idle_motion = getattr(props, "idle_motion", 0.4)


ensure_default_breast_bone_items = ensure_default_bone_items

