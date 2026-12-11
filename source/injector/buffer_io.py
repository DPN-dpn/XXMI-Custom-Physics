import os
import json
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix


def _get_addon_version():
    try:
        import sys
        # 1. XXMI-Custom-Physics 네임스페이스 모듈에서 bl_info 확인
        for name, m in sys.modules.items():
            if "XXMI-Custom-Physics" in name or "xxmi_custom_physics" in name.lower():
                if hasattr(m, "bl_info") and isinstance(m.bl_info, dict) and "version" in m.bl_info:
                    return ".".join(map(str, m.bl_info["version"]))

        # 2. 루트 __init__.py 파일 직접 파싱
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        init_file = os.path.join(root_dir, "__init__.py")
        if os.path.exists(init_file):
            with open(init_file, 'r', encoding='utf-8') as f:
                content = f.read()
            import re
            m = re.search(r'"version"\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', content)
            if m:
                return f"{m.group(1)}.{m.group(2)}.{m.group(3)}"

        # 3. 상대 import 시도
        from ... import bl_info
        if "version" in bl_info:
            return ".".join(map(str, bl_info["version"]))
    except Exception:
        pass
    return "1.0.1"


def _read_buf_positions_np(buf_path, stride=40):
    """Position.buf (stride 40 또는 56)의 위치(xyz)만 (n, 3) float64 numpy 배열로 빠르게 읽습니다."""
    floats_per_vert = max(10, int(stride) // 4)
    data = np.fromfile(buf_path, dtype='<f4')
    n = len(data) // floats_per_vert
    return data[:n * floats_per_vert].reshape(n, floats_per_vert)[:, :3].astype(np.float64)


def _read_buf_positions_and_normals_np(buf_path, stride=40):
    """Position.buf (stride 40 또는 56)의 위치(xyz)와 법선(normal)을 각각 (n, 3) float64 numpy 배열로 읽습니다."""
    floats_per_vert = max(10, int(stride) // 4)
    data = np.fromfile(buf_path, dtype='<f4')
    n = len(data) // floats_per_vert
    reshaped = data[:n * floats_per_vert].reshape(n, floats_per_vert)
    pos = reshaped[:, :3].astype(np.float64)
    norm = reshaped[:, 3:6].astype(np.float64)
    return pos, norm


def _read_buf_positions(buf_path, stride=40):
    return [Vector(p) for p in _read_buf_positions_np(buf_path, stride=stride).tolist()]


def _find_best_transform_for_object(kd_buf, sample_obj, obj):
    """
    블렌더 오브젝트(로컬 좌표)의 가중치 정점 샘플이 Position.buf 정점들과 가장 잘 겹치는 변환 행렬을 추정합니다.
    """
    mw = obj.matrix_world
    rot_x_neg90 = Matrix.Rotation(math.radians(-90), 4, 'X')
    rot_x_pos90 = Matrix.Rotation(math.radians(90), 4, 'X')
    scale_100 = Matrix.Scale(100.0, 4)
    scale_001 = Matrix.Scale(0.01, 4)

    candidate_mats = [
        Matrix.Identity(4),
        mw,
        rot_x_neg90,
        rot_x_pos90,
        rot_x_neg90 @ mw,
        rot_x_pos90 @ mw,
    ]

    for s_mat in [scale_100, scale_001]:
        candidate_mats.append(s_mat)
        candidate_mats.append(s_mat @ mw)
        candidate_mats.append(rot_x_neg90 @ s_mat)
        candidate_mats.append(rot_x_pos90 @ s_mat)

    best_mat = None
    best_score = 999.0

    for mat in candidate_mats:
        dists = []
        for op in sample_obj:
            _, _, dist = kd_buf.find(mat @ op)
            dists.append(dist)

        dists.sort()
        p80_idx = max(0, int(len(dists) * 0.8) - 1)
        score = dists[p80_idx]
        if score < best_score:
            best_score = score
            best_mat = mat
            if score < 1e-4:
                break

    return best_mat, best_score


def _export_physics_state_buf(export_dir, idx, num_bones=1, track_object_frame=False, chain_nodes=False):
    out_path = os.path.join(export_dir, f"CustomPhysicsState_{idx}.buf")
    bones = max(1, num_bones)
    if chain_nodes:
        total_slots = bones * (8 + 17) + 24 + 3
        if track_object_frame:
            total_slots += 25 * bones + 14  # world state (25*N) + H_live/H_rest (2) + live colliders (12)
    else:
        total_slots = bones * 8 + (21 if track_object_frame else 16)
    with open(out_path, 'wb') as f:
        f.write(bytearray(total_slots * 16))


def _extract_body_colliders(buf_in_world, non_phys_mask, char_z_min, char_height, scene_body_pts=None, rest_head_f_world=None):
    """비물리 신체(머리·상체·골반·허벅지·어깨) 정점에서 실시간 추적용 8개 바디 캡슐 노드를 추출합니다.
    반환: list of (front_idx, back_idx, radius, offset_x, offset_y, offset_z) (8개)
    """
    if len(buf_in_world) == 0 or char_height < 1e-4:
        return None

    h_frac = (buf_in_world[:, 2] - char_z_min) / char_height
    x = buf_in_world[:, 0]
    y = buf_in_world[:, 1]

    has_scene_body = scene_body_pts is not None and len(scene_body_pts) > 0
    if has_scene_body:
        sb_h = (scene_body_pts[:, 2] - char_z_min) / char_height
        sb_x = scene_body_pts[:, 0]
        sb_y = scene_body_pts[:, 1]

    # (h_min, h_max, x_min, x_max, min_rad, margin)
    specs = [
        (0.87, 0.98, -0.12,  0.12, 0.085, 0.012),  # 0: Head
        (0.73, 0.82, -0.14,  0.14, 0.105, 0.020),  # 1: Upper Chest
        (0.62, 0.72, -0.12,  0.12, 0.095, 0.018),  # 2: Mid Torso
        (0.50, 0.60, -0.14,  0.14, 0.110, 0.020),  # 3: Pelvis
        (0.33, 0.46,  0.02,  0.18, 0.080, 0.015),  # 4: L Thigh
        (0.33, 0.46, -0.18, -0.02, 0.080, 0.015),  # 5: R Thigh
        (0.72, 0.83,  0.11,  0.26, 0.065, 0.015),  # 6: L Shoulder
        (0.72, 0.83, -0.26, -0.11, 0.065, 0.015),  # 7: R Shoulder
    ]

    nodes = []
    valid_count = 0
    for h_lo, h_hi, x_lo, x_hi, min_rad, margin in specs:
        idxs = np.array([], dtype=np.int64)
        if non_phys_mask.any():
            mask = non_phys_mask & (h_frac >= h_lo) & (h_frac <= h_hi) & (x >= x_lo) & (x <= x_hi)
            idxs = np.where(mask)[0]

        if len(idxs) >= 2:
            idx_f = int(idxs[y[idxs].argmin()])
            idx_b = int(idxs[y[idxs].argmax()])
            half_depth = 0.5 * float(np.linalg.norm(buf_in_world[idx_b] - buf_in_world[idx_f]))
            rad = max(min_rad, min(0.22, half_depth + margin))
            nodes.append((idx_f, idx_b, rad, 0.0, 0.0, 0.0))
            valid_count += 1
        elif has_scene_body and rest_head_f_world is not None:
            sb_mask = (sb_h >= h_lo) & (sb_h <= h_hi) & (sb_x >= x_lo) & (sb_x <= x_hi)
            sb_idxs = np.where(sb_mask)[0]
            if len(sb_idxs) >= 2:
                p_f = scene_body_pts[sb_idxs[sb_y[sb_idxs].argmin()]]
                p_b = scene_body_pts[sb_idxs[sb_y[sb_idxs].argmax()]]
                c_w = 0.5 * (p_f + p_b)
                half_depth = 0.5 * float(np.linalg.norm(p_b - p_f))
                rad = max(min_rad, min(0.22, half_depth + margin))
                off_w = c_w - rest_head_f_world
                nodes.append((0, 0, rad, float(off_w[0]), float(off_w[1]), float(off_w[2])))
                valid_count += 1
            else:
                nodes.append((0, 0, 0.0, 0.0, 0.0, 0.0))
        else:
            nodes.append((0, 0, 0.0, 0.0, 0.0, 0.0))

    return nodes if valid_count >= 2 else None


def build_physics_config(props):
    """Serialize the editable scene settings independently of the game payload."""
    rig = props.anchor_obj or bpy.data.objects.get("XXMI_Physics_Rig") or bpy.data.objects.get("XXMI_Breast_Rig")
    bones_dict = {}

    if rig and rig.type == 'ARMATURE':
        mw = rig.matrix_world
        data_bones = rig.data.bones
        for db in data_bones:
            bname = db.name
            head_w = mw @ db.head_local
            tail_w = mw @ db.tail_local
            radius = max(0.03, db.head_radius, db.envelope_distance / 1.4)
            bones_dict[bname] = {
                "head": [round(head_w.x, 6), round(head_w.y, 6), round(head_w.z, 6)],
                "tail": [round(tail_w.x, 6), round(tail_w.y, 6), round(tail_w.z, 6)],
                "radius": round(radius, 6),
            }

    bone_items_list = []
    if hasattr(props, "bone_items"):
        from ..bone.data import get_bone_data
        from ..core import get_bone_plugin
        for it in props.bone_items:
            plugin = get_bone_plugin(it.bone_type)
            entry = {
                "name": it.name,
                "bone_type": it.bone_type,
                "peak_weight": round(float(it.peak_weight), 4),
                "falloff_power": round(float(it.falloff_power), 4),
                "smooth_iterations": int(it.smooth_iterations),
                "lock_registered_verts": bool(it.lock_registered_verts),
                "strength": round(float(it.strength), 4),
                "speed": round(float(it.speed), 4),
                "damping": round(float(it.damping), 4),
                "inertia": round(float(it.inertia), 4),
                "idle_motion": round(float(it.idle_motion), 4),
                "vert_count": int(it.vert_count),
                "data": get_bone_data(it),
            }
            extra = plugin.serialize_item(it)
            if extra:
                entry.update(extra)
            if plugin.follows_authored_chain:
                entry["preserve_native_skinning"] = bool(it.preserve_native_skinning)
            if plugin.family_id and plugin.preset_id:
                entry[f"{plugin.family_id.lower()}_preset"] = plugin.preset_id
            bone_items_list.append(entry)

    rigid_items_list = []
    if hasattr(props, "rigid_items"):
        from ..rigid.data import get_rigid_data, get_rigid_target_bones
        for rit in props.rigid_items:
            rigid_items_list.append({
                "name": rit.name,
                "weight_scale": round(float(rit.weight_scale), 4),
                "follow_mode": str(getattr(rit, "follow_mode", "AUTO")),
                "target_bones": get_rigid_target_bones(rit),
                "vert_count": int(rit.vert_count),
                "data": get_rigid_data(rit),
            })

    cfg = {
        "version": _get_addon_version(),
        "target_game": getattr(props, "target_game", "ZZMI"),
        "strength": round(float(props.strength), 4),
        "speed": round(float(props.speed), 4),
        "damping": round(float(props.damping), 4),
        "inertia": round(float(props.inertia), 4),
        "idle_motion": round(float(props.idle_motion), 4),
        "falloff_power": round(float(props.falloff_power), 4),
        "enable_hair_body_collision": bool(getattr(props, "enable_hair_body_collision", True)),
        "debug_mode": bool(props.debug_mode),
        "debug_toggle_key": str(props.debug_toggle_key),
        "bones": bones_dict,
        "bone_items": bone_items_list,
        "rigid_items": rigid_items_list,
    }

    return cfg


def _export_physics_config_json(export_dir, props, context):
    out_path = os.path.join(export_dir, "XXMI_Physics_Config.json")
    try:
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(build_physics_config(props), f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"XXMI_Physics_Config.json 저장 실패: {e}")

