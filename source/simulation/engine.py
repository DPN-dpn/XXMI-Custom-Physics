"""
XXMI Custom Physics - Real-Time Viewport Simulation Engine
본 종류별 플러그인(source/bone/types/<type>/)의 simulate_preview_step 및
apply_preview_vertex_displacement를 호출하여 뷰포트 실시간 프리뷰를 구동합니다.
"""

import bpy
import math
import numpy as np
from mathutils import Vector
from ..utils import (
    PREVIEW_SK_NAME,
    PREVIEW_BASIS_TAG,
)
from ..core import get_bone_plugin
from ..bone.data import get_bone_params
from ..bone.frames import swing_frame, to_game_axes
from ..core.root_rotation import deform_positions, swing_transform
from ..core.chain_skinning import deform_chain, pose_chain, pose_joint_chain
from .pose import restore_pose, update_pose

# 다중 오브젝트 프리뷰 런타임 캐시
_PREVIEW_CACHE = {
    "objects_data": [],  # list of dicts per animated mesh object
    "active_bones": [],
    "norm_factor": 1.0,
    "ode_state": {
        "bones": {},  # bname -> {"disp": Vector, "vel": Vector, "tip_disp": Vector, "tip_vel": Vector, "wave_phase": float}
        "prev_t": None,
    },
}


def _step_preview_ode(t, props, active_bones):
    """
    프리뷰용 합성 모션을 플러그인의 물리 적분기에 전달합니다.
    """
    state = _PREVIEW_CACHE["ode_state"]
    prev_t = state.get("prev_t")
    bones_state = state.setdefault("bones", {})

    if prev_t is None or t < prev_t or (t - prev_t) > 0.25:
        dt = 1.0 / 60.0
        bones_state.clear()
    else:
        raw_dt = t - prev_t
        if abs(raw_dt) <= 0.0005:
            return state["last_displacements"]
        dt = max(0.002, min(0.04, raw_dt))

    state["prev_t"] = t

    # 3.0초 주기의 인게임 표준 몸통 모션 시뮬레이션 (2.1초 연속 보행/회전 + 0.9초 정지 관성 여진 확인)
    cycle = t % 3.0
    if cycle < 2.1:
        ph = (cycle / 2.1) * math.pi * 4.0
        env = math.sin((cycle / 2.1) * math.pi)
        env_boost = 0.35 + 0.65 * env
        raw_vel = Vector((
            math.cos(ph) * 0.22 * env_boost,
            math.sin(ph) * 0.20 * env_boost,
            math.sin(ph * 2.0) * 0.24 * env_boost,
        ))
        yaw_rate = math.sin(ph) * 0.24 * env_boost
        roll_rate = math.cos(ph) * 0.14 * env_boost
    else:
        raw_vel = Vector((0.0, 0.0, 0.0))
        yaw_rate = 0.0
        roll_rate = 0.0

    anim_vel = raw_vel / (1.0 + raw_vel.length * 0.5)

    disps_out = {}
    sub_dt = dt * 0.25

    rig = getattr(props, "anchor_obj", None) or bpy.data.objects.get("XXMI_Physics_Rig") or bpy.data.objects.get("XXMI_Breast_Rig")
    rig_bones = rig.data.bones if (rig and rig.type == 'ARMATURE') else None
    rig_mw = rig.matrix_world if (rig and rig.type == 'ARMATURE') else None

    chains = _PREVIEW_CACHE.get("chains", {})
    from ..collider.data import preview_body_colliders
    body_capsules = preview_body_colliders(props)
    for idx, bn in enumerate(active_bones):
        params = get_bone_params(props, bn)
        btype = params.get("bone_type", "MORPH")
        speed = max(0.2, float(params["speed"]))
        damping = max(0.1, float(params["damping"]))
        inertia = max(0.0, float(params["inertia"]))
        idle = max(0.0, float(params["idle_motion"]))

        omega = 12.0 * speed
        stiff = omega * omega
        damp = 2.0 * omega * (damping * 0.55)

        side_sign = None
        rest_root = None
        rest_tip = None
        if rig_bones and bn in rig_bones:
            hw = rig_mw @ rig_bones[bn].head_local
            subs = sorted([sb for sb in rig_bones if sb.name.startswith(bn + ".")], key=lambda x: x.name)
            last_b = subs[-1] if subs else rig_bones[bn]
            tw = rig_mw @ last_b.tail_local
            rest_root = hw
            rest_tip = tw
            if abs(hw.x) > 0.005:
                side_sign = 1.0 if hw.x >= 0.0 else -1.0
        if bn in chains:
            _, rest = chains[bn]
            rest_root, rest_tip = Vector(rest[0]), Vector(rest[-1])
            params["chain_segments"] = len(rest) - 1
            params["authored_chain"] = rest
            params["hair_colliders"] = _PREVIEW_CACHE.get("hair_colliders", [])
            params["body_colliders"] = body_capsules
        params["rest_root"] = rest_root
        params["rest_tip"] = rest_tip
        if side_sign is None:
            b_low = bn.lower()
            is_right = (b_low.endswith(".r") or "_r" in b_low or "우" in b_low or "오" in b_low)
            is_left = (b_low.endswith(".l") or "_l" in b_low or "좌" in b_low or "왼" in b_low)
            if is_right:
                side_sign = -1.0
            elif is_left:
                side_sign = 1.0
            else:
                side_sign = -1.0 if (idx % 2 == 1) else 1.0

        init_phase = 0.0 if side_sign >= 0.0 else 1.7
        b_st = bones_state.setdefault(bn, {
            "disp": Vector((0.0, 0.0, 0.0)),
            "vel": Vector((0.0, 0.0, 0.0)),
            "tip_disp": Vector((0.0, 0.0, 0.0)),
            "tip_vel": Vector((0.0, 0.0, 0.0)),
            "wave_phase": init_phase,
        })
        if prev_t is None and b_st.get("wave_phase", 0.0) == 0.0 and side_sign < 0.0:
            b_st["wave_phase"] = init_phase

        plugin = get_bone_plugin(btype)
        preview_vel = raw_vel * 0.8 if plugin.preview_uses_shader_coordinates else anim_vel
        if plugin.shader_chain_motion_call and bn in chains:
            preview_vel = raw_vel * 2.5
        disps_out[bn] = plugin.simulate_preview_step(
            b_st, preview_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
            stiff, damp, inertia, idle, speed, params
        )

    # Skirt ring circumferential spread constraint across neighbouring sectors
    skirt_groups = {}
    for bn in active_bones:
        if bn not in chains:
            continue
        p = get_bone_params(props, bn)
        if p.get("bone_type") == "SKIRT" and p.get("skirt_limit_spread") and p.get("skirt_group_id"):
            skirt_groups.setdefault(p["skirt_group_id"], []).append((bn, p))
    for gid, members in skirt_groups.items():
        if len(members) < 2:
            continue
        layout_mode = members[0][1].get("skirt_layout", "RING")
        spread_ratio = max(0.0, float(members[0][1].get("skirt_ring_spread", 0.45)))
        pair_count = len(members) if layout_mode == "RING" else len(members) - 1
        for k in range(pair_count):
            bn_a = members[k][0]
            bn_b = members[(k + 1) % len(members)][0]
            st_a = bones_state.get(bn_a)
            st_b = bones_state.get(bn_b)
            if not st_a or not st_b or "chain_posed" not in st_a or "chain_posed" not in st_b:
                continue
            posed_a = st_a["chain_posed"]
            posed_b = st_b["chain_posed"]
            rest_a = np.asarray(chains[bn_a][1], dtype=np.float64)
            rest_b = np.asarray(chains[bn_b][1], dtype=np.float64)
            n_nodes = min(len(posed_a), len(posed_b), len(rest_a), len(rest_b))
            for ni in range(1, n_nodes):
                rest_d = float(np.linalg.norm(rest_b[ni] - rest_a[ni]))
                max_d = rest_d * (1.0 + spread_ratio)
                diff = posed_b[ni] - posed_a[ni]
                cur_d = float(np.linalg.norm(diff))
                if cur_d > max_d and cur_d > 1e-6:
                    corr = diff * (0.5 * (cur_d - max_d) / cur_d)
                    posed_a[ni] = posed_a[ni] + corr
                    posed_b[ni] = posed_b[ni] - corr

    state["last_displacements"] = disps_out
    return disps_out


def _rotated_preview_positions(obj, indices, base_coords, weights, transforms, squash_params=None, rigid_flags=None):
    local = np.asarray([base_coords[i] for i in indices], dtype=np.float64)
    to_world = np.asarray(obj.matrix_world)
    to_local = np.asarray(obj.matrix_world.inverted_safe())
    world = local @ to_world[:3, :3].T + to_world[:3, 3]
    weights_matrix = np.column_stack([
        [weights[name][i] for i in indices] if name in weights else np.zeros(len(indices))
        for name in transforms
    ])
    weights_matrix[weights_matrix <= 1e-4] = 0
    deformed = deform_positions(world, weights_matrix, list(transforms.values()))
    if squash_params:
        non_rigid = (
            np.asarray([0.0 if rigid_flags[i] else 1.0 for i in indices], dtype=np.float64)[:, None]
            if rigid_flags is not None else 1.0
        )
        squash = np.zeros_like(world)
        for col, name in enumerate(transforms):
            sp = squash_params.get(name)
            if sp is None:
                continue
            root_w, scale_delta = sp
            w_col = weights_matrix[:, col : col + 1]
            squash += (world - root_w) * scale_delta * w_col
        deformed = deformed + squash * non_rigid
    return deformed @ to_local[:3, :3].T + to_local[:3, 3]


def preview_frame_handler(scene, depsgraph=None):
    props = getattr(scene, "xxmi_custom_physics_props", None)
    if not props or not props.is_preview_running:
        return

    objects_data = _PREVIEW_CACHE.get("objects_data", [])
    active_bones = _PREVIEW_CACHE.get("active_bones", [])
    if not objects_data or not active_bones:
        return

    fps = scene.render.fps / max(scene.render.fps_base, 1e-4)
    t = scene.frame_current / max(fps, 24.0)

    disps_by_bone = _step_preview_ode(t, props, active_bones)
    bones_state = _PREVIEW_CACHE.get("ode_state", {}).get("bones", {})

    bone_meta = {}
    max_disp_scale = 0.035
    max_strength = 0.1
    for bn in active_bones:
        p = get_bone_params(props, bn)
        btype = p.get("bone_type", "MORPH")
        plugin = get_bone_plugin(btype)
        st = plugin.get_effective_strength(p)
        pw = max(0.05, float(p["peak_weight"]))
        max_strength = max(max_strength, max(0.1, st))
        if plugin.preview_uses_shader_coordinates:
            disp_scale = plugin.ingame_max_disp_scale
        else:
            disp_scale = plugin.preview_max_disp_scale
        max_disp_scale = max(max_disp_scale, disp_scale)
        bone_meta[bn] = {
            "plugin": plugin,
            "params": p,
            "is_chain": plugin.is_chain,
            "strength": st,
            "peak_w": pw,
            "scale": (1.0 / pw) * st,
            "b_st": bones_state.get(bn, {}),
        }

    max_disp = max_disp_scale * max_strength
    transforms = {}
    squash_params = {}
    for name, points in _PREVIEW_CACHE.get("morph_frames", {}).items():
        drive = np.asarray(disps_by_bone[name], dtype=np.float64) * bone_meta[name]["scale"]
        transforms[name] = swing_transform(swing_frame(points), drive)
        sz = 1.0 + max(-0.045, min(0.045, -float(drive[2]) * 1.4))
        sxy = 1.0 / math.sqrt(max(sz, 0.5))
        squash_params[name] = (
            np.asarray(points[0], dtype=np.float64),
            np.array([sxy - 1.0, sxy - 1.0, sz - 1.0], dtype=np.float64),
        )

    chains = _PREVIEW_CACHE.get("chains", {})
    chain_states = {}
    chain_poses = {}
    for name, (segments, rest) in chains.items():
        meta = bone_meta[name]
        posed = meta["b_st"].get("chain_posed")
        rotations = meta["b_st"].get("chain_rotations")
        angles = meta["b_st"].get("chain_angles")
        if posed is not None and rotations is not None:
            pass
        elif angles is not None:
            posed, rotations = pose_joint_chain(rest, angles * meta["strength"])
        else:
            lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
            fractions = np.cumsum(lengths) / lengths.sum()
            drives = np.zeros_like(rest)
            for i, u in enumerate(fractions, 1):
                drives[i] = meta["plugin"].apply_preview_vertex_displacement(
                    float(u), meta["b_st"], meta["params"],
                )
            if meta["plugin"].scale_authored_chain_drive:
                drives *= meta["strength"]
            posed, rotations = pose_chain(rest, drives)
        chain_states[name] = posed, rotations
        chain_poses.update(zip(segments, zip(posed, rotations)))

    pose_snapshot = _PREVIEW_CACHE.get("pose_snapshot")
    if pose_snapshot is not None:
        try:
            update_pose(pose_snapshot, transforms, False, chain_poses)
        except ReferenceError:
            restore_pose(_PREVIEW_CACHE.pop("pose_snapshot"))

    for odata in objects_data:
        obj_name = odata["obj_name"]
        if obj_name not in bpy.data.objects:
            continue

        obj = bpy.data.objects[obj_name]
        mesh = obj.data
        if not mesh.shape_keys or PREVIEW_SK_NAME not in mesh.shape_keys.key_blocks:
            continue

        sk = mesh.shape_keys.key_blocks[PREVIEW_SK_NAME]
        base_coords = odata["base_coords"]
        active_indices = odata["active_indices"]
        weights_by_bone = odata["weights_by_bone"]
        up_vec = odata["up_vec"]
        right_vec = odata["right_vec"]
        fwd_vec = odata["fwd_vec"]
        local_to_world = obj.matrix_world.to_3x3()
        world_to_local = local_to_world.inverted_safe()

        if len(sk.data) != len(base_coords):
            continue

        disp_vectors = {}
        for bn in active_bones:
            disp_local = disps_by_bone.get(bn)
            if disp_local is None:
                disp_local = Vector((0.0, 0.0, 0.0))
            if bone_meta[bn]["plugin"].preview_uses_shader_coordinates:
                disp_vectors[bn] = world_to_local @ disp_local
            else:
                disp_vectors[bn] = right_vec * disp_local.x + fwd_vec * disp_local.y + up_vec * disp_local.z

        chain_offset = None
        if odata["chain_bindings"]:
            chain_offset = np.zeros((len(base_coords), 3), dtype=np.float64)
            chain_weight = np.zeros(len(base_coords), dtype=np.float64)
            for name, (indices, points, binding, weights) in odata["chain_bindings"].items():
                posed, rotations = chain_states[name]
                normalized = np.clip(weights / bone_meta[name]["peak_w"], 0, 1)
                meta = bone_meta[name]
                rest = chains[name][1]
                lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
                transition = meta["plugin"].chain_root_transition(meta["params"], lengths)
                influence = normalized
                if transition > 0:
                    segment, t, _ = binding
                    arc = np.r_[0, np.cumsum(lengths)][segment] + t * lengths[segment]
                    root_blend = np.clip(arc / transition, 0, 1)
                    influence = normalized * root_blend ** 2 * (3 - 2 * root_blend)
                chain_offset[indices] += deform_chain(points, binding, posed, rotations, influence)
                chain_weight[indices] += normalized
            chain_offset /= np.maximum(1, chain_weight[:, None])
            chain_offset = chain_offset @ np.asarray(world_to_local).T

        rotated = _rotated_preview_positions(
            obj, active_indices, base_coords, weights_by_bone, transforms,
            squash_params=squash_params, rigid_flags=odata["rigid_flags"],
        ) if transforms and len(active_indices) else None
        for offset, i in enumerate(active_indices):
            base_co = Vector(rotated[offset]) if rotated is not None else base_coords[i]
            total_disp = Vector((0.0, 0.0, 0.0))
            for bn in active_bones:
                if bn in transforms or (bn in chains and not odata["rigid_flags"][i]):
                    continue
                w_arr = weights_by_bone.get(bn)
                if not w_arr:
                    continue
                w = w_arr[i]
                if w <= 1e-4:
                    continue
                meta = bone_meta[bn]
                if bn in chains:
                    strength = min(1.0, w / meta["peak_w"])
                    if "chain_angles" in meta["b_st"]:
                        posed, _ = chain_states[bn]
                        rest = chains[bn][1]
                        step = strength * (len(rest) - 1)
                        lower = min(int(step), len(rest) - 2)
                        fraction = step - lower
                        shift = posed - rest
                        drive = Vector(shift[lower] * (1 - fraction) + shift[lower + 1] * fraction)
                    else:
                        drive = meta["plugin"].apply_preview_vertex_displacement(strength, meta["b_st"], meta["params"])
                    total_disp += world_to_local @ drive
                elif meta["is_chain"]:
                    u_raw = min(1.0, w / meta["peak_w"])
                    total_disp += meta["plugin"].apply_preview_vertex_displacement(
                        u_raw,
                        meta["b_st"],
                        meta["params"],
                        right_vec=right_vec,
                        fwd_vec=fwd_vec,
                        up_vec=up_vec,
                    )
                else:
                    total_disp += disp_vectors[bn] * (w * meta["scale"])

            d_len = (local_to_world @ total_disp).length
            if d_len > max_disp and d_len > 1e-5:
                total_disp = (total_disp / d_len) * max_disp

            if chain_offset is not None:
                total_disp += Vector(chain_offset[i])
            sk.data[i].co = base_co + total_disp


def stop_physics_preview(context):
    """실행 중인 뷰포트 프리뷰를 중지하고 모든 대상 오브젝트의 쉐이프키를 완벽히 정리합니다."""
    if preview_frame_handler in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(preview_frame_handler)

    try:
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
    except Exception:
        pass

    objects_data = _PREVIEW_CACHE.get("objects_data", [])
    for odata in objects_data:
        obj_name = odata.get("obj_name")
        if obj_name and obj_name in bpy.data.objects:
            obj = bpy.data.objects[obj_name]
            if obj.type == 'MESH' and obj.data.shape_keys:
                kb = obj.data.shape_keys.key_blocks
                if PREVIEW_SK_NAME in kb:
                    obj.shape_key_remove(kb[PREVIEW_SK_NAME])
                if PREVIEW_BASIS_TAG in obj:
                    if len(kb) == 1 and kb[0].name == "Basis":
                        obj.shape_key_remove(kb[0])
                    del obj[PREVIEW_BASIS_TAG]

    pose_snapshot = _PREVIEW_CACHE.pop("pose_snapshot", None)
    if pose_snapshot is not None:
        try:
            restore_pose(pose_snapshot)
        except ReferenceError:
            pass
    _PREVIEW_CACHE["objects_data"] = []
    _PREVIEW_CACHE["active_bones"] = []
    _PREVIEW_CACHE.pop("morph_frames", None)
    _PREVIEW_CACHE.pop("chains", None)

    if hasattr(context, "scene") and hasattr(context.scene, "xxmi_custom_physics_props"):
        context.scene.xxmi_custom_physics_props.is_preview_running = False
