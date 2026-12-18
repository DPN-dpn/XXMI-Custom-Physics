from ..bone.data import physical_bone_items
from .ini_parser import (
    _clean_injected_lines,
    _extract_res_name,
    _find_motion_insert_index,
)
from ..bone.data import get_bone_params


from .native_skinning import skinning_override_lines, skinning_resource_sections
from .shared_runtime import (
    ACTOR_MOTION_HLSL,
    CHAIN_FRAMES_HLSL,
    CHAIN_NODE_STATE_HLSL,
    CHAIN_SKINNING_HLSL,
    DEFORM_GROUPS,
    DEFORM_THREADS,
    MORPH_SWING_HLSL,
    ShaderConfig,
    actor_tracking_ini,
    available,
    chain_frames_resource,
    chain_motion_dispatch,
    enabled,
    morph_frames_resource,
    rest_positions,
    rounded_bone_configs,
    run_shader,
    shader_resources,
    toggle_key_section,
)

def _get_plugin_for_params(params):
    from ..core import get_bone_plugin
    btype_str = params.get("bone_type", "MORPH")
    return get_bone_plugin(btype_str)


def export_physics_motion_config_zzmi(export_dir, idx, root_vert_indices, props, head_track_info=None, body_colliders=None, rest_roots=None, rest_tips=None, vanilla_sensors=None, chain_counts=None):
    from ..core import get_all_bone_plugins

    active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
    if not active_bones:
        active_bones = ["Physics_Bone_0"]
    num_bones = len(active_bones)

    bone_configs = []
    for b_i, bn in enumerate(active_bones):
        params = get_bone_params(props, bn)
        if chain_counts and bn in chain_counts:
            params["chain_segments"] = chain_counts[bn]
        plugin = _get_plugin_for_params(params)
        btype_id = plugin.resolve_shader_type_id(params)
        rt_entry = root_vert_indices[b_i] if (root_vert_indices and b_i < len(root_vert_indices) and root_vert_indices[b_i] is not None) else 0
        sign_x = 1.0 if (b_i % 2 == 0) else -1.0
        if isinstance(rt_entry, (tuple, list)) and len(rt_entry) >= 2:
            rt = max(0, int(rt_entry[0]))
            aux = max(0, int(rt_entry[1]))
            if len(rt_entry) >= 3 and rt_entry[2] is not None:
                btype_id = int(rt_entry[2])
            if len(rt_entry) >= 4 and rt_entry[3] is not None:
                sign_x = 1.0 if float(rt_entry[3]) >= 0.0 else -1.0
        else:
            rt = max(0, int(rt_entry)) if rt_entry else 0
            aux = rt

        c_segs = max(1, min(8, int(params.get("chain_segments", 3))))
        cfg_dict = plugin.pack_shader_motion_config(params)
        bone_configs.append((
            rt, aux, btype_id, c_segs,
            cfg_dict["stiff_k"], cfg_dict["damp_c"], cfg_dict["inertia"], cfg_dict["idle"],
            cfg_dict["speed"], cfg_dict["whip"], cfg_dict["gravity"], sign_x, cfg_dict["head_cancel"]
        ))

    has_head_tracking = bool(head_track_info and head_track_info.get("has_head_tracking"))
    ht_l = int(head_track_info["head_track_l"]) if has_head_tracking else 0
    ht_r = int(head_track_info["head_track_r"]) if has_head_tracking else 0
    ht_f = int(head_track_info["head_track_f"]) if has_head_tracking else 0
    hr_l = head_track_info.get("head_rest_l", [0.1, 0.08, 1.5]) if has_head_tracking else [0.1, 0.08, 1.5]
    hr_r = head_track_info.get("head_rest_r", [-0.1, 0.08, 1.5]) if has_head_tracking else [-0.1, 0.08, 1.5]
    hr_f = head_track_info.get("head_rest_f", [0.0, -0.08, 1.5]) if has_head_tracking else [0.0, -0.08, 1.5]

    has_vs = bool(vanilla_sensors and vanilla_sensors.get("head_idx") is not None)
    vs_head  = int(vanilla_sensors["head_idx"]) if has_vs else 0
    vs_front = int(vanilla_sensors["front_idx"]) if has_vs else 0
    vs_back  = int(vanilla_sensors["back_idx"]) if has_vs else 0
    vs_left  = int(vanilla_sensors["left_idx"]) if has_vs else 0
    vs_right = int(vanilla_sensors["right_idx"]) if has_vs else 0

    vr_head  = vanilla_sensors.get("head_rest", [0.0, 0.0, 1.5]) if has_vs else [0.0, 0.0, 1.5]
    vr_front = vanilla_sensors.get("front_rest", [0.0, -0.1, 1.4]) if has_vs else [0.0, -0.1, 1.4]
    vr_back  = vanilla_sensors.get("back_rest", [0.0, 0.15, 1.2]) if has_vs else [0.0, 0.15, 1.2]
    vr_left  = vanilla_sensors.get("left_rest", [-0.15, 0.1, 1.4]) if has_vs else [-0.15, 0.1, 1.4]
    vr_right = vanilla_sensors.get("right_rest", [0.15, 0.1, 1.4]) if has_vs else [0.15, 0.1, 1.4]

    # [TODO v2.0 / Legacy Buffer Layout]
    # 아래 HEAD_TRACK_L/R/F, HEAD_REST_L/R/F, REST_HEAD/FRONT/BACK/LEFT/RIGHT (27 words)는
    # 현재 HLSL 셰이더에서 읽지 않는 구버전 헤더 필드입니다.
    # v1.4.x 주입 모드(.buf)의 바이트 오프셋 하위 호환을 위해 유지하며,
    # 향후 버퍼 레이아웃 메이저 개편 시 param_updater.py와 함께 일괄 제거할 수 있습니다.
    config = ShaderConfig(num_bones)
    for name, value in (
        ("HEAD_TRACK_L", ht_l), ("HEAD_TRACK_R", ht_r), ("HEAD_TRACK_F", ht_f),
        ("SENSOR_HEAD_IDX", vs_head), ("SENSOR_FRONT_IDX", vs_front),
        ("SENSOR_BACK_IDX", vs_back), ("SENSOR_LEFT_IDX", vs_left), ("SENSOR_RIGHT_IDX", vs_right),
    ):
        config.scalar(name, "uint", value)
    for name, value in (
        ("HEAD_REST_L", hr_l), ("HEAD_REST_R", hr_r), ("HEAD_REST_F", hr_f),
        ("REST_HEAD", vr_head), ("REST_FRONT", vr_front), ("REST_BACK", vr_back),
        ("REST_LEFT", vr_left), ("REST_RIGHT", vr_right),
    ):
        config.vector(name, tuple(round(component, 6) for component in value))
    roots, tips = rest_positions(num_bones, rest_roots, rest_tips)
    config.vectors("BONE_REST_ROOT", 3, roots)
    config.vectors("BONE_REST_TIP", 3, tips)
    config.configs(rounded_bone_configs(bone_configs))
    if export_dir is not None:
        return config.write(export_dir, f"CustomPhysicsMotionConfig_{idx}")

    plugins_by_id = {p.shader_type_id: p for p in get_all_bone_plugins()}
    plugin_motion_hlsl = "\n".join(
        p.get_shader_motion_hlsl() for p in plugins_by_id.values() if p.get_shader_motion_hlsl()
    )
    motion_dispatch_lines = []
    for tid, p in sorted(plugins_by_id.items()):
        if not p.shader_motion_call:
            continue
        kw = "if" if not motion_dispatch_lines else "else if"
        motion_dispatch_lines.append(f"                {kw} (cfg.bone_type == {tid}) {{\n                    {chain_motion_dispatch(p, p.shader_motion_call)}\n                }}")
    motion_dispatch_hlsl = " ".join(motion_dispatch_lines) if motion_dispatch_lines else "SimulateBust(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    world_chain_types = " || ".join(
        f"cfg.bone_type == {tid}" for tid, plugin in plugins_by_id.items()
        if plugin.shader_chain_motion_call
    ) or "false"

    hlsl_code = f"""// ============================================================================
// XXMI Custom Physics - Modular Bone Motion Pass (ZZMI / N-Bones)
// ============================================================================
struct Vertex {{
    float3 position;
    float3 normal;
    float4 tangent;
}};

StructuredBuffer<Vertex> LiveMesh : register(t50);
Texture1D<float4> IniParams : register(t120);
RWStructuredBuffer<float4> PhysState : register(u6);

{config.hlsl()}

{CHAIN_FRAMES_HLSL}
#define XXMI_WORLD_CHAIN_FOLLOW 1
#define XXMI_ZZMI_Z_UP 1
{CHAIN_NODE_STATE_HLSL}

{plugin_motion_hlsl}

{ACTOR_MOTION_HLSL}

float3 ObjectMotionVelocity(float3 root, float time) {{
    uint slot = NUM_BONES * 8 + 12;
    uint size, stride;
    PhysState.GetDimensions(size, stride);
    if (size < slot + 9) return 0;
    float4 sample = PhysState[slot];
    float age = time - sample.x;
    // Motion can run in a shadow pass before this frame's valid color pass.
    if (sample.z < 0.5 || age < 0 || age > 0.075 || sample.y < 0.002)
        return 0;
    float3 delta = root.x * PhysState[slot + 5].xyz + root.y * PhysState[slot + 6].xyz +
        root.z * PhysState[slot + 7].xyz + PhysState[slot + 8].xyz;
    // Ignore discontinuities independently from the skinned anchor velocity.
    return all(isfinite(delta)) && length(delta) < max(0.25, 25.0 * sample.y) ? delta / sample.y : 0;
}}

bool CurrentObjectFrame(float time) {{
    uint slot = NUM_BONES * 8 + 12;
    uint size, stride;
    PhysState.GetDimensions(size, stride);
    if (size < slot + 9) return false;
    float4 sample = PhysState[slot];
    return sample.w > 0.5 && abs(time - sample.x) <= 0.0001;
}}

float3 CurrentWorldTranslation(float time) {{
    uint slot = NUM_BONES * 8 + 12;
    float4 sample = PhysState[slot];
    if (sample.z < 0.5 || sample.y < 0.002) return 0;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < NUM_BONES * 8 + 24 || PhysState[NUM_BONES * 8 + 21].w < 0.5)
        return 0;
    // Deform runs before native skinning. Transform the measured movement
    // through the inverse of the live support pose so skinning restores its direction.
    return LiveToRestVector(PhysState[slot + 8].xyz / sample.y, time, NUM_BONES);
}}

[numthreads(1, 1, 1)]
void main() {{
    float time = IniParams.Load(int2(87, 0)).x;

    // 1. 실시간 속도 및 노면 요철/코너링 원심력 범용 역학 센서
    // 정지 상태에서는 완벽한 휴식을 유지하며, 주행 시 지면 덜컹거림(4~7Hz)과 회전 원심력을 추출
    float3 P_s_head  = LiveMesh[SENSOR_HEAD_IDX].position;
    float3 P_s_front = LiveMesh[SENSOR_FRONT_IDX].position;
    float3 P_s_back  = LiveMesh[SENSOR_BACK_IDX].position;
    float3 P_s_left  = LiveMesh[SENSOR_LEFT_IDX].position;
    float3 P_s_right = LiveMesh[SENSOR_RIGHT_IDX].position;
    float3 curr_sensor_pos = 0.50 * P_s_head + 0.30 * P_s_front + 0.20 * P_s_back;

    uint sensor_slot = NUM_BONES * 8;
    float4 s_track0 = PhysState[sensor_slot + 0]; // (prev_sensor_pos.xyz, prev_time)
    float4 s_track1 = PhysState[sensor_slot + 1]; // (filt_vel.xyz, prev_bounce)

    float3 prev_pos = s_track0.xyz;
    float prev_t = s_track0.w;
    float3 filt_vel = s_track1.xyz;
    float prev_bounce = s_track1.w;

    float s_dt = clamp(time - prev_t, 0.002, 0.04);
    float3 s_raw_vel = float3(0, 0, 0);

    if (prev_t < 1e-4 || abs(time - prev_t) > 0.20) {{
        prev_pos = curr_sensor_pos;
        filt_vel = float3(0, 0, 0);
        prev_bounce = 0.0;
    }} else {{
        float3 delta_p = curr_sensor_pos - prev_pos;
        if (length(delta_p) < 0.25) {{
            s_raw_vel = delta_p / s_dt;
        }}
        filt_vel = lerp(filt_vel, s_raw_vel, saturate(s_dt * 12.0));
    }}

    float s_speed = length(filt_vel);
    float vanilla_stimulus = saturate(s_speed * 0.40);
    // 관성/바람 방향: 캐릭터 이동 속도(filt_vel)의 반대 방향(-filt_vel)
    float3 vanilla_dir = (s_speed > 1e-3) ? (-filt_vel / s_speed) : float3(0.0, 1.0, 0.0);

    // [모듈 A] 1) 지면 덜컹거림/노면 요철 진동 (Road Bounce: 5~7Hz 공진)
    float z_jitter = (s_raw_vel.z - filt_vel.z);
    float bounce_wave = sin(time * 36.0) * (vanilla_stimulus * 0.035);
    float raw_bounce = clamp(z_jitter * 0.02 + bounce_wave, -0.06, 0.06);
    float road_bounce = lerp(prev_bounce, raw_bounce, saturate(s_dt * 18.0));

    // [모듈 A] 2) 코너링 횡방향 원심력 (Centrifugal Sway)
    float3 head_right_vec = P_s_right - P_s_left;
    float3 head_right = (length(head_right_vec) > 1e-4) ? normalize(head_right_vec) : float3(1.0, 0.0, 0.0);
    float lateral_vel = dot(filt_vel, head_right);
    float turn_rate = clamp(lateral_vel * 0.65, -1.0, 1.0);

    PhysState[sensor_slot + 0] = float4(curr_sensor_pos, time);
    PhysState[sensor_slot + 1] = float4(filt_vel, road_bounce);

    for (uint b = 0; b < NUM_BONES; b++) {{
        uint base_slot = b * 8;
        float4 s0 = PhysState[base_slot + 0];
        float4 s1 = PhysState[base_slot + 1];
        float4 s2 = PhysState[base_slot + 2];
        float4 s3 = PhysState[base_slot + 3];
        float4 s4 = PhysState[base_slot + 4];
        float4 s5 = PhysState[base_slot + 5];
        float4 s6 = PhysState[base_slot + 6];

        float3 prev_disp  = s0.xyz;
        float  wave_phase = s0.w;
        float3 spring_vel = s1.xyz;
        float  prev_time  = s1.w;
        float3 prev_root  = s2.xyz;
        float  init_flag  = s2.w;
        float3 tip_disp   = s3.xyz;
        float3 tip_vel    = s4.xyz;
        float3 d3         = s5.xyz;
        float3 v3         = s6.xyz;

        BoneConfig cfg = BONES(b);
        bool world_chain = HasChainNodeState(b) && ({world_chain_types})
            && ChainSegmentCount(b, NUM_BONES) > 0;
        // Shadow draws can reach Motion before Track sees this frame's valid transform.
        if (world_chain && !CurrentObjectFrame(time)) continue;
        float3 measured_translation = world_chain ? CurrentWorldTranslation(time) : 0;
        float3 p_root = LiveMesh[cfg.root_idx].position;
        float3 p_aux  = LiveMesh[cfg.aux_idx].position;
        float3 curr_root = 0.55 * p_root + 0.45 * p_aux;
        if (isnan(curr_root.x) || isinf(curr_root.x) || length(curr_root) < 1e-4) {{
            curr_root = prev_root;
        }}

        if (init_flag < 0.5) {{
            prev_disp  = float3(0, 0, 0);
            spring_vel = float3(0, 0, 0);
            tip_disp   = float3(0, 0, 0);
            tip_vel    = float3(0, 0, 0);
            d3         = float3(0, 0, 0);
            v3         = float3(0, 0, 0);
            wave_phase = (cfg.side_sign >= 0.0) ? 0.0 : 1.7;
            prev_root  = curr_root;
            prev_time  = time;
            init_flag  = 1.0;
        }} else {{
            float raw_dt = time - prev_time;
            // Resume from the last visible pose after a short rendering stall.
            // Drop the missed sample instead of treating it as motion or an initialization.
            if (world_chain && raw_dt > 0.15 && raw_dt <= 0.5) {{
                PhysState[base_slot + 1] = float4(spring_vel, time);
                PhysState[base_slot + 2] = float4(curr_root, init_flag);
                continue;
            }}
            if (abs(raw_dt) > 0.0005) {{
                float dt = clamp(raw_dt, 0.002, 0.04);
                float3 delta = StabilizeActorDelta(curr_root - prev_root, curr_root, time, raw_dt, NUM_BONES);
                bool chain_reset = (!world_chain && length(delta) > 0.15) || raw_dt < 0.0 || raw_dt > 0.15;
                if (chain_reset) {{
                    delta = float3(0, 0, 0);
                    spring_vel = float3(0, 0, 0);
                    tip_vel = float3(0, 0, 0);
                    v3 = float3(0, 0, 0);
                }}

                float3 raw_vel = (delta / dt) * 0.8;
                if (length(raw_vel) > 3.0) raw_vel = float3(0, 0, 0);
                float3 object_vel = ObjectMotionVelocity(curr_root, time) * 0.8;
                float3 chain_velocity = measured_translation;
                if (chain_reset) chain_velocity = 0;
                float3 chain_head_turn = chain_reset ? 0 : HeadTurnInRestFrame(time, NUM_BONES);
                raw_vel += object_vel * min(1.0, 1.0 / max(length(object_vel), 1e-5));
                float sub_dt = dt * 0.25;

                {motion_dispatch_hlsl}

                prev_root = curr_root;
                prev_time = time;
            }}
        }}

        if (!all(isfinite(prev_disp)) || !all(isfinite(spring_vel)) || length(prev_disp) > 2.0) {{
            prev_disp = float3(0, 0, 0);
            spring_vel = float3(0, 0, 0);
        }}
        if (!all(isfinite(tip_disp)) || !all(isfinite(tip_vel))) {{
            tip_disp = float3(0, 0, 0);
            tip_vel = float3(0, 0, 0);
        }}
        if (!all(isfinite(d3)) || !all(isfinite(v3))) {{
            d3 = float3(0, 0, 0);
            v3 = float3(0, 0, 0);
        }}
        if (!isfinite(wave_phase)) {{
            wave_phase = 0.0;
        }}
        if (!all(isfinite(prev_root))) {{
            prev_root = float3(0, 0, 0);
            init_flag = 0.0;
        }}

        PhysState[base_slot + 0] = float4(prev_disp, wave_phase);
        PhysState[base_slot + 1] = float4(spring_vel, prev_time);
        PhysState[base_slot + 2] = float4(prev_root, init_flag);
        PhysState[base_slot + 3] = float4(tip_disp, 0.0);
        PhysState[base_slot + 4] = float4(tip_vel, 0.0);
        PhysState[base_slot + 5] = float4(d3, 0.0);
        PhysState[base_slot + 6] = float4(v3, 0.0);
    }}
}}
"""
    return hlsl_code

def export_vertex_physics_config_zzmi(export_dir, idx, vertex_count, props, peak_weight=1.0, bone_types=None, rest_roots=None, has_body_colliders=False):
    from ..core import get_all_bone_plugins

    active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
    if not active_bones:
        active_bones = ["Physics_Bone_0"]
    num_bones = len(active_bones)

    bone_scales = []
    bone_peak_ws = []
    bone_param0s = []
    bone_type_ids = []
    max_str = 0.0
    max_disp_scale = 0.035
    for b_i, bn in enumerate(active_bones):
        params = get_bone_params(props, bn)
        plugin = _get_plugin_for_params(params)
        btype_id = plugin.resolve_shader_type_id(params)
        if bone_types and b_i < len(bone_types) and bone_types[b_i] is not None:
            btype_id = int(bone_types[b_i])
        bone_type_ids.append(btype_id)
        st = plugin.get_effective_strength(params)
        max_disp_scale = max(max_disp_scale, plugin.ingame_max_disp_scale)
        pw = max(0.05, float(params["peak_weight"]))
        p0 = plugin.pack_shader_vertex_params(params)
        bone_scales.append((1.0 / pw) * st)
        bone_peak_ws.append(pw)
        bone_param0s.append(tuple(round(value, 4) for value in p0))
        max_str = max(max_str, st)
    global_max_disp = max_disp_scale * max(0.1, max_str)
    config = ShaderConfig(num_bones)
    config.scalar("VERTEX_COUNT", "uint", vertex_count)
    config.scalar("GLOBAL_MAX_DISP", "float", round(global_max_disp, 4))
    config.array("BONE_SCALE", "float", [round(value, 4) for value in bone_scales])
    config.array("PEAK_WEIGHT", "float", [round(value, 4) for value in bone_peak_ws])
    config.vectors("BONE_PARAM0", 4, bone_param0s)
    config.array("BONE_TYPE", "uint", bone_type_ids)
    # [TODO v2.0 / Legacy Buffer Layout]
    # ZZMI Deform.hlsl은 BONE_REST_ROOT를 읽지 않으나, 기존 v1.4.x .buf 레이아웃 호환을 위해 유지합니다.
    roots, _ = rest_positions(num_bones, rest_roots, None, default_root=(0.0, 0.0, 0.0))
    config.vectors("BONE_REST_ROOT", 3, roots)
    if export_dir is not None:
        return config.write(export_dir, f"CustomPhysicsConfig_{idx}")

    plugins_by_id = {p.shader_type_id: p for p in get_all_bone_plugins()}
    plugin_vertex_hlsl = "\n".join(
        p.get_shader_vertex_hlsl() for p in plugins_by_id.values() if p.get_shader_vertex_hlsl()
    )
    vertex_dispatch_lines = []
    for tid, p in sorted(plugins_by_id.items()):
        if not p.shader_vertex_call or tid == 0:
            continue
        vertex_dispatch_lines.append(f"    if (bt == {tid}) return {p.shader_vertex_call};")
    vertex_dispatch_hlsl = "\n".join(vertex_dispatch_lines)
    default_vertex_call = plugins_by_id[0].shader_vertex_call if 0 in plugins_by_id else "ApplyDisp_Bust(b, w, v_pos)"

    hlsl_code = f"""// ============================================================================
// XXMI Custom Physics - Bone Displacement & Skinning Pass (ZZMI / N-Bones)
// ============================================================================
struct Vertex {{
    float3 position;
    float3 normal;
    float4 tangent;
}};

StructuredBuffer<Vertex> BaseMesh : register(t52);
StructuredBuffer<float> Weights : register(t53);
StructuredBuffer<float4> PhysState : register(t54);
RWStructuredBuffer<Vertex> Output : register(u5);

{config.hlsl()}

{CHAIN_FRAMES_HLSL}
#define XXMI_WORLD_CHAIN_FOLLOW 1
{CHAIN_NODE_STATE_HLSL}

{plugin_vertex_hlsl}

float3 ApplyBoneDisplacement(uint b, float w, float3 v_pos) {{
    uint bt = BONE_TYPE(b);
{vertex_dispatch_hlsl}
    return {default_vertex_call};
}}

{MORPH_SWING_HLSL}

{CHAIN_SKINNING_HLSL}

void DeformVertex(uint i) {{
    Vertex v = BaseMesh[i];
    uint weight_offset = i * (NUM_BONES + 1);
    bool rigid = Weights[weight_offset + NUM_BONES] >= 0.5;

    float3 total_disp = float3(0, 0, 0);
    float3 chain_disp = 0;
    float chain_weight = 0;
    float sum_w = 0.0;
    bool has_frames = HasMorphFrames(NUM_BONES);
    float4 morph_real = float4(0, 0, 0, 1);
    float4 morph_dual = 0;

    for (uint b = 0; b < NUM_BONES; b++) {{
        float w = Weights[weight_offset + b];
        if (w > 0.0001) {{
            uint chain_count = ChainSegmentCount(b, NUM_BONES);
            if (chain_count > 0 && !rigid) {{
                chain_disp += SkinAuthoredChain(b, chain_count, w, v.position);
                chain_weight += saturate(w / PEAK_WEIGHT(b));
            }} else if (chain_count > 0 && ChainNodesReady(b)) {{
                total_disp += RigidChainDisplacement(b, chain_count, w);
            }} else if (has_frames && MorphFrames[1 + b * 2].w > 1e-5) {{
                float3 morph_drive = ApplyBoneDisplacement(b, 1.0, v.position);
                BlendMorphSwing(b, w, morph_drive, morph_real, morph_dual);
                if (!rigid) {{
                    total_disp += MorphSquashOffset(b, w, morph_drive, v.position);
                }}
            }} else {{
                total_disp += ApplyBoneDisplacement(b, w, v.position);
            }}
            sum_w += w;
        }}
    }}

    if (sum_w > 0.0001) {{
        if (has_frames) ApplyMorphSwing(v, morph_real, morph_dual);
        float d_len = length(total_disp);
        if (d_len > GLOBAL_MAX_DISP && d_len > 1e-5) {{
            total_disp = (total_disp / d_len) * GLOBAL_MAX_DISP;
        }}

        float3 p_orig = v.position;
        float3 p_new = p_orig + total_disp + chain_disp / max(1.0, chain_weight);
        float3 final_disp = p_new - p_orig;
        v.position = p_new;

        if (!rigid) {{
            v.normal = normalize(v.normal + final_disp * 2.5);
        }}
        if (!all(isfinite(v.position)) || !all(isfinite(v.normal))) {{
            v = BaseMesh[i];
        }}
    }}

    Output[i] = v;
}}
[numthreads({DEFORM_THREADS}, 1, 1)]
void main(uint3 threadID : SV_DispatchThreadID) {{
    for (uint i = threadID.x; i < VERTEX_COUNT; i += {DEFORM_THREADS * DEFORM_GROUPS}) {{
        DeformVertex(i);
    }}
}}
"""
    return hlsl_code


def inject_physics_zzmi(ini_path, matched_buffers, props, master_idx=None, num_bones=1, custom_blend_map=None, *, has_morph_frames=False, has_chain_frames=False, skinning_bindings=None, body_collider_entries=None):
    with open(ini_path, 'r', encoding='utf-8') as f:
        raw_lines = f.readlines()

    clean_lines, _ = _clean_injected_lines(raw_lines)

    skinning_bindings = skinning_bindings or {}
    body_collider_entries = list(body_collider_entries or ())
    use_debug = bool(getattr(props, "debug_mode", False) or skinning_bindings)
    toggle_key = getattr(props, "debug_toggle_key", "h").strip() or "h"

    breast_entries = [e for e in matched_buffers if e[4]]
    if not breast_entries:
        return

    if master_idx is None:
        master_entry = max(breast_entries, key=lambda e: e[3])
        master_idx = master_entry[0]
    else:
        master_entry = next((e for e in breast_entries if e[0] == master_idx), max(breast_entries, key=lambda e: e[3]))
        master_idx = master_entry[0]
    master_buf_filename = master_entry[2]
    master_draw_sec = master_entry[8].lower()

    # blend lookup: res_name.lower() -> entry
    blend_res_map = {entry[1].lower(): entry for entry in breast_entries}

    out_lines = []
    current_sec = None
    motion_injected = False

    motion_insert_idx = _find_motion_insert_index(clean_lines, master_draw_sec)
    body_col_insert_map = {}
    active_body_cols = []
    seen_body_secs = {master_draw_sec}
    for b_idx, b_fname, b_draw_sec in body_collider_entries:
        b_sec_low = (b_draw_sec or "").lower()
        if not b_sec_low or b_sec_low in seen_body_secs:
            continue
        ins_idx = _find_motion_insert_index(clean_lines, b_sec_low)
        if ins_idx >= 0:
            body_col_insert_map[ins_idx] = (b_idx, b_fname, b_draw_sec)
            active_body_cols.append((b_idx, b_fname, b_draw_sec))
            seen_body_secs.add(b_sec_low)

    runtime_guard = available("ZZMI")
    physics_guard = f"{runtime_guard} && {enabled('ZZMI')}" if use_debug else runtime_guard
    has_constants_sec = False
    has_present_sec = False

    for line_no, line in enumerate(clean_lines):
        l_strip = line.strip()
        ll = l_strip.lower()

        if l_strip.startswith('[') and l_strip.endswith(']'):
            current_sec = l_strip[1:-1].strip()
            motion_injected = False
            out_lines.append(line)
            if use_debug:
                sec_low = current_sec.lower()
                if sec_low == "constants" and not has_constants_sec:
                    out_lines.append("; [XXMI-PHYSICS-MOTION-START]\n")
                    out_lines.append("global $xxmi_phys_active = 0\n")
                    out_lines.append("; [XXMI-PHYSICS-MOTION-END]\n")
                    has_constants_sec = True
                elif sec_low == "present" and not has_present_sec:
                    out_lines.append("; [XXMI-PHYSICS-MOTION-START]\n")
                    out_lines.append("post $xxmi_phys_active = 0\n")
                    out_lines.append("; [XXMI-PHYSICS-MOTION-END]\n")
                    has_present_sec = True
            continue

        replacement = skinning_override_lines(skinning_bindings, (current_sec or "").lower(), line, physics_guard)
        if replacement is not None:
            out_lines.extend(replacement)
            continue

        # Master Draw 섹션에서 토글 분기와 무관하게 항상 실행되는 지점에 단 하나의 통합 모션 추적 패스 주입
        if line_no == motion_insert_idx and not motion_injected:
            indent = line[:len(line) - len(line.lstrip())]
            out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-START]\n")
            if use_debug:
                out_lines.append(f"{indent}$xxmi_phys_active = 1\n")
            out_lines.append(f"{indent}if {physics_guard}\n")
            out_lines.append(f"{indent}    ResourceLiveMesh_{master_idx} = copy vb0\n")
            out_lines.append(f"{indent}    run = CommandListPhysicsMotion_{master_idx}\n")
            out_lines.append(f"{indent}endif\n")
            out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-END]\n")
            motion_injected = True

        # 분리 버퍼(Body/Head 등) 실시간 충돌체 추적 패스 주입
        if line_no in body_col_insert_map:
            b_idx, _, _ = body_col_insert_map[line_no]
            indent = line[:len(line) - len(line.lstrip())]
            out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-START]\n")
            out_lines.append(f"{indent}if {physics_guard}\n")
            out_lines.append(f"{indent}    ResourceLiveBody_{b_idx} = copy vb0\n")
            out_lines.append(f"{indent}    run = CommandListPhysicsBodyCol_{b_idx}\n")
            out_lines.append(f"{indent}endif\n")
            out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-END]\n")

        # 본 플러그인이 생성한 커스텀 Blend 버퍼(vb2)가 있는 경우 재매핑 교체
        if custom_blend_map and (ll.startswith("vb2 ") or ll.startswith("vb2=")) and "resourcecustomphysicsblend_" not in ll and "resourcecustomphysicshairblend_" not in ll:
            res_val = _extract_res_name(line.split("=", 1)[1])
            if custom_blend_map and res_val.lower() in custom_blend_map:
                c_res_name, _ = custom_blend_map[res_val.lower()]
                indent = line[:len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-START]\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-ORIG] {l_strip}\n")
                if use_debug:
                    out_lines.append(f"{indent}$xxmi_phys_active = 1\n")
                out_lines.append(f"{indent}if {physics_guard}\n")
                out_lines.append(f"{indent}    vb2 = {c_res_name}\n")
                out_lines.append(f"{indent}else\n")
                out_lines.append(f"{indent}    {l_strip}\n")
                out_lines.append(f"{indent}endif\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-END]\n")
                continue

        # Blend 섹션의 vb0 교체
        if (ll.startswith("vb0 ") or ll.startswith("vb0=")) and "resourcephysicsanimated_" not in ll:
            res_val = _extract_res_name(line.split("=", 1)[1])
            if res_val.lower() in blend_res_map:
                entry = blend_res_map[res_val.lower()]
                idx = entry[0]
                indent = line[:len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-START]\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-ORIG] {l_strip}\n")
                if use_debug:
                    out_lines.append(f"{indent}$xxmi_phys_active = 1\n")
                out_lines.append(f"{indent}if {physics_guard}\n")
                out_lines.append(f"{indent}    run = CommandListPhysics_{idx}\n")
                out_lines.append(f"{indent}    vb0 = ResourcePhysicsAnimated_{idx}\n")
                out_lines.append(f"{indent}else\n")
                out_lines.append(f"{indent}    {l_strip}\n")
                out_lines.append(f"{indent}endif\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-END]\n")
                continue

        out_lines.append(line)

    footer = "; [XXMI-PHYSICS-START]\n"
    if clean_lines and clean_lines[-1].strip():
        footer = "\n" + footer

    if custom_blend_map:
        for c_res_name, c_rel_file in custom_blend_map.values():
            footer += f"""[{c_res_name}]
type = Buffer
stride = 32
filename = {c_rel_file}

"""

    if use_debug:
        if not has_constants_sec:
            footer += "[Constants]\nglobal $xxmi_phys_active = 0\n\n"
        if not has_present_sec:
            footer += "[Present]\npost $xxmi_phys_active = 0\n\n"
        footer += toggle_key_section("ZZMI", toggle_key)

    # Master Motion Shader & Unified Physics State Buffer
    footer += f"""[CommandListPhysicsMotion_{master_idx}]
x87 = time
cs-t120 = IniParams
cs-t50 = ref ResourceLiveMesh_{master_idx}
cs-u6 = ResourcePhysicsState_{master_idx}
cs-t55 = ref ResourcePhysicsMotionConfig_{master_idx}
ResourcePhysicsSavedCB13 = ref cs-cb13
cs-cb13 = ref vs-cb1
{f"cs-t52 = ref ResourceCustomPhysicsExtracted_{master_idx}" if has_chain_frames else "cs-t52 = null"}
{actor_tracking_ini("ZZMI", master_idx)}
cs-t52 = null
cs-cb13 = ref ResourcePhysicsSavedCB13
ResourcePhysicsSavedCB13 = null
{f"cs-t58 = ref ResourcePhysicsChainFrames_{master_idx}" if has_chain_frames else "cs-t58 = null"}
{run_shader("ZZMI", "Motion")}
cs-t58 = null
cs-t55 = null
cs-u6 = null
cs-t50 = null

[ResourcePhysicsSavedCB13]

{shader_resources(f"ResourcePhysicsMotionConfig_{master_idx}", f"CustomPhysicsMotionConfig_{master_idx}")}{shader_resources(f"ResourcePhysicsTrack_{master_idx}", f"CustomPhysicsTrack_{master_idx}")}[ResourceLiveMesh_{master_idx}]
type = StructuredBuffer
stride = 40
filename = {master_buf_filename}

[ResourcePhysicsState_{master_idx}]
type = RWStructuredBuffer
stride = 16
filename = CustomPhysics\\CustomPhysicsState_{master_idx}.buf

"""


    # 각 메쉬별 변위 적용 쉐이더 (모든 메쉬가 Master PhysicsState를 함께 참조하여 100% 동기화)
    for entry in breast_entries:
        idx, res_name, buf_filename, v_count, has_breast = entry[:5]
        footer += f"""[CommandListPhysics_{idx}]
cs-t52 = ref ResourceCustomPhysicsExtracted_{idx}
cs-t53 = ref ResourcePhysicsMap_{idx}
cs-t54 = ref ResourcePhysicsState_{master_idx}
cs-u5 = copy ResourceCustomPhysicsExtracted_{idx}
ResourcePhysicsAnimated_{idx} = ref cs-u5
cs-t55 = ref ResourcePhysicsConfig_{idx}
{f"cs-t57 = ref ResourcePhysicsMorphFrames_{idx}" if has_morph_frames else "cs-t57 = null"}
{f"cs-t58 = ref ResourcePhysicsChainFrames_{idx}" if has_chain_frames else "cs-t58 = null"}
{run_shader("ZZMI", "Deform")}
cs-t58 = null
cs-t57 = null
cs-t55 = null
cs-u5 = null
cs-t52 = null
cs-t53 = null
cs-t54 = null

{shader_resources(f"ResourcePhysicsConfig_{idx}", f"CustomPhysicsConfig_{idx}")}{morph_frames_resource(idx) if has_morph_frames else ""}{chain_frames_resource(idx) if has_chain_frames else ""}[ResourcePhysicsAnimated_{idx}]

[ResourcePhysicsMap_{idx}]
type = StructuredBuffer
stride = 4
filename = CustomPhysics\\CustomPhysicsMap_{idx}.buf

[ResourceCustomPhysicsExtracted_{idx}]
type = StructuredBuffer
stride = 40
filename = {buf_filename}

"""

    for b_idx, b_fname, _ in active_body_cols:
        footer += f"""[CommandListPhysicsBodyCol_{b_idx}]
cs-t50 = ref ResourceLiveBody_{b_idx}
cs-t55 = ref ResourcePhysicsMotionConfig_{master_idx}
cs-t56 = ref ResourcePhysicsColTrack_{b_idx}
ResourcePhysicsSavedCB13 = ref cs-cb13
cs-cb13 = ref vs-cb1
cs-u6 = ResourcePhysicsState_{master_idx}
{run_shader("ZZMI", "Track")}
cs-cb13 = ref ResourcePhysicsSavedCB13
ResourcePhysicsSavedCB13 = null
cs-t56 = null
cs-t55 = null
cs-u6 = null
cs-t50 = null

{shader_resources(f"ResourcePhysicsColTrack_{b_idx}", f"CustomPhysicsColTrack_{b_idx}")}[ResourceLiveBody_{b_idx}]
type = StructuredBuffer
stride = 40
filename = {b_fname}

"""

    footer += skinning_resource_sections(skinning_bindings)
    footer += "; [XXMI-PHYSICS-END]\n"
    out_lines.append(footer)

    with open(ini_path, 'w', encoding='utf-8') as f:
        f.writelines(out_lines)
