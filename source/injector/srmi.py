from ..bone.data import physical_bone_items
import os
from ..bone.data import get_bone_params
from .ini_parser import _clean_injected_lines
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


def export_vertex_physics_config_srmi(export_dir, idx, vertex_count, props, peak_weight=1.0, root_indices=None, rest_roots=None, rest_tips=None, chain_counts=None, vertex_stride=40):
    """
    SRMI 물리 설정을 저장하거나 런타임 모션 및 변형 셰이더를 생성합니다.
    """
    from ..core import get_bone_plugin, get_all_bone_plugins

    active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
    num_bones = max(1, len(active_bones))

    if root_indices is None or len(root_indices) == 0:
        root_indices = [0] * num_bones
    elif len(root_indices) < num_bones:
        root_indices = list(root_indices) + [root_indices[0]] * (num_bones - len(root_indices))

    bone_configs = []
    bone_scales = []
    bone_peak_ws = []
    bone_param0s = []
    bone_type_ids = []
    max_strength = 0.1
    max_disp_scale = 0.035

    for b_idx in range(num_bones):
        b_name = active_bones[b_idx] if b_idx < len(active_bones) else f"Bone_{b_idx}"
        params = get_bone_params(props, b_name)
        if chain_counts and b_name in chain_counts:
            params["chain_segments"] = chain_counts[b_name]
        btype_str = params.get("bone_type", "MORPH")
        plugin = get_bone_plugin(btype_str)
        btype_id = plugin.resolve_shader_type_id(params)
        rt_entry = root_indices[b_idx] if root_indices[b_idx] is not None else 0
        sign_x = 1.0 if (b_idx % 2 == 0) else -1.0
        if isinstance(rt_entry, (tuple, list)) and len(rt_entry) >= 2:
            root_v = max(0, int(rt_entry[0]))
            aux_v = max(0, int(rt_entry[1]))
            if len(rt_entry) >= 3 and rt_entry[2] is not None:
                btype_id = int(rt_entry[2])
            if len(rt_entry) >= 4 and rt_entry[3] is not None:
                sign_x = 1.0 if float(rt_entry[3]) >= 0.0 else -1.0
        else:
            root_v = max(0, int(rt_entry)) if rt_entry else 0
            aux_v = root_v

        peak_w = max(0.05, float(params["peak_weight"]))
        c_segs = max(1, min(8, int(params.get("chain_segments", 3))))
        cfg_dict = plugin.pack_shader_motion_config(params)
        strength = plugin.get_effective_strength(params)
        max_disp_scale = max(max_disp_scale, plugin.ingame_max_disp_scale)
        p0 = plugin.pack_shader_vertex_params(params)

        max_strength = max(max_strength, strength)
        bone_scales.append((1.0 / peak_w) * strength)
        bone_peak_ws.append(peak_w)
        bone_type_ids.append(btype_id)
        bone_param0s.append(tuple(round(value, 4) for value in p0))
        bone_configs.append((
            root_v, aux_v, btype_id, c_segs,
            cfg_dict["stiff_k"], cfg_dict["damp_c"], cfg_dict["inertia"], cfg_dict["idle"],
            cfg_dict["speed"], cfg_dict["whip"], cfg_dict["gravity"], sign_x, cfg_dict["head_cancel"]
        ))

    config = ShaderConfig(num_bones)
    config.scalar("VERTEX_COUNT", "uint", vertex_count)
    config.scalar("MAX_DISP", "float", round(max_disp_scale * max_strength, 4))
    config.array("BONE_SCALE", "float", [round(value, 4) for value in bone_scales])
    config.array("PEAK_WEIGHT", "float", [round(value, 4) for value in bone_peak_ws])
    config.array("BONE_TYPE", "uint", bone_type_ids)
    config.vectors("BONE_PARAM0", 4, bone_param0s)
    roots, tips = rest_positions(num_bones, rest_roots, rest_tips)
    config.vectors("BONE_REST_ROOT", 3, roots)
    config.vectors("BONE_REST_TIP", 3, tips)
    config.configs(rounded_bone_configs(bone_configs))
    if export_dir is not None:
        return config.write(export_dir, f"CustomPhysicsConfig_{idx}")

    plugins_by_id = {p.shader_type_id: p for p in get_all_bone_plugins()}
    plugin_motion_hlsl = "\n".join(p.get_shader_motion_hlsl() for p in plugins_by_id.values() if p.get_shader_motion_hlsl())
    plugin_vertex_hlsl = "\n".join(p.get_shader_vertex_hlsl() for p in plugins_by_id.values() if p.get_shader_vertex_hlsl())

    motion_dispatch_lines = []
    vertex_dispatch_lines = []
    for tid, p in sorted(plugins_by_id.items()):
        motion_call = p.srmi_motion_call or p.shader_motion_call
        if motion_call:
            kw = "if" if not motion_dispatch_lines else "else if"
            motion_dispatch_lines.append(f"                    {kw} (cfg.bone_type == {tid}) {{\n                        {chain_motion_dispatch(p, motion_call)}\n                    }}")
        if p.shader_vertex_call and tid != 0:
            vertex_dispatch_lines.append(f"    if (bt == {tid}) return {p.shader_vertex_call};")
    motion_dispatch_hlsl = " ".join(motion_dispatch_lines) if motion_dispatch_lines else "SimulateBust(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    vertex_dispatch_hlsl = "\n".join(vertex_dispatch_lines)
    default_vertex_call = plugins_by_id[0].shader_vertex_call if 0 in plugins_by_id else "ApplyDisp_Bust(b, w, v_pos)"

    stride_define = "#define XXMI_VERTEX_STRIDE_56 1\n" if vertex_stride == 56 else ""
    extra_vertex_field = "\n    float4 tangent1;" if vertex_stride == 56 else ""

    common_header = f"""// ============================================================================
// XXMI Custom Physics - SRMI Compute Shader (Modular Plugin Architecture)
#define XXMI_WORLD_CHAIN_FOLLOW 1
#define XXMI_SRMI_DRAW_FRAME 1
{stride_define}// ============================================================================
struct Vertex {{
    float3 position;
    float3 normal;
    float4 tangent;{extra_vertex_field}
}};
"""

    motion = f"""{common_header}
Texture1D<float4> IniParams : register(t120);
StructuredBuffer<Vertex> LiveMesh : register(t50);
RWStructuredBuffer<float4> PhysState : register(u6);

{config.hlsl()}

{CHAIN_FRAMES_HLSL}
{CHAIN_NODE_STATE_HLSL}

{plugin_motion_hlsl}

{ACTOR_MOTION_HLSL}

void UpdateMotion() {{
        float time = IniParams.Load(int2(87, 0)).x;

        for (uint b = 0; b < NUM_BONES; b++) {{
            uint base_idx = b * 8;
            float4 s0 = PhysState[base_idx + 0];
            float4 s1 = PhysState[base_idx + 1];
            float4 s2 = PhysState[base_idx + 2];
            float4 s3 = PhysState[base_idx + 3];
            float4 s4 = PhysState[base_idx + 4];
            float4 s5 = PhysState[base_idx + 5];
            float4 s6 = PhysState[base_idx + 6];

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
            float3 curr_root = 0.55 * LiveMesh[cfg.root_idx].position + 0.45 * LiveMesh[cfg.aux_idx].position;
            float root_len = length(curr_root);
            if (!(root_len > 1e-4 && root_len < 1000.0)) {{
                curr_root = prev_root;
            }}

            if (init_flag < 0.5) {{
                prev_disp  = float3(0.0, 0.0, 0.0);
                spring_vel = float3(0.0, 0.0, 0.0);
                tip_disp   = float3(0.0, 0.0, 0.0);
                tip_vel    = float3(0.0, 0.0, 0.0);
                d3         = float3(0.0, 0.0, 0.0);
                v3         = float3(0.0, 0.0, 0.0);
                wave_phase = (cfg.side_sign >= 0.0) ? 0.0 : 1.7;
                prev_root  = curr_root;
                prev_time  = time;
                init_flag  = 1.0;
            }} else {{
                float raw_dt = time - prev_time;
                if (abs(raw_dt) > 0.0005) {{
                    float dt = clamp(raw_dt, 0.002, 0.04);
                    float3 delta = StabilizeActorDelta(curr_root - prev_root, curr_root, time, raw_dt, NUM_BONES);

                    bool chain_reset = length(delta) > 0.25 || raw_dt < 0.0 || raw_dt > 0.15;
                    if (chain_reset) {{
                        delta = float3(0.0, 0.0, 0.0);
                        spring_vel = float3(0.0, 0.0, 0.0);
                        tip_vel = float3(0.0, 0.0, 0.0);
                        v3 = float3(0.0, 0.0, 0.0);
                    }}

                    float3 raw_vel = delta / dt;
                    float3 chain_input = raw_vel;
                    uint state_rows, state_stride;
                    PhysState.GetDimensions(state_rows, state_stride);
                    uint travel_slot = NUM_BONES * 8 + 12;
                    if (state_rows >= NUM_BONES * 25 + 27) {{
                        float4 travel = PhysState[travel_slot + 1];
                        if (travel.w > 0 && time >= travel.w && time - travel.w < 0.075)
                            chain_input += travel.xyz;
                    }}
                    float3 chain_velocity = chain_reset ? 0 : LiveToRestVector(chain_input, time, NUM_BONES);
                    float3 chain_head_turn = chain_reset ? 0 : HeadTurnInRestFrame(time, NUM_BONES);
                    float sub_dt = dt * 0.25;

{motion_dispatch_hlsl}

                    prev_root = curr_root;
                    prev_time = time;
                }}
            }}

            if (!all(isfinite(prev_disp)) || !all(isfinite(spring_vel)) || length(prev_disp) > 2.0) {{
                prev_disp = float3(0.0, 0.0, 0.0);
                spring_vel = float3(0.0, 0.0, 0.0);
            }}
            if (!all(isfinite(tip_disp)) || !all(isfinite(tip_vel))) {{
                tip_disp = float3(0.0, 0.0, 0.0);
                tip_vel = float3(0.0, 0.0, 0.0);
            }}
            if (!all(isfinite(d3)) || !all(isfinite(v3))) {{
                d3 = float3(0.0, 0.0, 0.0);
                v3 = float3(0.0, 0.0, 0.0);
            }}
            if (!isfinite(wave_phase)) {{
                wave_phase = 0.0;
            }}
            if (!all(isfinite(prev_root))) {{
                prev_root = float3(0.0, 0.0, 0.0);
                init_flag = 0.0;
            }}

            PhysState[base_idx + 0] = float4(prev_disp, wave_phase);
            PhysState[base_idx + 1] = float4(spring_vel, prev_time);
            PhysState[base_idx + 2] = float4(prev_root, init_flag);
            PhysState[base_idx + 3] = float4(tip_disp, 0.0);
            PhysState[base_idx + 4] = float4(tip_vel, 0.0);
            PhysState[base_idx + 5] = float4(d3, 0.0);
            PhysState[base_idx + 6] = float4(v3, 0.0);
        }}
}}

[numthreads(1, 1, 1)]
void main() {{
    UpdateMotion();
}}
"""

    deform = f"""{common_header}
StructuredBuffer<Vertex> BaseMesh : register(t52);
StructuredBuffer<float> Weights : register(t53);
RWStructuredBuffer<Vertex> Output : register(u5);
RWStructuredBuffer<float4> PhysState : register(u6);

{config.hlsl()}

{CHAIN_FRAMES_HLSL}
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

    float3 total_disp = float3(0.0, 0.0, 0.0);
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
        if (d_len > MAX_DISP && d_len > 1e-5) {{
            total_disp = (total_disp / d_len) * MAX_DISP;
        }}

        total_disp += chain_disp / max(1.0, chain_weight);
        v.position += total_disp;

        if (!rigid) {{
            v.normal = normalize(v.normal + total_disp * 2.5);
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
    return motion, deform


def inject_physics_srmi(ini_path, matched_buffers, props, master_idx=None, num_bones=1, *, has_morph_frames=False, has_chain_frames=False, skinning_bindings=None, body_collider_entries=None, buffer_strides=None):
    """
    SRMI .ini 파일에 커스텀 물리 셰이더 및 리소스 주입 (N-Bone 지원)
    """
    if not os.path.exists(ini_path):
        return

    with open(ini_path, 'r', encoding='utf-8', errors='ignore') as f:
        raw_lines = f.readlines()

    clean_lines, _ = _clean_injected_lines(raw_lines)
    skinning_bindings = skinning_bindings or {}
    toggle_key = getattr(props, "debug_toggle_key", "h").strip() or "h"

    breast_entries = [e for e in matched_buffers if e[4]]
    if not breast_entries:
        return

    if master_idx is None:
        master_entry = max(breast_entries, key=lambda e: e[3])
        master_idx = master_entry[0]
    else:
        master_entry = next((e for e in breast_entries if e[0] == master_idx), breast_entries[0])

    buffer_strides = buffer_strides or {}
    master_stride = int(buffer_strides.get(master_idx, 40))
    master_stage_suffix = "56" if master_stride == 56 else ""

    master_buf_filename = master_entry[2]
    master_draw_sec = master_entry[8].strip().lower()

    # blend_sec -> entry 매핑 (대소문자 무시)
    blend_sec_map = {}
    for entry in breast_entries:
        blend_sec_name = entry[7].strip().lower()
        if blend_sec_name:
            blend_sec_map[blend_sec_name] = entry

    body_col_sec_map = {}
    for b_idx, b_fname, b_draw_sec in (body_collider_entries or ()):
        b_sec_low = (b_draw_sec or "").strip().lower()
        if b_sec_low and b_sec_low != master_draw_sec and b_sec_low not in body_col_sec_map:
            body_col_sec_map[b_sec_low] = (b_idx, b_fname, b_draw_sec)
    injected_body_cols = []
    body_col_done = set()

    out_lines = []
    current_sec = None
    motion_injected = False
    has_constants_sec = False
    has_present_sec = False
    physics_guard = f"{available('SRMI')} && {enabled('SRMI')}"

    for line in clean_lines:
        l_strip = line.strip()
        ll = l_strip.lower()

        if l_strip.startswith('[') and l_strip.endswith(']'):
            current_sec = l_strip[1:-1].strip()
            motion_injected = False
            out_lines.append(line)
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

        # 1. Blend 섹션 (DRAW_TYPE == 8 내부의 Resource\\SRMI\\PositionBuffer 교체)
        if current_sec and current_sec.lower() in blend_sec_map:
            entry = blend_sec_map[current_sec.lower()]
            idx = entry[0]

            if ll.partition("=")[0].strip() == r"resource\srmi\positionbuffer":
                indent = line[:len(line) - len(line.lstrip())]

                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-START]\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-ORIG] {l_strip}\n")
                out_lines.append(f"{indent}$xxmi_phys_active = 1\n")
                out_lines.append(f"{indent}if {physics_guard}\n")
                out_lines.append(f"{indent}    run = CommandListPhysics_{idx}\n")
                out_lines.append(f"{indent}    Resource\\SRMI\\PositionBuffer = ref ResourcePhysicsAnimated_{idx}\n")
                out_lines.append(f"{indent}else\n")
                out_lines.append(f"{indent}    {l_strip}\n")
                out_lines.append(f"{indent}endif\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-VB-END]\n")
                continue

        # 2. DrawIndexed 섹션 (실시간 뼈대 애니메이션 관성 추적: LiveMesh = copy vb0)
        if current_sec and current_sec.lower() == master_draw_sec and not motion_injected:
            if ll.startswith("drawindexed") or ll.startswith("draw "):
                indent = line[:len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-START]\n")
                out_lines.append(f"{indent}$xxmi_phys_active = 1\n")
                out_lines.append(f"{indent}if {physics_guard}\n")
                out_lines.append(f"{indent}    ResourceLiveMesh_{master_idx} = copy vb0\n")
                if has_chain_frames:
                    out_lines.append(f"{indent}    x87 = time\n")
                    out_lines.append(f"{indent}    y87 = {num_bones}\n")
                    out_lines.append(f"{indent}    cs-u6 = ResourcePhysicsState_{master_idx}\n")
                    out_lines.append(f"{indent}    {run_shader('SRMI', 'Travel')}\n")
                    out_lines.append(f"{indent}    cs-u6 = null\n")
                out_lines.append(f"{indent}endif\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-END]\n")
                motion_injected = True

        # 2b. 분리 버퍼(Body/Head 등) 실시간 충돌체 추적 패스 주입
        if current_sec and current_sec.lower() in body_col_sec_map and current_sec.lower() not in body_col_done:
            if ll.startswith("drawindexed") or ll.startswith("draw "):
                b_idx, b_fname, b_draw_sec = body_col_sec_map[current_sec.lower()]
                indent = line[:len(line) - len(line.lstrip())]
                out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-START]\n")
                out_lines.append(f"{indent}if {physics_guard}\n")
                out_lines.append(f"{indent}    ResourceLiveBody_{b_idx} = copy vb0\n")
                out_lines.append(f"{indent}    run = CommandListPhysicsBodyCol_{b_idx}\n")
                out_lines.append(f"{indent}endif\n")
                out_lines.append(f"{indent}; [XXMI-PHYSICS-MOTION-END]\n")
                body_col_done.add(current_sec.lower())
                injected_body_cols.append((b_idx, b_fname, b_draw_sec))

        out_lines.append(line)

    footer = "; [XXMI-PHYSICS-START]\n"
    if clean_lines and clean_lines[-1].strip():
        footer = "\n" + footer

    if not has_constants_sec:
        footer += "[Constants]\nglobal $xxmi_phys_active = 0\n\n"
    if not has_present_sec:
        footer += "[Present]\npost $xxmi_phys_active = 0\n\n"
    footer += toggle_key_section("SRMI", toggle_key)
    footer += f"""{shader_resources(f"ResourcePhysicsTrack_{master_idx}", f"CustomPhysicsTrack_{master_idx}")}[ResourceLiveMesh_{master_idx}]
type = StructuredBuffer
stride = {master_stride}
filename = {master_buf_filename}

[ResourcePhysicsState_{master_idx}]
type = RWStructuredBuffer
stride = 16
filename = CustomPhysics/CustomPhysicsState_{master_idx}.buf

"""


    for entry in breast_entries:
        idx, res_name, buf_filename, v_count, has_breast = entry[:5]
        orig_cs_res = f"{res_name}CS"
        buf_stride = int(buffer_strides.get(idx, 40))
        deform_stage_suffix = "56" if buf_stride == 56 else ""

        if idx == master_idx:
            footer += f"""[CommandListPhysics_{idx}]
x87 = time
cs-t120 = IniParams
cs-t50 = ref ResourceLiveMesh_{master_idx}
cs-t52 = ref {orig_cs_res}
cs-t53 = ref ResourcePhysicsMap_{idx}
cs-u5 = ResourcePhysicsAnimated_{idx}
cs-u6 = ResourcePhysicsState_{master_idx}
cs-t55 = ref ResourcePhysicsConfig_{idx}
{actor_tracking_ini("SRMI", master_idx, stage=f"Track{master_stage_suffix}")}
{f"cs-t58 = ref ResourcePhysicsChainFrames_{idx}" if has_chain_frames else "cs-t58 = null"}
{run_shader("SRMI", f"Motion{master_stage_suffix}")}
{f"cs-t57 = ref ResourcePhysicsMorphFrames_{idx}" if has_morph_frames else "cs-t57 = null"}
{run_shader("SRMI", f"Deform{deform_stage_suffix}")}
cs-t58 = null
cs-t57 = null
cs-t55 = null
cs-u5 = null
cs-u6 = null
cs-t50 = null
cs-t52 = null
cs-t53 = null

"""
        else:
            # Non-master physics buffers only run Deform using the master buffer's updated PhysState
            # (prevents mismatched LiveMesh/RestMesh pairs in Track.hlsl).
            footer += f"""[CommandListPhysics_{idx}]
cs-t52 = ref {orig_cs_res}
cs-t53 = ref ResourcePhysicsMap_{idx}
cs-u5 = ResourcePhysicsAnimated_{idx}
cs-u6 = ResourcePhysicsState_{master_idx}
cs-t55 = ref ResourcePhysicsConfig_{idx}
{f"cs-t58 = ref ResourcePhysicsChainFrames_{idx}" if has_chain_frames else "cs-t58 = null"}
{f"cs-t57 = ref ResourcePhysicsMorphFrames_{idx}" if has_morph_frames else "cs-t57 = null"}
{run_shader("SRMI", f"Deform{deform_stage_suffix}")}
cs-t58 = null
cs-t57 = null
cs-t55 = null
cs-u5 = null
cs-u6 = null
cs-t52 = null
cs-t53 = null

"""
        footer += f"""{shader_resources(f"ResourcePhysicsConfig_{idx}", f"CustomPhysicsConfig_{idx}")}{morph_frames_resource(idx) if has_morph_frames else ""}{chain_frames_resource(idx) if has_chain_frames else ""}[ResourcePhysicsAnimated_{idx}]
type = RWStructuredBuffer
stride = {buf_stride}
filename = {buf_filename}

[ResourcePhysicsMap_{idx}]
type = StructuredBuffer
stride = 4
filename = CustomPhysics/CustomPhysicsMap_{idx}.buf

"""

    for b_idx, b_fname, _ in injected_body_cols:
        b_stride = int(buffer_strides.get(b_idx, 40))
        b_track_stage = "Track56" if b_stride == 56 else "Track"
        footer += f"""[CommandListPhysicsBodyCol_{b_idx}]
cs-t50 = ref ResourceLiveBody_{b_idx}
cs-t55 = ref ResourcePhysicsConfig_{master_idx}
cs-t56 = ref ResourcePhysicsColTrack_{b_idx}
cs-cb13 = ref vs-cb1
cs-u6 = ResourcePhysicsState_{master_idx}
{run_shader("SRMI", b_track_stage)}
cs-cb13 = null
cs-t56 = null
cs-t55 = null
cs-u6 = null
cs-t50 = null

{shader_resources(f"ResourcePhysicsColTrack_{b_idx}", f"CustomPhysicsColTrack_{b_idx}")}[ResourceLiveBody_{b_idx}]
type = StructuredBuffer
stride = {b_stride}
filename = {b_fname}

"""

    footer += skinning_resource_sections(skinning_bindings)
    footer += "; [XXMI-PHYSICS-END]\n"
    out_lines.append(footer)

    with open(ini_path, 'w', encoding='utf-8') as f:
        f.writelines(out_lines)
