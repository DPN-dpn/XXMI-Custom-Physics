"""
XXMI Custom Physics - Hair Strand Bone Plugin ('HAIR_STRAND')
"""

import bpy
import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center
from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from .weighting import calculate_hair_chain_weights_vectorized
from .ode import simulate_strand_nodes, simulate_hair_ode, eval_hair_chain_vertex_disp
from .hlsl import SIMULATE_HAIR_STRAND_HLSL, APPLY_HAIR_STRAND_HLSL, SIMULATE_STRAND_NODES_HLSL
from .operators import OPERATOR_CLASSES as _STRAND_OPERATORS


@register_bone_plugin
class HairStrandBonePlugin(BoneTypePlugin):
    type_id = "HAIR_STRAND"
    label = "헤어 본"
    family_id = "HAIR"
    preset_id = "STRAND"
    preset_label = "갈래형"
    description = "포니테일, 트윈테일 등 독립된 갈래(가닥) 형태의 헤어에 다관절 체인 물리를 부여합니다"
    icon = "CURVE_PATH"
    short_tag = "갈래헤어"
    default_prefix = "헤어갈래"
    weight_box_title = "헤어 체인 가중치 설정"
    physics_box_title = "헤어 다관절 물리 파라미터"

    shader_type_id = 2
    follows_authored_chain = True
    scale_authored_chain_drive = True
    is_chain = True
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = False
    auto_split_lr_on_add = True
    boundary_taper_max_delta = 0.10
    boundary_taper_passes = 4
    ib_taper_max_diff = 0.14
    requires_head_tracking = True
    preview_max_disp_scale = 0.45
    ingame_max_disp_scale = 0.75
    shader_chain_motion_call = "SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset);"
    shader_motion_call = "SimulateHairStrand(cfg, raw_vel, time, sub_dt, b, vanilla_dir, vanilla_stimulus, road_bounce, turn_rate, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase);"
    srmi_motion_call = (
        "float root_speed = length(raw_vel);\n"
        "SimulateHairStrand(cfg, raw_vel, time, sub_dt, b, -raw_vel / max(root_speed, 1e-3), "
        "saturate(root_speed * 0.40), 0.0, 0.0, prev_disp, spring_vel, "
        "tip_disp, tip_vel, d3, v3, wave_phase);"
    )
    shader_vertex_call = "ApplyDisp_HairStrand(b, w, v_pos)"

    @classmethod
    def format_list_tag(cls, item) -> str:
        segs = getattr(item, "chain_segments", 3)
        return f"{cls.short_tag}({segs}마디)"

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "peak_weight", text="끝단 가중치 강도")
        layout.prop(target, "smooth_iterations", text="가닥 경계 부드러움")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        layout.prop(target, "chain_segments", text="마디(관절) 수")
        layout.separator()
        layout.prop(target, "hair_swing", text="스윙 진폭")
        layout.prop(target, "hair_tension", text="형태 복원 텐션")
        layout.prop(target, "hair_drag", text="공기 저항 (감쇠)")
        layout.prop(target, "hair_inertia", text="고개·이동 관성")
        layout.prop(target, "gravity_factor", text="중력 (무게감)")
        layout.prop(target, "hair_wind", text="바람 살랑임")
        layout.prop(target, "hair_root_pin")

    @classmethod
    def get_operator_classes(cls) -> list:
        return list(_STRAND_OPERATORS)

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        return {
            "hair_root_pin": bpy.props.FloatProperty(
                name="뿌리 굽힘 전환",
                description="작게 설정하면 뿌리 바로 다음부터 변형이 빠르게 살아납니다. 크게 설정하면 첫 마디에서 서서히 커집니다.",
                default=0.08, min=0.0, max=0.65, step=1, precision=2,
            ),
            "hair_swing": bpy.props.FloatProperty(
                name="스윙 진폭",
                description="뿌리와 각 마디가 최대로 휘어질 수 있는 허용 범위 배율입니다 (0.0이면 고정)",
                default=1.00, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_whip": bpy.props.FloatProperty(
                name="끝단 채찍 휘어짐",
                description="레거시 호환용 파라미터",
                default=0.90, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_wave": bpy.props.FloatProperty(
                name="S자 웨이브 파동",
                description="레거시 호환용 파라미터",
                default=0.65, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_tension": bpy.props.FloatProperty(
                name="형태 복원 텐션",
                description="원래 머리카락 실루엣으로 되돌아오는 탄성 강도입니다 (높을수록 단단히 유지)",
                default=1.15, min=0.2, max=4.0, step=5, precision=2,
            ),
            "hair_drag": bpy.props.FloatProperty(
                name="공기 저항 (감쇠)",
                description="출렁임이 가라앉는 속도와 하강 시 부유감입니다 (높을수록 차분하게 안정)",
                default=0.62, min=0.1, max=2.5, step=5, precision=2,
            ),
            "hair_inertia": bpy.props.FloatProperty(
                name="고개·이동 관성",
                description="달리기·급정지·급턴 시 이동 관성과 바람에 밀리는 세기입니다",
                default=1.05, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_wind": bpy.props.FloatProperty(
                name="바람 살랑임",
                description="정지 시 미풍과 이동 시 잔펄럭임 세기입니다 (0.0이면 무풍 순수 관성·중력)",
                default=0.35, min=0.0, max=2.5, step=5, precision=2,
            ),
            "hair_head_cancel": bpy.props.FloatProperty(
                name="고개 회전 상쇄",
                description="고개 회전에 따른 보조 상쇄 계수입니다",
                default=0.0, min=0.0, max=1.0, step=5, precision=2,
            ),
        }

    @classmethod
    def serialize_item(cls, item) -> dict:
        return {
            "chain_segments": int(getattr(item, "chain_segments", 3)),
            "hair_root_pin": round(float(getattr(item, "hair_root_pin", 0.08)), 4),
            "stiffness": round(float(getattr(item, "stiffness", 0.45)), 4),
            "hair_swing": round(float(getattr(item, "hair_swing", 1.00)), 4),
            "hair_whip": round(float(getattr(item, "hair_whip", 0.90)), 4),
            "hair_wave": round(float(getattr(item, "hair_wave", 0.65)), 4),
            "hair_tension": round(float(getattr(item, "hair_tension", 1.15)), 4),
            "hair_drag": round(float(getattr(item, "hair_drag", 0.62)), 4),
            "hair_inertia": round(float(getattr(item, "hair_inertia", 1.05)), 4),
            "hair_wind": round(float(getattr(item, "hair_wind", 0.35)), 4),
            "gravity_factor": round(float(getattr(item, "gravity_factor", 0.35)), 4),
        }

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        item.chain_segments = int(data.get("chain_segments", 3))
        item.hair_root_pin = float(data.get("hair_root_pin", getattr(item, "hair_root_pin", 0.08)))
        item.stiffness = float(data.get("stiffness", 0.45))
        item.hair_swing = float(data.get("hair_swing", data.get("strength", 1.00)))
        item.hair_whip = float(data.get("hair_whip", 0.90))
        item.hair_wave = float(data.get("hair_wave", 0.65))
        item.hair_tension = float(data.get("hair_tension", data.get("speed", 1.15)))
        item.hair_drag = float(data.get("hair_drag", data.get("damping", 0.62)))
        item.hair_inertia = float(data.get("hair_inertia", data.get("inertia", 1.05)))
        item.hair_wind = float(data.get("hair_wind", data.get("idle_motion", 0.35)))
        item.gravity_factor = float(data.get("gravity_factor", 0.35))

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        return {
            "chain_segments": int(getattr(source, "chain_segments", 3)),
            "hair_root_pin": float(getattr(source, "hair_root_pin", 0.08)),
            "stiffness": float(getattr(source, "stiffness", 0.45)),
            "hair_swing": float(getattr(source, "hair_swing", getattr(source, "strength", 0.90))),
            "hair_whip": float(getattr(source, "hair_whip", 0.90)),
            "hair_wave": float(getattr(source, "hair_wave", 0.65)),
            "hair_tension": float(getattr(source, "hair_tension", getattr(source, "speed", 1.15))),
            "hair_drag": float(getattr(source, "hair_drag", getattr(source, "damping", 0.62))),
            "hair_inertia": float(getattr(source, "hair_inertia", getattr(source, "inertia", 1.05))),
            "hair_wind": float(getattr(source, "hair_wind", getattr(source, "idle_motion", 0.35))),
            "gravity_factor": float(getattr(source, "gravity_factor", 0.35)),
        }

    @classmethod
    def copy_params(cls, src, dst) -> None:
        super().copy_params(src, dst)
        dst.hair_root_pin = src.hair_root_pin
        dst.stiffness = src.stiffness
        dst.hair_swing = src.hair_swing
        dst.hair_whip = src.hair_whip
        dst.hair_wave = src.hair_wave
        dst.hair_tension = src.hair_tension
        dst.hair_drag = src.hair_drag
        dst.gravity_factor = src.gravity_factor
        dst.hair_inertia = src.hair_inertia
        dst.hair_wind = src.hair_wind

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        return max(0.0, float(params.get("hair_swing", params.get("strength", 1.0))))

    @classmethod
    def chain_root_transition(cls, params, segment_lengths):
        length = sum(segment_lengths) * float(params.get("hair_root_pin", 0.08))
        return max(1e-5, min(length, float(segment_lengths[0]) * 0.40))

    @classmethod
    def draw_creation_buttons(cls, layout, props) -> None:
        box_hnew = layout.box()
        box_hnew.use_property_split = True
        box_hnew.use_property_decorate = False
        box_hnew.prop(props, "chain_segments", text="마디(관절) 수")
        col_hbtns = box_hnew.column(align=True)
        col_hbtns.operator(
            "object.xxmi_bone_item_add_split_lr",
            text="선택 영역을 좌/우 2갈래로 분할 추가",
            icon='MOD_MIRROR',
        )
        col_hbtns.operator(
            "object.xxmi_bone_item_add_hair_islands",
            text="연결된 갈래별로 자동 분리해 추가",
            icon='STRANDS',
        )

    @classmethod
    def apply_defaults(cls, target) -> None:
        segs = max(1, min(8, int(getattr(target, "chain_segments", 3))))
        t = (segs - 1) / 7.0

        if hasattr(target, "hair_root_pin"):
            target.hair_root_pin = round(0.08 - 0.02 * t, 2)
        target.stiffness = round(0.45 - 0.15 * t, 2)
        target.peak_weight = round(0.70 + 0.18 * t, 2)
        target.falloff_power = round(1.00 - 0.18 * t, 2)
        target.smooth_iterations = 3 if segs < 4 else 4

        if hasattr(target, "hair_swing"):
            target.hair_swing = round(0.90 + 0.25 * t, 2)
            target.hair_whip = round(0.90 + 0.35 * t, 2)
            target.hair_wave = round(0.65 + 0.35 * t, 2)
            target.hair_tension = round(1.15 - 0.20 * t, 2)
            target.hair_drag = round(0.62 + 0.10 * t, 2)
            target.hair_inertia = round(1.05 + 0.25 * t, 2)
            target.hair_wind = round(0.35 + 0.18 * t, 2)
            if hasattr(target, "hair_head_cancel"):
                target.hair_head_cancel = 0.0

        target.gravity_factor = 0.35
        target.strength = round(0.90 + 0.25 * t, 2)
        target.speed = round(1.15 - 0.20 * t, 2)
        target.damping = round(0.62 + 0.10 * t, 2)
        target.inertia = round(1.05 + 0.25 * t, 2)
        target.idle_motion = round(0.35 + 0.18 * t, 2)

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        center, bmin, bmax = compute_density_invariant_geometric_center(pts)
        depth = max(0.04, bmax.y - bmin.y)
        span_x = max(0.04, bmax.x - bmin.x)

        btype = getattr(item, "bone_type", cls.type_id)
        n_segs = max(1, min(8, int(getattr(item, "chain_segments", 3))))

        pts_np = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in pts], dtype=np.float64)
        z_vals = pts_np[:, 2]
        z_top = float(z_vals.max())
        z_bot = float(z_vals.min())
        z_span = max(1e-5, z_top - z_bot)
        t_proj = (z_top - z_vals) / z_span

        spine_pts = []
        win_half = max(0.10, 0.60 / max(1, n_segs))
        for si in range(n_segs + 1):
            f = si / max(1, n_segs)
            if si == 0:
                mask = t_proj <= min(0.20, win_half)
            elif si == n_segs:
                mask = t_proj >= max(0.80, 1.0 - win_half)
            else:
                mask = (t_proj >= f - win_half) & (t_proj <= f + win_half)

            if not np.any(mask):
                idx_near = int(np.argmin(np.abs(t_proj - f)))
                pt_slice = pts_np[idx_near].copy()
            else:
                sub_pts = pts_np[mask]
                pt_slice = 0.5 * (sub_pts.min(axis=0) + sub_pts.max(axis=0))
                pt_slice[2] = float(bmax.z - f * (bmax.z - bmin.z))

            spine_pts.append(Vector((float(pt_slice[0]), float(pt_slice[1]), float(pt_slice[2]))))

        for si in range(1, len(spine_pts)):
            seg_v = spine_pts[si] - spine_pts[si - 1]
            if seg_v.length < 0.015:
                spine_pts[si] = spine_pts[si - 1] + Vector((0.0, 0.0, -0.02))

        base_radius = max(0.025, min(span_x, depth) * 0.65, max(span_x, depth) * 0.45)

        prefix_dot = f"{item.name}."
        for old_eb in list(ebones):
            if old_eb.name.startswith(prefix_dot):
                suffix = old_eb.name[len(prefix_dot):]
                if suffix.isdigit() and int(suffix) >= n_segs:
                    ebones.remove(old_eb)

        prev_bone = None
        for si in range(n_segs):
            s_name = item.name if si == 0 else f"{item.name}.{si:03d}"
            eb = ebones.get(s_name) or ebones.new(s_name)
            eb.head = spine_pts[si]
            eb.tail = spine_pts[si + 1]
            taper = 1.0 - 0.35 * (si / max(1, n_segs))
            seg_base = base_radius * taper
            seg_radius = seg_base * r_scale
            eb["xxmi_base_radius"] = float(seg_base)
            eb.head_radius = seg_radius
            eb.tail_radius = seg_radius * 0.80
            eb.envelope_distance = seg_radius * 1.05
            eb["xxmi_bone_type"] = btype
            if prev_bone:
                eb.parent = prev_bone
                eb.use_connect = True
            else:
                eb.parent = None
                eb.use_connect = False
            prev_bone = eb

        return item.name

    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        chain_pts = bentry.get("chain_pts") or [bentry["head"], bentry["tail"]]
        eff_radius = max(0.02, float(bentry["radius"]))
        return calculate_hair_chain_weights_vectorized(
            world_pts,
            chain_pts,
            eff_radius,
            falloff_p=b_params["falloff_power"],
            peak_w=b_params["peak_weight"],
            lock_registered=bool(b_params.get("lock_registered_verts", True)),
        )

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        if "authored_chain" in params:
            return simulate_strand_nodes(
                b_st, params["authored_chain"], anim_vel, t, sub_dt * 4,
                cls.pack_shader_motion_config(params),
                head_turn=Vector((roll_rate, 0, yaw_rate)) * (sub_dt * 4),
                colliders=params.get("hair_colliders"),
                capsules=params.get("body_colliders"),
            )
        return simulate_hair_ode(
            b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
            stiff, damp, inertia, idle, speed,
            hair_part="BACK",
            chain_segments=params.get("chain_segments", 3),
            stiffness=params.get("stiffness", 0.35),
            hair_tension=params.get("hair_tension", speed),
            hair_drag=params.get("hair_drag", params.get("damping", damp)),
            hair_inertia=params.get("hair_inertia", inertia),
            hair_wind=params.get("hair_wind", idle),
            hair_whip=params.get("hair_whip", 0.90),
            gravity_factor=params.get("gravity_factor", 0.0),
            rest_root=params.get("rest_root", None),
            rest_tip=params.get("rest_tip", None),
        )

    @classmethod
    def apply_preview_vertex_displacement(cls, u_raw: float, b_st: dict, params: dict, right_vec=None, fwd_vec=None, up_vec=None):
        return eval_hair_chain_vertex_disp(
            u_raw,
            b_st,
            hair_part="BACK",
            chain_segments=params.get("chain_segments", 3),
            strength=params.get("hair_swing", params.get("strength", 1.0)),
            hair_whip=params.get("hair_whip", 0.90),
            hair_wave=params.get("hair_wave", 0.65),
            hair_root_pin=params.get("hair_root_pin", 0.08),
            stiffness=params.get("stiffness", 0.35),
            gravity_factor=0.0,
            right_vec=right_vec,
            fwd_vec=fwd_vec,
            up_vec=up_vec,
        )

    @classmethod
    def resolve_shader_type_id(cls, params, is_pelvis_fallback: bool = False) -> int:
        return cls.shader_type_id

    @classmethod
    def pack_shader_motion_config(cls, params) -> dict:
        c_segs = max(1, min(8, int(params.get("chain_segments", 3))))
        sp = max(0.2, float(params.get("hair_tension", params.get("speed", 1.1))))
        drag_v = max(0.1, float(params.get("hair_drag", params.get("damping", 0.65))))
        ine = max(0.0, float(params.get("hair_inertia", params.get("inertia", 1.0))))
        idl = max(0.0, float(params.get("hair_wind", params.get("idle_motion", 0.35))))
        stiff_c = max(0.0, min(1.0, float(params.get("stiffness", 0.35))))
        whip_v = max(0.0, float(params.get("hair_whip", 0.90)))
        strength = max(0.0, float(params.get("hair_swing", params.get("strength", 0.90))))
        grav_v = max(0.0, float(params.get("gravity_factor", 0.35)))

        seg_len_factor = max(1.0, float(c_segs) / 3.0) ** 0.30
        omg = (4.8 * sp / seg_len_factor) * (0.80 + 0.35 * stiff_c)
        return {
            "stiff_k": omg * omg,
            "damp_c": 2.0 * omg * (0.75 * drag_v),
            "inertia": ine,
            "idle": idl,
            "speed": sp,
            "whip": whip_v,
            "gravity": grav_v,
            "head_cancel": 0.0,
            "strength": strength,
        }

    @classmethod
    def pack_shader_vertex_params(cls, params) -> tuple:
        return (
            max(0.0, float(params.get("hair_whip", 0.90))),
            max(0.0, float(params.get("hair_wave", 0.65))),
            max(0.0, min(0.65, float(params.get("hair_root_pin", 0.08)))),
            max(0.0, min(1.0, float(params.get("stiffness", 0.35)))),
        )

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_HAIR_STRAND_HLSL + SIMULATE_STRAND_NODES_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_HAIR_STRAND_HLSL

    @classmethod
    def build_custom_blend_buffer(cls, orig_blend_path: str, out_blend_path: str) -> int:
        return remap_blend_buffer_bones(orig_blend_path, out_blend_path, source_bones=(1, 12, 13), target_bone=0)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        lat_x = sign_x * max(0.06, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.05 * (1.0 if bi % 2 == 0 else -1.0)
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]) - 0.04, float(c_w[2]) - 0.04], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
