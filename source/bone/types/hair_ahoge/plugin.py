"""
XXMI Custom Physics - Ahoge Bone Plugin ('HAIR_AHOGE')
"""

import bpy
import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center, world_vertex_positions
from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from ....core.math_weights import calculate_chain_polyline_weights
from .ode import simulate_ahoge_ode, eval_ahoge_vertex_disp
from .hlsl import SIMULATE_HAIR_AHOGE_HLSL, APPLY_HAIR_AHOGE_HLSL


@register_bone_plugin
class HairAhogeBonePlugin(BoneTypePlugin):
    type_id = "HAIR_AHOGE"
    label = "헤어 본"
    family_id = "HAIR"
    preset_id = "AHOGE"
    preset_label = "바보털"
    description = "정수리 위나 바깥으로 솟아 하단 줄기는 버티고 끝단이 통통 튀는 바보털/더듬이 전용 물리 본입니다"
    icon = "SOLO_ON"
    short_tag = "바보털"
    default_prefix = "바보털"
    weight_box_title = "바보털 가중치 설정"
    physics_box_title = "바보털 안테나 물리 파라미터"

    shader_type_id = 5
    follows_authored_chain = True
    is_chain = True
    weight_input_fields = ("stiffness", "hair_root_pin")
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = False
    boundary_taper_max_delta = 0.10
    boundary_taper_passes = 4
    ib_taper_max_diff = 0.14
    requires_head_tracking = True
    preview_max_disp_scale = 0.45
    ingame_max_disp_scale = 0.75
    shader_motion_call = "SimulateHairAhoge(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase);"
    shader_vertex_call = "ApplyDisp_HairAhoge(b, w, v_pos)"

    @classmethod
    def format_list_tag(cls, item) -> str:
        segs = getattr(item, "chain_segments", 2)
        return f"{cls.short_tag}({segs}마디)"

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "hair_root_pin", text="줄기 지지 구간")
        layout.prop(target, "stiffness", text="줄기 탄성 강성")
        layout.prop(target, "peak_weight", text="끝단 가중치 강도")
        layout.prop(target, "smooth_iterations", text="경계 부드러움")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        layout.prop(target, "chain_segments", text="마디(관절) 수")
        layout.separator()
        layout.prop(target, "hair_swing", text="튀어오름 진폭")
        layout.prop(target, "hair_whip", text="끝단 채찍 반동")
        layout.prop(target, "hair_wave", text="안테나 웨이브")
        layout.prop(target, "hair_tension", text="줄기 복원 텐션")
        layout.prop(target, "hair_drag", text="공기 감쇠")
        layout.prop(target, "hair_inertia", text="고개·이동 관성")
        layout.prop(target, "hair_wind", text="미세 살랑임")

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        return {
            "hair_root_pin": bpy.props.FloatProperty(
                name="줄기 지지 구간",
                description="하단 줄기에서 흔들리지 않고 단단히 버티는 비율입니다",
                default=0.30, min=0.0, max=0.65, step=1, precision=2,
            ),
            "hair_swing": bpy.props.FloatProperty(
                name="튀어오름 진폭",
                description="움직임에 따른 안테나의 전체 흔들림 폭입니다",
                default=0.95, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_whip": bpy.props.FloatProperty(
                name="끝단 채찍 반동",
                description="줄기보다 끝단이 더 탄성 있게 튀어오르는 반동 강도입니다",
                default=1.15, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_wave": bpy.props.FloatProperty(
                name="안테나 웨이브",
                description="살랑거릴 때의 미세 파동 강도입니다",
                default=0.55, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_tension": bpy.props.FloatProperty(
                name="줄기 복원 텐션",
                description="줄기가 빳빳하게 기본 형태로 되돌아오는 복원 속도입니다",
                default=1.65, min=0.2, max=4.0, step=5, precision=2,
            ),
            "hair_drag": bpy.props.FloatProperty(
                name="공기 감쇠",
                description="공기 저항에 의해 진동이 잦아드는 감쇠 속도입니다",
                default=0.42, min=0.1, max=3.0, step=5, precision=2,
            ),
            "hair_inertia": bpy.props.FloatProperty(
                name="고개·이동 관성",
                description="머리를 돌리거나 점프할 때 바보털이 쏠리는 관성입니다",
                default=1.30, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_wind": bpy.props.FloatProperty(
                name="미세 살랑임",
                description="정지 상태에서 미세하게 파르르 떨리는 바람 살랑임 강도입니다",
                default=0.45, min=0.0, max=3.0, step=5, precision=2,
            ),
        }

    @classmethod
    def apply_defaults(cls, target) -> None:
        if hasattr(target, "hair_root_pin"):
            target.hair_root_pin = 0.30
        target.stiffness = 0.65
        target.peak_weight = 0.85
        target.falloff_power = 1.00
        target.smooth_iterations = 2

        if hasattr(target, "hair_swing"):
            target.hair_swing = 0.95
            target.hair_whip = 1.15
            target.hair_wave = 0.55
            target.hair_tension = 1.65
            target.hair_drag = 0.42
            target.hair_inertia = 1.30
            target.hair_wind = 0.45

        target.gravity_factor = 0.0
        target.strength = 0.95
        target.speed = 1.65
        target.damping = 0.42
        target.inertia = 1.30
        target.idle_motion = 0.45

    @classmethod
    def serialize_item(cls, item) -> dict:
        return {
            "chain_segments": int(getattr(item, "chain_segments", 2)),
            "stiffness": float(getattr(item, "stiffness", 0.65)),
            "hair_root_pin": float(getattr(item, "hair_root_pin", 0.30)),
            "hair_swing": float(getattr(item, "hair_swing", 0.95)),
            "hair_whip": float(getattr(item, "hair_whip", 1.15)),
            "hair_wave": float(getattr(item, "hair_wave", 0.55)),
            "hair_tension": float(getattr(item, "hair_tension", 1.65)),
            "hair_drag": float(getattr(item, "hair_drag", 0.42)),
            "hair_inertia": float(getattr(item, "hair_inertia", 1.30)),
            "hair_wind": float(getattr(item, "hair_wind", 0.45)),
        }

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        if "chain_segments" in data:
            item.chain_segments = int(data["chain_segments"])
        if "stiffness" in data:
            item.stiffness = float(data["stiffness"])
        if "hair_root_pin" in data:
            item.hair_root_pin = float(data["hair_root_pin"])
        if "hair_swing" in data:
            item.hair_swing = float(data["hair_swing"])
        if "hair_whip" in data:
            item.hair_whip = float(data["hair_whip"])
        if "hair_wave" in data:
            item.hair_wave = float(data["hair_wave"])
        if "hair_tension" in data:
            item.hair_tension = float(data["hair_tension"])
        if "hair_drag" in data:
            item.hair_drag = float(data["hair_drag"])
        if "hair_inertia" in data:
            item.hair_inertia = float(data["hair_inertia"])
        if "hair_wind" in data:
            item.hair_wind = float(data["hair_wind"])

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        return {
            "chain_segments": int(getattr(source, "chain_segments", 2)),
            "hair_root_pin": float(getattr(source, "hair_root_pin", 0.30)),
            "stiffness": float(getattr(source, "stiffness", 0.65)),
            "hair_swing": float(getattr(source, "hair_swing", getattr(source, "strength", 0.95))),
            "hair_whip": float(getattr(source, "hair_whip", 1.15)),
            "hair_wave": float(getattr(source, "hair_wave", 0.55)),
            "hair_tension": float(getattr(source, "hair_tension", getattr(source, "speed", 1.65))),
            "hair_drag": float(getattr(source, "hair_drag", getattr(source, "damping", 0.42))),
            "hair_inertia": float(getattr(source, "hair_inertia", getattr(source, "inertia", 1.30))),
            "hair_wind": float(getattr(source, "hair_wind", getattr(source, "idle_motion", 0.45))),
        }

    @classmethod
    def copy_params(cls, src, dst) -> None:
        super().copy_params(src, dst)
        if hasattr(src, "hair_root_pin") and hasattr(dst, "hair_root_pin"):
            dst.hair_root_pin = src.hair_root_pin
        if hasattr(src, "stiffness") and hasattr(dst, "stiffness"):
            dst.stiffness = src.stiffness
        if hasattr(src, "hair_swing") and hasattr(dst, "hair_swing"):
            dst.hair_swing = src.hair_swing
        if hasattr(src, "hair_whip") and hasattr(dst, "hair_whip"):
            dst.hair_whip = src.hair_whip
        if hasattr(src, "hair_wave") and hasattr(dst, "hair_wave"):
            dst.hair_wave = src.hair_wave
        if hasattr(src, "hair_tension") and hasattr(dst, "hair_tension"):
            dst.hair_tension = src.hair_tension
        if hasattr(src, "hair_drag") and hasattr(dst, "hair_drag"):
            dst.hair_drag = src.hair_drag
        if hasattr(src, "hair_inertia") and hasattr(dst, "hair_inertia"):
            dst.hair_inertia = src.hair_inertia
        if hasattr(src, "hair_wind") and hasattr(dst, "hair_wind"):
            dst.hair_wind = src.hair_wind

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        return max(0.0, float(params.get("hair_swing", params.get("strength", 0.95))))

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        center = compute_density_invariant_geometric_center(pts)
        n_segs = max(1, min(8, int(getattr(item, "chain_segments", 2))))
        btype = cls.type_id

        pts_w = []
        for obj_name, vindices in data.items():
            obj = bpy.data.objects.get(obj_name)
            if not obj or obj.type != 'MESH':
                continue
            mw = obj.matrix_world
            m_data = obj.data
            for vi in vindices:
                if 0 <= vi < len(m_data.vertices):
                    pts_w.append(mw @ m_data.vertices[vi].co)

        if not pts_w:
            pts_w = [Vector(p) for p in pts]

        xs = [p.x for p in pts_w]
        ys = [p.y for p in pts_w]
        zs = [p.z for p in pts_w]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        span_x = max(1e-4, max_x - min_x)
        span_y = max(1e-4, max_y - min_y)
        span_z = max(1e-4, max_z - min_z)

        cov = np.cov(np.array([[p.x, p.y, p.z] for p in pts_w], dtype=np.float64).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis_dir = Vector(eigvecs[:, np.argmax(eigvals)])
        if axis_dir.z < 0.0:
            axis_dir = -axis_dir
        if abs(axis_dir.z) < 0.35 and span_z > max(span_x, span_y) * 0.7:
            axis_dir = Vector((0.0, 0.0, 1.0))

        proj_vals = [Vector((p.x - center.x, p.y - center.y, p.z - center.z)).dot(axis_dir) for p in pts_w]
        min_proj, max_proj = min(proj_vals), max(proj_vals)
        proj_span = max(0.04, max_proj - min_proj)

        depth = max(span_y, proj_span * 0.25)
        n_slices = n_segs + 1
        spine_pts = []

        for si in range(n_slices):
            target_t = min_proj + (si / max(1, n_slices - 1)) * (max_proj - min_proj)
            half_win = proj_span / (n_slices * 1.3)
            slice_wpts = [
                p for p, pr in zip(pts_w, proj_vals)
                if abs(pr - target_t) <= half_win
            ]
            if slice_wpts:
                sc = compute_density_invariant_geometric_center(slice_wpts)
                spine_pts.append(Vector((sc.x, sc.y, sc.z)))
            else:
                interp = center + axis_dir * target_t
                spine_pts.append(Vector((interp.x, interp.y, interp.z)))

        for si in range(1, len(spine_pts)):
            seg_v = spine_pts[si] - spine_pts[si - 1]
            if seg_v.length < 0.015:
                spine_pts[si] = spine_pts[si - 1] + Vector((0.0, 0.0, 0.02))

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
            taper = 1.0 - 0.45 * (si / max(1, n_segs))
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
        return calculate_chain_polyline_weights(
            world_pts=world_pts,
            chain_pts=chain_pts,
            eff_radius=eff_radius,
            falloff_p=b_params["falloff_power"],
            peak_w=b_params["peak_weight"],
            stiffness=b_params.get("stiffness", 0.65),
            root_pin=b_params.get("hair_root_pin", 0.30),
            blend_z_span=False,
            lock_registered=bool(b_params.get("lock_registered_verts", True)),
            z_top_override=bentry.get("group_z_top"),
            z_bot_override=bentry.get("group_z_bot"),
        )

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        return simulate_ahoge_ode(
            b_st=b_st, anim_vel=anim_vel, yaw_rate=yaw_rate, roll_rate=roll_rate,
            side_sign=side_sign, idx=idx, t=t, sub_dt=sub_dt,
            stiff=stiff, damp=damp, inertia=inertia, idle=idle, speed=speed,
            hair_part="AHOGE",
            chain_segments=params.get("chain_segments", 2),
            stiffness=params.get("stiffness", 0.65),
            hair_tension=params.get("hair_tension", speed),
            hair_drag=params.get("hair_drag", 0.42),
            hair_inertia=params.get("hair_inertia", inertia),
            hair_wind=params.get("hair_wind", idle),
            hair_whip=params.get("hair_whip", 1.15),
            gravity_factor=0.0,
        )

    @classmethod
    def apply_preview_vertex_displacement(cls, u_raw: float, b_st: dict, params: dict, right_vec=None, fwd_vec=None, up_vec=None):
        return eval_ahoge_vertex_disp(
            u_raw=u_raw,
            b_st=b_st,
            hair_part="AHOGE",
            chain_segments=params.get("chain_segments", 2),
            strength=params.get("hair_swing", params.get("strength", 0.95)),
            hair_whip=params.get("hair_whip", 1.15),
            hair_wave=params.get("hair_wave", 0.55),
            hair_root_pin=params.get("hair_root_pin", 0.30),
            stiffness=params.get("stiffness", 0.65),
            gravity_factor=0.0,
            right_vec=right_vec,
            fwd_vec=fwd_vec,
            up_vec=up_vec,
        )

    @classmethod
    def pack_shader_motion_config(cls, params) -> dict:
        c_segs = max(1, min(8, int(params.get("chain_segments", 2))))
        sp = max(0.2, float(params.get("hair_tension", params.get("speed", 1.65))))
        drag_v = max(0.1, float(params.get("hair_drag", params.get("damping", 0.42))))
        ine = max(0.0, float(params.get("hair_inertia", params.get("inertia", 1.30))))
        idl = max(0.0, float(params.get("hair_wind", params.get("idle_motion", 0.45))))
        stiff_c = max(0.0, min(1.0, float(params.get("stiffness", 0.65))))
        whip_v = max(0.0, float(params.get("hair_whip", 1.15)))

        seg_len_factor = max(1.0, float(c_segs) / 3.0) ** 0.30
        omg = (8.5 * sp / seg_len_factor) * (0.85 + 0.45 * stiff_c)
        stiff_k = omg * omg
        damp_c = 2.0 * omg * (0.55 * drag_v)
        speed_c = sp
        whip_extra = whip_v
        inertia_scale = ine
        idle_scale = idl
        return {
            "stiff_k": stiff_k, "damp_c": damp_c, "inertia": inertia_scale,
            "idle": idle_scale, "speed": speed_c, "whip": whip_extra,
            "gravity": 0.0, "head_cancel": 0.0,
        }

    @classmethod
    def pack_shader_vertex_params(cls, params) -> tuple:
        return (
            max(0.0, float(params.get("hair_whip", 1.15))),
            max(0.0, float(params.get("hair_wave", 0.55))),
            max(0.0, min(0.65, float(params.get("hair_root_pin", 0.30)))),
            max(0.0, min(1.0, float(params.get("stiffness", 0.65)))),
        )

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_HAIR_AHOGE_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_HAIR_AHOGE_HLSL

    @classmethod
    def build_custom_blend_buffer(cls, orig_blend_path: str, out_blend_path: str) -> int:
        return remap_blend_buffer_bones(orig_blend_path, out_blend_path, source_bones=(1, 12, 13), target_bone=0)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        lat_x = sign_x * max(0.06, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.05 * (1.0 if bi % 2 == 0 else -1.0)
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]) - 0.04, float(c_w[2]) - 0.04], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
