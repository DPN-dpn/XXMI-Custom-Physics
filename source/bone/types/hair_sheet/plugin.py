"""
XXMI Custom Physics - Wide Hair Sheet Bone Plugin ('HAIR_SHEET')
"""

import json

import bpy
import numpy as np
from mathutils import Vector

from ....utils import compute_density_invariant_geometric_center
from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from ....core.math_weights import calculate_chain_polyline_weights
from .weighting import compute_sheet_curtain_weights as _compute_sheet_curtain_weights
from .ode import simulate_sheet_ode, eval_sheet_vertex_disp
from .hlsl import SIMULATE_HAIR_SHEET_HLSL, APPLY_HAIR_SHEET_HLSL
from .operators import OPERATOR_CLASSES as _SHEET_OPERATORS


class SheetColumn:
    """A physical chain that shares all editable settings with its owning slot."""
    def __init__(self, slot, column):
        self.region_owner = slot
        self.name = column["name"]
        self.prev_name = self.name
        self.data_json = json.dumps(column["vertices"])

    def __getattr__(self, name):
        return getattr(self.region_owner, name)


@register_bone_plugin
class HairSheetBonePlugin(BoneTypePlugin):
    type_id = "HAIR_SHEET"
    label = "헤어 본"
    family_id = "HAIR"
    preset_id = "SHEET"
    preset_label = "와이드"
    description = "등 뒤를 넓게 덮는 통짜 뒷머리·장발을 여러 줄(Column)의 다관절 체인으로 자동 분할해 찢어짐 없이 물결치게 합니다"
    icon = "MOD_WAVE"
    short_tag = "와이드헤어"
    default_prefix = "와이드헤어"
    weight_box_title = "와이드 헤어 가중치 설정"
    physics_box_title = "와이드 헤어 다관절 물리 파라미터"

    shader_type_id = 3
    follows_authored_chain = True
    scale_authored_chain_drive = True
    is_chain = True
    weight_input_fields = ("stiffness", "hair_root_pin")
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = True
    auto_split_lr_on_add = False
    redirect_add_operator_idname = "object.xxmi_bone_item_add_hair_sheet"
    boundary_taper_max_delta = 0.10
    boundary_taper_passes = 4
    ib_taper_max_diff = 0.14
    requires_head_tracking = True
    preview_max_disp_scale = 0.45
    ingame_max_disp_scale = 0.75
    shader_chain_motion_call = "SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset);"
    shader_motion_call = "SimulateHairSheet(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel, tip_disp, tip_vel, d3, v3, wave_phase);"
    shader_vertex_call = "ApplyDisp_HairSheet(b, w, v_pos)"

    @classmethod
    def get_operator_classes(cls) -> list:
        return list(_SHEET_OPERATORS)

    @classmethod
    def format_list_tag(cls, item) -> str:
        segs = getattr(item, "chain_segments", 3)
        return f"{cls.short_tag}({segs}마디)"

    @classmethod
    def draw_creation_buttons(cls, layout, props) -> None:
        box_hnew = layout.box()
        box_hnew.use_property_split = True
        box_hnew.use_property_decorate = False
        box_hnew.prop(props, "chain_segments", text="마디(관절) 수")
        box_hnew.prop(props, "sheet_columns", text="가로 분할 줄 수")
        row_hbtn = box_hnew.row(align=True)
        row_hbtn.operator(
            "object.xxmi_bone_item_add_hair_sheet",
            text=f"선택 영역을 {props.sheet_columns}줄로 분할해 와이드 헤어 추가",
            icon='MESH_GRID',
        )

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "hair_root_pin")
        layout.prop(target, "stiffness", text="마디 굽힘 강성")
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

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        return {
            "sheet_columns_json": bpy.props.StringProperty(options={'HIDDEN'}),
            "sheet_group_id": bpy.props.StringProperty(options={'HIDDEN'}),
            "hair_root_pin": bpy.props.FloatProperty(
                name="뿌리 굽힘 전환",
                description="작게 설정하면 웨이트가 뿌리 가까이부터 살아납니다. 변경한 뒤 웨이트를 다시 계산하세요.",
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
                default=0.65, min=0.1, max=3.0, step=5, precision=2,
            ),
            "hair_inertia": bpy.props.FloatProperty(
                name="고개·이동 관성",
                description="달리기·급정지·급턴 시 이동 관성과 바람에 밀리는 세기입니다",
                default=1.20, min=0.0, max=3.0, step=5, precision=2,
            ),
            "hair_wind": bpy.props.FloatProperty(
                name="바람 살랑임",
                description="정지 시 미풍과 이동 시 잔펄럭임 세기입니다 (0.0이면 무풍 순수 관성·중력)",
                default=0.45, min=0.0, max=3.0, step=5, precision=2,
            ),
        }

    @classmethod
    def serialize_item(cls, item) -> dict:
        return {
            "sheet_group_id": item.sheet_group_id,
            "sheet_columns_json": item.sheet_columns_json,
            "chain_segments": int(getattr(item, "chain_segments", 3)),
            "stiffness": float(getattr(item, "stiffness", 0.35)),
            "hair_root_pin": float(getattr(item, "hair_root_pin", 0.08)),
            "hair_swing": float(getattr(item, "hair_swing", 1.00)),
            "hair_whip": float(getattr(item, "hair_whip", 0.90)),
            "hair_wave": float(getattr(item, "hair_wave", 0.65)),
            "hair_tension": float(getattr(item, "hair_tension", 1.15)),
            "hair_drag": float(getattr(item, "hair_drag", 0.65)),
            "hair_inertia": float(getattr(item, "hair_inertia", 1.20)),
            "hair_wind": float(getattr(item, "hair_wind", 0.45)),
            "gravity_factor": float(getattr(item, "gravity_factor", 0.35)),
        }

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        item.sheet_columns_json = data.get("sheet_columns_json", "")
        item.sheet_group_id = data.get("sheet_group_id", "")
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
        item.gravity_factor = float(data.get("gravity_factor", 0.35))

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        return {
            "chain_segments": int(getattr(source, "chain_segments", 3)),
            "stiffness": float(getattr(source, "stiffness", 0.35)),
            "hair_root_pin": float(getattr(source, "hair_root_pin", 0.08)),
            "hair_swing": float(getattr(source, "hair_swing", getattr(source, "strength", 1.0))),
            "hair_whip": float(getattr(source, "hair_whip", 0.90)),
            "hair_wave": float(getattr(source, "hair_wave", 0.65)),
            "hair_tension": float(getattr(source, "hair_tension", getattr(source, "speed", 1.15))),
            "hair_drag": float(getattr(source, "hair_drag", getattr(source, "damping", 0.65))),
            "hair_inertia": float(getattr(source, "hair_inertia", getattr(source, "inertia", 1.20))),
            "hair_wind": float(getattr(source, "hair_wind", getattr(source, "idle_motion", 0.45))),
            "gravity_factor": float(getattr(source, "gravity_factor", 0.35)),
        }

    @classmethod
    def copy_params(cls, src, dst) -> None:
        super().copy_params(src, dst)
        if hasattr(src, "chain_segments") and hasattr(dst, "chain_segments"):
            dst.chain_segments = src.chain_segments
        if hasattr(src, "stiffness") and hasattr(dst, "stiffness"):
            dst.stiffness = src.stiffness
        if hasattr(src, "hair_root_pin") and hasattr(dst, "hair_root_pin"):
            dst.hair_root_pin = src.hair_root_pin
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
        if hasattr(src, "gravity_factor") and hasattr(dst, "gravity_factor"):
            dst.gravity_factor = src.gravity_factor

    @classmethod
    def apply_defaults(cls, target) -> None:
        segs = max(1, min(8, int(getattr(target, "chain_segments", 3))))
        t = (segs - 1) / 7.0

        if hasattr(target, "hair_root_pin"):
            target.hair_root_pin = round(0.08 - 0.02 * t, 2)
        target.stiffness = round(0.35 - 0.10 * t, 2)
        target.peak_weight = round(0.70 + 0.18 * t, 2)
        target.falloff_power = round(1.00 - 0.18 * t, 2)
        target.smooth_iterations = 3 if segs < 4 else 4

        if hasattr(target, "hair_swing"):
            target.hair_swing = 1.00
            target.hair_whip = 0.90
            target.hair_wave = 0.65
            target.hair_tension = 1.15
            target.hair_drag = 0.65
            target.hair_inertia = 1.20
            target.hair_wind = 0.45

        target.gravity_factor = 0.35
        target.strength = 1.00
        target.speed = 1.15
        target.damping = 0.65
        target.inertia = 1.20
        target.idle_motion = 0.45

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        return max(0.0, float(params.get("hair_swing", params.get("strength", 1.0))))

    @classmethod
    def build_rig_bones(cls, ebones, item, pts, data, r_scale):
        pts = np.asarray(pts, dtype=np.float64)
        center, _, _ = compute_density_invariant_geometric_center(pts)
        n_segs = max(1, min(8, int(getattr(item, "chain_segments", 3))))
        z_vals = pts[:, 2]
        z_max = max(z_vals)
        z_min = min(z_vals)
        total_len = max(0.04, z_max - z_min)
        seg_len = total_len / float(n_segs)

        chain_pts = []
        top_pts = pts[z_vals >= z_max - seg_len * 0.5]
        top_c = compute_density_invariant_geometric_center(top_pts)[0] if len(top_pts) else center
        chain_pts.append(Vector((top_c.x, top_c.y, z_max)))

        for s in range(1, n_segs + 1):
            target_z = z_max - seg_len * float(s)
            slice_pts = pts[np.abs(z_vals - target_z) <= seg_len * 0.6]
            if len(slice_pts):
                sc, _, _ = compute_density_invariant_geometric_center(slice_pts)
                chain_pts.append(Vector((sc.x, sc.y, target_z)))
            else:
                prev = chain_pts[-1]
                chain_pts.append(Vector((prev.x, prev.y, target_z)))

        eff_r = np.linalg.norm(pts - np.asarray(center), axis=1).mean() * 0.90 * r_scale
        base_name = item.name
        prev_eb = None

        for s in range(n_segs):
            sub_name = base_name if s == 0 else f"{base_name}.seg_{s+1}"
            eb = ebones.get(sub_name) or ebones.new(sub_name)
            p_head = chain_pts[s]
            p_tail = chain_pts[s + 1]
            eb.head = p_head
            eb.tail = p_tail
            seg_r = eff_r * (1.0 - 0.25 * (float(s) / float(n_segs)))
            eb.envelope_distance = max(0.015, seg_r)
            eb.head_radius = eb.tail_radius = max(0.01, seg_r * 0.6)
            eb["xxmi_bone_type"] = cls.type_id
            eb["xxmi_item_name"] = item.name
            eb["xxmi_chain_seg_idx"] = s
            eb["xxmi_chain_num_segs"] = n_segs
            if prev_eb:
                eb.parent = prev_eb
                eb.use_connect = True
            prev_eb = eb

        return base_name

    @classmethod
    def compute_single_weights(cls, world_pts, bentry, b_params):
        c_pts = bentry.get("chain_pts") or [bentry["head"], bentry["tail"]]
        eff_r = max(0.025, float(bentry["radius"]) * 1.35)
        return calculate_chain_polyline_weights(
            world_pts=world_pts,
            chain_pts=c_pts,
            eff_radius=eff_r,
            falloff_p=b_params["falloff_power"],
            peak_w=b_params["peak_weight"],
            stiffness=b_params.get("stiffness", 0.35),
            root_pin=b_params.get("hair_root_pin", 0.08),
            blend_z_span=True,
            lock_registered=b_params.get("lock_registered_verts", True),
        )

    @classmethod
    def update_registered_region(cls, item, data):
        if not item.sheet_columns_json or isinstance(item, SheetColumn):
            return
        from .operators import split_columns
        from ....utils import world_vertex_positions
        columns = json.loads(item.sheet_columns_json)
        objects = {}
        for name, indices in data.items():
            obj = bpy.data.objects.get(name)
            if obj and obj.type == 'MESH':
                valid = [i for i in indices if 0 <= i < len(obj.data.vertices)]
                objects[obj] = valid, world_vertex_positions(obj)
        if objects or not data:
            for column, region in zip(columns, split_columns(objects, len(columns))):
                column["vertices"] = region
            item.sheet_columns_json = json.dumps(columns)

    @classmethod
    def physical_items(cls, item):
        if not item.sheet_columns_json or isinstance(item, SheetColumn):
            return (item,)
        return tuple(SheetColumn(item, col) for col in json.loads(item.sheet_columns_json))

    @classmethod
    def curtain_group_key(cls, item):
        return getattr(item, "sheet_group_id", "")

    @classmethod
    def compute_sheet_curtain_weights(cls, cand_pts, active_sheet_bns, resolved_bones):
        return _compute_sheet_curtain_weights(cand_pts, active_sheet_bns, resolved_bones)

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        if "authored_chain" in params:
            from ..hair_strand.ode import simulate_strand_nodes

            return simulate_strand_nodes(
                b_st, params["authored_chain"], anim_vel, t, sub_dt * 4,
                cls.pack_shader_motion_config(params),
                head_turn=Vector((roll_rate, 0, yaw_rate)) * (sub_dt * 4),
                wide=True,
                colliders=params.get("hair_colliders"),
                capsules=params.get("body_colliders"),
            )
        return simulate_sheet_ode(
            b_st=b_st, anim_vel=anim_vel, yaw_rate=yaw_rate, roll_rate=roll_rate,
            side_sign=side_sign, idx=idx, t=t, sub_dt=sub_dt,
            stiff=stiff, damp=damp, inertia=inertia, idle=idle, speed=speed,
            hair_part='BACK', chain_segments=params.get("chain_segments", 3),
            stiffness=params.get("stiffness", 0.35),
            hair_tension=params.get("hair_tension", None),
            hair_drag=params.get("hair_drag", None),
            hair_inertia=params.get("hair_inertia", None),
            hair_wind=params.get("hair_wind", None),
            hair_whip=params.get("hair_whip", 0.90),
            gravity_factor=0.0,
            rest_root=params.get("rest_root", None),
            rest_tip=params.get("rest_tip", None),
        )

    @classmethod
    def apply_preview_vertex_displacement(cls, u_raw: float, b_st: dict, params: dict, right_vec=None, fwd_vec=None, up_vec=None):
        return eval_sheet_vertex_disp(
            u_raw=u_raw, b_st=b_st, hair_part='BACK',
            chain_segments=params.get("chain_segments", 3),
            strength=cls.get_effective_strength(params),
            hair_whip=params.get("hair_whip", 0.90),
            hair_wave=params.get("hair_wave", 0.65),
            hair_root_pin=params.get("hair_root_pin", 0.08),
            stiffness=params.get("stiffness", 0.35),
            gravity_factor=0.0,
            right_vec=right_vec, fwd_vec=fwd_vec, up_vec=up_vec,
        )

    @classmethod
    def pack_shader_motion_config(cls, p: dict) -> dict:
        tension_val = max(0.2, float(p.get("hair_tension", p.get("speed", 1.15))))
        drag_val = max(0.1, float(p.get("hair_drag", 0.65)))
        inertia_val = max(0.0, float(p.get("hair_inertia", p.get("inertia", 1.20))))
        wind_val = max(0.0, float(p.get("hair_wind", p.get("idle_motion", 0.45))))
        whip_val = max(0.0, float(p.get("hair_whip", 0.90)))
        stiff_val = max(0.0, min(1.0, float(p.get("stiffness", 0.35))))
        n_segs = max(1, min(8, int(p.get("chain_segments", 3))))
        grav_val = max(0.0, float(p.get("gravity_factor", 0.35)))
        strength_val = max(0.0, float(p.get("hair_swing", p.get("strength", 1.0))))

        seg_len_factor = max(1.0, float(n_segs) / 3.0) ** 0.30
        omega_chain = (4.8 * tension_val / seg_len_factor) * (0.80 + 0.35 * stiff_val)
        eff_stiff = omega_chain * omega_chain
        drag_1 = 2.0 * omega_chain * (0.75 * drag_val)

        stiff_k = eff_stiff
        damp_c = drag_1
        speed_c = tension_val
        whip_extra = whip_val
        inertia_scale = inertia_val
        idle_scale = wind_val
        return {
            "stiff_k": stiff_k, "damp_c": damp_c, "inertia": inertia_scale,
            "idle": idle_scale, "speed": speed_c, "whip": whip_extra,
            "gravity": grav_val, "head_cancel": 0.0, "strength": strength_val,
        }

    @classmethod
    def pack_shader_vertex_params(cls, p: dict) -> tuple:
        whip = max(0.0, float(p.get("hair_whip", 0.90)))
        wave = max(0.0, float(p.get("hair_wave", 0.65)))
        root_pin = max(0.0, min(0.65, float(p.get("hair_root_pin", 0.08))))
        stiff = max(0.0, min(1.0, float(p.get("stiffness", 0.35))))
        return whip, wave, root_pin, stiff

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_HAIR_SHEET_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_HAIR_SHEET_HLSL

    @classmethod
    def build_custom_blend_buffer(cls, orig_blend_path: str, out_blend_path: str) -> int:
        return remap_blend_buffer_bones(orig_blend_path, out_blend_path, source_bones=(1, 12, 13), target_bone=0)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        lat_x = sign_x * max(0.06, abs(float(c_w[0]))) if abs(float(c_w[0])) > 0.01 else 0.05 * (1.0 if bi % 2 == 0 else -1.0)
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2])], dtype=np.float64)
        target_aux_w = np.array([lat_x, float(c_w[1]) - 0.04, float(c_w[2]) - 0.04], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
