"""
XXMI Custom Physics - Skirt Bone Plugin ('SKIRT')
허리 전체(통치마) 및 앞·뒤 패널(슬릿) 치마를 둘레 구역 다관절 체인으로 생성하고,
허벅지 충돌 캡슐·회전 펼침·둘레 연동으로 자연스럽게 시뮬레이션합니다.
"""

import json

import bpy
import numpy as np
from mathutils import Vector

from ....core import BoneTypePlugin, register_bone_plugin
from ....core.blend_remap import remap_blend_buffer_bones
from ....core.math_weights import calculate_chain_polyline_weights
from .weighting import compute_skirt_curtain_weights as _compute_skirt_curtain_weights
from .ode import simulate_skirt_ode, eval_skirt_vertex_disp
from .hlsl import SIMULATE_SKIRT_HLSL, APPLY_SKIRT_HLSL
from .operators import OPERATOR_CLASSES as _SKIRT_OPERATORS


class SkirtSector:
    """A physical skirt chain that shares editable settings with its owning skirt slot."""

    def __init__(self, slot, sector):
        self.region_owner = slot
        self.name = sector["name"]
        self.prev_name = self.name
        self.data_json = json.dumps(sector["vertices"])

    def __getattr__(self, name):
        return getattr(self.region_owner, name)


@register_bone_plugin
class SkirtBonePlugin(BoneTypePlugin):
    type_id = "SKIRT"
    label = "치마 본"
    family_id = "SKIRT"
    preset_id = "SKIRT"
    preset_label = "치마"
    description = "통치마(허리 전체) 또는 슬릿 스커트(앞·뒤 패널)를 둘레 구역 체인으로 분할해 허벅지 충돌과 회전 펼침을 적용합니다"
    icon = "MOD_CLOTH"
    short_tag = "치마"
    default_prefix = "치마"
    weight_box_title = "치마 가중치 설정"
    physics_box_title = "치마 물리 파라미터"

    shader_type_id = 6
    follows_authored_chain = True
    scale_authored_chain_drive = True
    is_chain = True
    weight_input_fields = ("stiffness", "skirt_root_pin")
    is_morph_shell = False
    supports_pair_bridge = False
    supports_sheet_curtain = True
    auto_split_lr_on_add = False
    redirect_add_operator_idname = "object.xxmi_bone_item_add_skirt"
    boundary_taper_max_delta = 0.08
    boundary_taper_passes = 3
    ib_taper_max_diff = 0.12
    requires_head_tracking = False
    preview_max_disp_scale = 0.45
    ingame_max_disp_scale = 0.70
    shader_chain_motion_call = "SimulateStrandNodes(cfg, b, chain_velocity, chain_head_turn, time, dt, chain_reset);"
    shader_motion_call = "SimulateSkirt(cfg, raw_vel, time, sub_dt, b, prev_disp, spring_vel);"
    shader_vertex_call = "ApplyDisp_Skirt(b, w, v_pos)"

    @classmethod
    def get_operator_classes(cls) -> list:
        return list(_SKIRT_OPERATORS)

    @classmethod
    def format_list_tag(cls, item) -> str:
        segs = getattr(item, "chain_segments", 2)
        layout = "통치마" if getattr(item, "skirt_layout", "RING") == "RING" else "앞뒤패널"
        return f"치마·{layout}({segs}관절)"

    @classmethod
    def draw_creation_buttons(cls, layout, props) -> None:
        box = layout.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(props, "skirt_layout", text="치마 형태")
        box.prop(props, "skirt_sectors", text="치마 둘레 구역 수")
        box.prop(props, "chain_segments", text="구역당 관절 수")
        row = box.row(align=True)
        row.operator(
            "object.xxmi_bone_item_add_skirt",
            text=f"치마 물리 본 생성 ({props.skirt_sectors}구역 × {props.chain_segments}관절)",
            icon="MOD_CLOTH",
        )

    @classmethod
    def draw_weight_params(cls, layout, target) -> None:
        layout.prop(target, "skirt_root_pin")
        layout.prop(target, "stiffness", text="마디 굽힘 강성")
        layout.prop(target, "peak_weight", text="밑단 가중치 강도")
        layout.prop(target, "smooth_iterations", text="구역 경계 부드러움")
        layout.prop(target, "lock_registered_verts")

    @classmethod
    def draw_physics_params(cls, layout, target) -> None:
        scene = bpy.context.scene if bpy.context else None
        props = getattr(scene, "xxmi_custom_physics_props", None) if scene else None

        layout.prop(target, "chain_segments", text="구역당 관절 수")
        layout.separator()
        if props is not None:
            layout.prop_search(target, "skirt_left_thigh", props, "body_colliders", text="왼쪽 허벅지 캡슐")
            layout.prop_search(target, "skirt_right_thigh", props, "body_colliders", text="오른쪽 허벅지 캡슐")
            layout.separator()
        layout.prop(target, "skirt_lift", text="허벅지 따라가기")
        layout.prop(target, "skirt_spin", text="회전 펼침")
        layout.prop(target, "skirt_limit_spread", text="본 사이 벌어짐 제한")
        if getattr(target, "skirt_limit_spread", False):
            layout.prop(target, "skirt_ring_spread", text="허용 벌어짐 비율")
        layout.prop(target, "skirt_recovery", text="가라앉는 시간")

    @classmethod
    def get_bone_item_annotations(cls) -> dict:
        return {
            "skirt_sectors_json": bpy.props.StringProperty(options={"HIDDEN"}),
            "skirt_group_id": bpy.props.StringProperty(options={"HIDDEN"}),
            "skirt_layout": bpy.props.EnumProperty(
                name="치마 형태",
                items=[
                    ("RING", "허리 전체", "양 끝이 이어진 통치마"),
                    ("PANELS", "앞·뒤 패널", "옆트임(슬릿)을 유지하는 앞뒤 패널 치마"),
                ],
                default="RING",
            ),
            "skirt_root_pin": bpy.props.FloatProperty(
                name="허리 고정 구간",
                description="허리 부근이 움직이지 않도록 고정하는 비율입니다",
                default=0.12,
                min=0.0,
                max=0.55,
                step=1,
                precision=2,
            ),
            "skirt_left_thigh": bpy.props.StringProperty(
                name="왼쪽 허벅지 캡슐",
                description="신체 충돌 캡슐 패널에서 생성한 왼쪽 허벅지 캡슐 이름",
                default="",
            ),
            "skirt_right_thigh": bpy.props.StringProperty(
                name="오른쪽 허벅지 캡슐",
                description="신체 충돌 캡슐 패널에서 생성한 오른쪽 허벅지 캡슐 이름",
                default="",
            ),
            "skirt_lift": bpy.props.FloatProperty(
                name="허벅지 따라가기",
                description="다리가 올라갈 때 치마가 허벅지를 따라 바깥으로 열리는 강도입니다",
                default=1.0,
                min=0.0,
                max=2.0,
                step=5,
                precision=2,
            ),
            "skirt_spin": bpy.props.FloatProperty(
                name="회전 펼침",
                description="캐릭터가 회전하거나 급턴할 때 치마가 바깥으로 퍼지는 원심력 강도입니다",
                default=1.0,
                min=0.0,
                max=2.0,
                step=5,
                precision=2,
            ),
            "skirt_limit_spread": bpy.props.BoolProperty(
                name="본 사이 벌어짐 제한",
                description="켜면 인접한 치마 구역 사이의 최대 벌어짐을 제한해 치마가 찢어지듯 과도하게 벌어지는 것을 방지합니다",
                default=False,
            ),
            "skirt_ring_spread": bpy.props.FloatProperty(
                name="허용 벌어짐 비율",
                description="0.0은 원래 간격 유지, 1.0은 원래 간격의 두 배까지 허용합니다",
                default=0.45,
                min=0.0,
                max=2.0,
                step=5,
                precision=2,
            ),
            "skirt_recovery": bpy.props.FloatProperty(
                name="가라앉는 시간",
                description="치마가 펼쳐진 뒤 원래 형태로 가라앉는 시간(초)입니다",
                default=0.28,
                min=0.04,
                max=2.0,
                step=2,
                precision=2,
                subtype="TIME",
                unit="TIME_ABSOLUTE",
            ),
        }

    @classmethod
    def serialize_item(cls, item) -> dict:
        return {
            "skirt_group_id": item.skirt_group_id,
            "skirt_sectors_json": item.skirt_sectors_json,
            "skirt_layout": getattr(item, "skirt_layout", "RING"),
            "chain_segments": int(getattr(item, "chain_segments", 2)),
            "stiffness": float(getattr(item, "stiffness", 0.30)),
            "skirt_root_pin": float(getattr(item, "skirt_root_pin", 0.12)),
            "skirt_left_thigh": getattr(item, "skirt_left_thigh", ""),
            "skirt_right_thigh": getattr(item, "skirt_right_thigh", ""),
            "skirt_lift": float(getattr(item, "skirt_lift", 1.0)),
            "skirt_spin": float(getattr(item, "skirt_spin", 1.0)),
            "skirt_limit_spread": bool(getattr(item, "skirt_limit_spread", False)),
            "skirt_ring_spread": float(getattr(item, "skirt_ring_spread", 0.45)),
            "skirt_recovery": float(getattr(item, "skirt_recovery", 0.28)),
        }

    @classmethod
    def deserialize_item(cls, item, data: dict) -> None:
        item.skirt_sectors_json = data.get("skirt_sectors_json", "")
        item.skirt_group_id = data.get("skirt_group_id", "")
        if "skirt_layout" in data:
            item.skirt_layout = data["skirt_layout"]
        if "chain_segments" in data:
            item.chain_segments = int(data["chain_segments"])
        if "stiffness" in data:
            item.stiffness = float(data["stiffness"])
        if "skirt_root_pin" in data:
            item.skirt_root_pin = float(data["skirt_root_pin"])
        if "skirt_left_thigh" in data:
            item.skirt_left_thigh = str(data["skirt_left_thigh"])
        if "skirt_right_thigh" in data:
            item.skirt_right_thigh = str(data["skirt_right_thigh"])
        if "skirt_lift" in data:
            item.skirt_lift = float(data["skirt_lift"])
        if "skirt_spin" in data:
            item.skirt_spin = float(data["skirt_spin"])
        if "skirt_limit_spread" in data:
            item.skirt_limit_spread = bool(data["skirt_limit_spread"])
        if "skirt_ring_spread" in data:
            item.skirt_ring_spread = float(data["skirt_ring_spread"])
        if "skirt_recovery" in data:
            item.skirt_recovery = float(data["skirt_recovery"])

    @classmethod
    def extract_extra_params(cls, source) -> dict:
        recovery = max(0.04, float(getattr(source, "skirt_recovery", 0.28)))
        lift = float(getattr(source, "skirt_lift", 1.0))
        spin = float(getattr(source, "skirt_spin", 1.0))
        return {
            "skirt_group_id": getattr(source, "skirt_group_id", ""),
            "skirt_layout": getattr(source, "skirt_layout", "RING"),
            "skirt_root_pin": float(getattr(source, "skirt_root_pin", 0.12)),
            "skirt_left_thigh": getattr(source, "skirt_left_thigh", ""),
            "skirt_right_thigh": getattr(source, "skirt_right_thigh", ""),
            "skirt_lift": lift,
            "skirt_spin": spin,
            "skirt_limit_spread": bool(getattr(source, "skirt_limit_spread", False)),
            "skirt_ring_spread": float(getattr(source, "skirt_ring_spread", 0.45)),
            "skirt_recovery": recovery,
            # Map skirt controls into XPBD strand chain physics parameters for seamless preview & GPU execution
            "hair_swing": max(0.15, 0.85 * max(lift, spin)),
            "hair_tension": min(4.0, max(0.35, 0.45 / recovery)),
            "hair_drag": min(3.0, max(0.30, 0.35 / max(0.15, recovery ** 0.5))),
            "hair_inertia": max(0.2, 1.15 * spin),
            "hair_wind": 0.12 * spin,
            "gravity_factor": 0.55,
        }

    @classmethod
    def copy_params(cls, src, dst) -> None:
        super().copy_params(src, dst)
        for field in (
            "chain_segments",
            "stiffness",
            "skirt_root_pin",
            "skirt_left_thigh",
            "skirt_right_thigh",
            "skirt_lift",
            "skirt_spin",
            "skirt_limit_spread",
            "skirt_ring_spread",
            "skirt_recovery",
        ):
            if hasattr(src, field) and hasattr(dst, field):
                setattr(dst, field, getattr(src, field))

    @classmethod
    def get_effective_strength(cls, params: dict) -> float:
        return max(0.0, float(params.get("hair_swing", 0.90)))

    @classmethod
    def chain_root_transition(cls, params, segment_lengths):
        total = sum(segment_lengths)
        return max(0.0, float(params.get("skirt_root_pin", 0.12)) * total)

    @classmethod
    def apply_defaults(cls, target, chain_segments=None) -> None:
        if chain_segments is None:
            chain_segments = max(1, min(8, int(getattr(target, "chain_segments", 2))))
        target.peak_weight = 0.90
        target.falloff_power = 1.15
        target.smooth_iterations = 2
        target.lock_registered_verts = True
        target.strength = 0.90
        target.speed = 1.0
        target.damping = 0.55
        target.inertia = 1.10
        target.idle_motion = 0.05
        if hasattr(target, "stiffness"):
            target.stiffness = 0.30
        if hasattr(target, "skirt_root_pin"):
            target.skirt_root_pin = 0.12
        if hasattr(target, "skirt_lift"):
            target.skirt_lift = 1.0
        if hasattr(target, "skirt_spin"):
            target.skirt_spin = 1.0
        if hasattr(target, "skirt_recovery"):
            target.skirt_recovery = 0.28

    @classmethod
    def _sector_records(cls, item):
        try:
            records = json.loads(getattr(item, "skirt_sectors_json", "") or "[]")
            if isinstance(records, list):
                return records
        except Exception:
            pass
        return []

    @classmethod
    def physical_items(cls, item):
        records = cls._sector_records(item)
        if not records:
            return (item,)
        return tuple(SkirtSector(item, rec) for rec in records)

    @classmethod
    def curtain_group_key(cls, item):
        gid = getattr(item, "skirt_group_id", "")
        return f"SKIRT:{gid}" if gid else None

    @classmethod
    def update_registered_region(cls, item, data):
        records = cls._sector_records(item)
        if not records:
            return
        from ....utils import world_vertex_positions
        from .operators import split_skirt_sectors

        obj_sel_map = {}
        for obj_name, v_indices in data.items():
            obj = bpy.data.objects.get(obj_name)
            if obj and obj.type == "MESH" and v_indices:
                obj_sel_map[obj] = (list(v_indices), world_vertex_positions(obj))
        new_sectors = split_skirt_sectors(obj_sel_map, len(records), getattr(item, "skirt_layout", "RING"))
        for rec, sec in zip(records, new_sectors):
            rec["vertices"] = sec
        item.skirt_sectors_json = json.dumps(records)

    @classmethod
    def compute_rig_geometry(cls, slot, pts_world, radius_scale: float = 1.15) -> dict:
        pts_np = np.asarray(pts_world, dtype=np.float64)
        z_vals = pts_np[:, 2]
        z_max, z_min = float(z_vals.max()), float(z_vals.min())
        height = max(0.02, z_max - z_min)

        upper = pts_np[z_vals >= z_max - 0.20 * height]
        lower = pts_np[z_vals <= z_min + 0.20 * height]
        head_np = upper.mean(axis=0) if len(upper) else pts_np[int(np.argmax(z_vals))]
        tail_np = lower.mean(axis=0) if len(lower) else pts_np[int(np.argmin(z_vals))]
        head = Vector((float(head_np[0]), float(head_np[1]), z_max))
        tail = Vector((float(tail_np[0]), float(tail_np[1]), z_min))
        if (tail - head).length < 0.01:
            tail = head + Vector((0.0, 0.0, -0.15))

        span = max(0.025, float(np.linalg.norm(pts_np.max(axis=0) - pts_np.min(axis=0))) * 0.35)
        n_segs = max(1, min(8, int(getattr(slot, "chain_segments", 2))))
        chain_pts = [head.lerp(tail, i / n_segs) for i in range(n_segs + 1)]
        return {
            "head": head,
            "tail": tail,
            "base_radius": span,
            "chain_pts": chain_pts,
        }

    @classmethod
    def compute_vertex_weights(cls, world_pts, bone_entry, b_params, other_bones=None):
        c_pts = bone_entry.get("chain_pts") or [bone_entry["head"], bone_entry["tail"]]
        eff_r = max(0.035, float(bone_entry["radius"]) * 1.65)
        return calculate_chain_polyline_weights(
            world_pts=world_pts,
            chain_pts=c_pts,
            eff_radius=eff_r,
            falloff_p=b_params.get("falloff_power", 1.15),
            peak_w=b_params.get("peak_weight", 0.90),
            stiffness=b_params.get("stiffness", 0.30),
            root_pin=b_params.get("skirt_root_pin", 0.12),
            blend_z_span=True,
        )

    @classmethod
    def compute_curtain_weights(cls, cand_pts, active_bns, resolved_bones):
        return _compute_skirt_curtain_weights(cand_pts, active_bns, resolved_bones)

    @classmethod
    def simulate_preview_step(
        cls, b_st, anim_vel, yaw_rate, roll_rate, side_sign, idx, t, sub_dt,
        stiff, damp, inertia, idle, speed, params
    ):
        if "authored_chain" in params:
            from ..hair_strand.ode import simulate_strand_nodes

            capsules = params.get("body_colliders") or []
            left_name = (params.get("skirt_left_thigh") or "").strip()
            right_name = (params.get("skirt_right_thigh") or "").strip()
            if left_name or right_name:
                preferred = {n for n in (left_name, right_name) if n}
                filtered = [c for c in capsules if c[0] in preferred]
                if filtered:
                    capsules = filtered

            spin = float(params.get("skirt_spin", 1.0))
            return simulate_strand_nodes(
                b_st,
                params["authored_chain"],
                anim_vel,
                t,
                sub_dt * 4,
                cls.pack_shader_motion_config(params),
                head_turn=Vector((roll_rate, 0.0, yaw_rate * max(0.2, spin))) * (sub_dt * 4),
                wide=True,
                colliders=None,
                capsules=capsules,
            )
        simulate_skirt_ode(params, b_st, anim_vel, t, sub_dt * 4, idx, cls.preview_max_disp_scale)
        return Vector(b_st.get("disp", (0.0, 0.0, 0.0)))

    @classmethod
    def simulate_preview_ode(cls, b_params, state, accel_vec, time_val, sub_dt, b_idx, max_disp):
        simulate_skirt_ode(b_params, state, accel_vec, time_val, sub_dt, b_idx, max_disp)

    @classmethod
    def eval_preview_vertex_disp(cls, w, w_arr, disp_vec, up_vec, right_vec, fwd_vec, b_params, extra):
        return eval_skirt_vertex_disp(w, w_arr, disp_vec, up_vec, right_vec, fwd_vec, b_params, extra)

    @classmethod
    def pack_shader_motion_config(cls, params: dict) -> dict:
        extra = cls.extract_extra_params(type("_S", (), params)())
        stiff_k = min(95.0, max(10.0, 28.0 * extra["hair_tension"]))
        damp_c = min(18.0, max(1.8, 4.2 * extra["hair_drag"]))
        return {
            "stiff_k": stiff_k,
            "damp_c": damp_c,
            "inertia": extra["hair_inertia"],
            "idle": extra["hair_wind"],
            "speed": 1.0,
            "whip": float(params.get("skirt_lift", 1.0)),
            "gravity": extra["gravity_factor"],
            "head_cancel": float(params.get("skirt_spin", 1.0)),
        }

    @classmethod
    def pack_shader_vertex_params(cls, params: dict) -> tuple:
        return (
            float(params.get("skirt_lift", 1.0)),
            float(params.get("skirt_spin", 1.0)),
            float(params.get("skirt_ring_spread", 0.45)) if params.get("skirt_limit_spread", False) else 0.0,
            float(params.get("skirt_recovery", 0.28)),
        )

    @classmethod
    def get_shader_motion_hlsl(cls) -> str:
        return SIMULATE_SKIRT_HLSL

    @classmethod
    def get_shader_vertex_hlsl(cls) -> str:
        return APPLY_SKIRT_HLSL

    @classmethod
    def remap_blend_buffer(cls, blend_buf_path, vertex_count, physics_mask, root_v_indices, target_game):
        return remap_blend_buffer_bones(blend_buf_path, vertex_count, physics_mask, root_v_indices, target_game)

    @classmethod
    def resolve_anchor_targets(cls, c_w, sign_x: float, bi: int, char_z_min: float, char_height: float, is_back_bone: bool = False):
        target_root_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2]) + 0.08], dtype=np.float64)
        target_aux_w = np.array([float(c_w[0]), float(c_w[1]), float(c_w[2]) + 0.18], dtype=np.float64)
        return target_root_w, target_aux_w, cls.shader_type_id
