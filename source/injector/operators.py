from ..bone.data import physical_bone_items
import bpy
import numpy as np
import shutil
import struct
import os
import math
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from ..utils import RIG_DEFAULT_NAME, ensure_object_visible, ensure_all_objects_in_object_mode, read_vertex_group_arrays
from ..simulation.engine import stop_physics_preview

from .ini_parser import (
    _clean_injected_lines,
    _find_position_buffers,
    backup_ini_file,
)
from .shared_runtime import (
    append_live_colliders_to_track,
    export_actor_anchors,
    export_body_collider_track,
    export_chain_frames,
    write_morph_frames,
)
from .native_skinning import export_skinning_overrides
from ..bone.data import get_bone_item
from ..bone.frames import authored_chains, morph_rest_frames
from ..bone.regions import (
    COINCIDENT_POSITION_TOLERANCE,
    REGISTERED_POSITION_TOLERANCE,
    PhysicsRegions,
)
from .buffer_io import (
    _read_buf_positions_np,
    _read_buf_positions_and_normals_np,
    _read_buf_positions,
    _find_best_transform_for_object,
    _export_physics_state_buf,
    _extract_body_colliders,
    _export_physics_config_json,
)
from .loader import (
    _load_physics_from_mod,
)

from .zzmi import (
    export_physics_motion_config_zzmi,
    export_vertex_physics_config_zzmi,
    inject_physics_zzmi,
)

from .srmi import (
    export_vertex_physics_config_srmi,
    inject_physics_srmi,
)


class XXMI_OT_apply_custom_physics(bpy.types.Operator):
    bl_idname = "object.xxmi_apply_custom_physics"
    bl_label = "모드에 물리 주입"
    bl_description = "현재 설정된 물리 가중치와 파라미터를 캐릭터 모드에 주입하여 인게임에서 동작하게 합니다"

    @classmethod
    def poll(cls, context):
        from ..core import weight_storage
        return any(weight_storage.has_any_xxmi_group(o) for o in bpy.data.objects)

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        target_mod_input = props.target_mod_dir.strip()
        target_game = getattr(props, "target_game", "ZZMI")

        if props.is_preview_running:
            stop_physics_preview(context)

        ensure_all_objects_in_object_mode(context)
        context.view_layer.update()
        from ..core.weight_state import require_current_weights
        try:
            require_current_weights(context, props)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        if not target_mod_input or not os.path.exists(target_mod_input):
            self.report({'ERROR'}, "모드 폴더 경로를 먼저 지정해주세요.")
            return {'CANCELLED'}

        # 1. 물리 가중치를 가진 모든 메쉬 오브젝트 수집 및 가중치 캐시 구축
        active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
        num_bones = max(1, len(active_bones))

        from ..bone.rig import get_rig_bone_info
        rig = props.anchor_obj or bpy.data.objects.get(RIG_DEFAULT_NAME) or bpy.data.objects.get("XXMI_Breast_Rig")
        bone_info = get_rig_bone_info(rig) if rig and rig.type == 'ARMATURE' else {}

        bone_heads_world = []
        bone_tails_world = []
        for bi in range(num_bones):
            bn = active_bones[bi] if bi < len(active_bones) else None
            info_b = bone_info.get(bn, {}) if bn else {}
            h = info_b.get("head")
            t = info_b.get("tail")
            if h is None and bi == 0 and "L" in bone_info:
                h = bone_info["L"].get("head")
                t = bone_info["L"].get("tail")
            elif h is None and bi == 1 and "R" in bone_info:
                h = bone_info["R"].get("head")
                t = bone_info["R"].get("tail")
            bone_heads_world.append(Vector(h) if h is not None else None)
            bone_tails_world.append(Vector(t) if t is not None else None)

        from ..core import weight_storage
        all_bone_vgs = {f"XXMI_{bn}" for bn in active_bones}
        target_vgs = all_bone_vgs | {"XXMI_Breast_L", "XXMI_Breast_R", "XXMI_Role_Rigid"}

        physics_objs = [
            o for o in bpy.data.objects
            if o.type == 'MESH' and any(weight_storage.has_group(o, vgn) for vgn in target_vgs)
        ]

        if not physics_objs:
            self.report({'ERROR'}, "등록된 물리 본 정점이 없습니다. 먼저 1패널에서 정점을 할당해주세요.")
            return {'CANCELLED'}

        regions = PhysicsRegions(props, active_bones)
        strict_match = bool(regions.restricted_columns or regions.rigid_by_object)
        direct_tolerance = REGISTERED_POSITION_TOLERANCE if strict_match else 0.0005
        seam_tolerance = COINCIDENT_POSITION_TOLERANCE if strict_match else 0.00004
        mesh_caches = []
        all_world_pts = []
        all_bone_weights = [[] for _ in range(num_bones)]
        all_rigid_weights = []

        for obj in physics_objs:
            ensure_object_visible(context, obj)
            n_verts = len(obj.data.vertices)
            if n_verts == 0:
                continue

            req_names = {}
            for bi, bn in enumerate(active_bones):
                vg_name = f"XXMI_{bn}"
                if weight_storage.has_group(obj, vg_name):
                    req_names[f"bone_{bi}"] = vg_name

            # 레거시 버텍스 그룹 호환
            if 0 < num_bones and "bone_0" not in req_names and weight_storage.has_group(obj, "XXMI_Breast_L"):
                req_names["bone_0"] = "XXMI_Breast_L"
            if 1 < num_bones and "bone_1" not in req_names and weight_storage.has_group(obj, "XXMI_Breast_R"):
                req_names["bone_1"] = "XXMI_Breast_R"

            if weight_storage.has_group(obj, "XXMI_Role_Rigid"):
                req_names["rigid"] = "XXMI_Role_Rigid"

            raw_weights = weight_storage.read_weights(obj, set(req_names.values()))
            zeros = np.zeros(n_verts, dtype=np.float32)

            w_bones_list, is_rigid = regions.mask(
                obj,
                [raw_weights.get(req_names.get(f"bone_{bi}", ""), zeros) for bi in range(num_bones)],
                raw_weights.get(req_names.get("rigid", ""), zeros),
            )
            is_rigid = is_rigid.astype(np.float32)

            co = np.empty(n_verts * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3).astype(np.float64)

            # 오브젝트 로컬 -> 월드 좌표 변환
            mw = np.array(obj.matrix_world, dtype=np.float64)
            co_h = np.column_stack([co, np.ones(n_verts, dtype=np.float64)])
            co_world = (co_h @ mw.T)[:, :3]

            # 메쉬 전체 정점을 통합 월드 좌표계에 등록 (가중치 0.0 정점 포함)
            # 0.0 정점을 포함해야 버퍼 매칭 시 외곽 경계선 주변 체간부로 가중치가 무단 번지는 현상을 100% 원천 차단
            all_world_pts.append(co_world)
            for bi in range(num_bones):
                all_bone_weights[bi].append(w_bones_list[bi])
            all_rigid_weights.append(is_rigid)

            active_any = (is_rigid > 0.5)
            for wb in w_bones_list:
                active_any = active_any | (wb > 1e-5)
            weighted = np.nonzero(active_any)[0]
            if len(weighted) < 10:
                sample_idx = np.linspace(0, n_verts - 1, min(300, n_verts)).astype(np.int64)
            else:
                n_sample = min(300, len(weighted))
                sample_idx = weighted[np.linspace(0, len(weighted) - 1, n_sample).astype(np.int64)]
            sample_obj = [Vector(p) for p in co[sample_idx].tolist()]

            mesh_caches.append({
                "obj": obj,
                "sample_obj": sample_obj,
                "world": co_world,
                "w_bones_list": w_bones_list,
                "is_rigid": is_rigid,
            })

        if not all_world_pts:
            self.report({'ERROR'}, "물리 가중치가 계산되지 않았습니다. 먼저 3패널에서 [본 & 강체 가중치 자동 계산 & 블렌딩]을 진행해주세요.")
            return {'CANCELLED'}

        unified_world_pts = np.vstack(all_world_pts)
        unified_bone_weights = [np.concatenate(all_bone_weights[bi]) for bi in range(num_bones)]
        unified_rigid_weights = np.concatenate(all_rigid_weights)
        if not any(np.any(weights > 1e-5) for weights in unified_bone_weights):
            self.report({'ERROR'}, "먼저 물리 웨이트를 계산하거나 직접 할당해주세요.")
            return {'CANCELLED'}

        # 블렌더 월드 정점 기반 통합 KD-Tree 구축
        kd_unified = KDTree(len(unified_world_pts))
        for vi, p in enumerate(unified_world_pts):
            kd_unified.insert(Vector(p), vi)
        kd_unified.balance()

        global_peak_weight = 0.0
        for wb in unified_bone_weights:
            if len(wb) > 0:
                global_peak_weight = max(global_peak_weight, float(wb.max()))
        if global_peak_weight < 0.05:
            global_peak_weight = 1.0

        # 2. 대상 INI 파일 수집
        ini_files = []
        if os.path.isfile(target_mod_input) and target_mod_input.lower().endswith('.ini'):
            ini_files.append(target_mod_input)
        elif os.path.isdir(target_mod_input):
            for root, dirs, files in os.walk(target_mod_input):
                for f in files:
                    if f.lower().endswith('.ini'):
                        ini_files.append(os.path.join(root, f))

        if not ini_files:
            self.report({'ERROR'}, "지정된 경로에서 .ini 파일을 찾을 수 없습니다.")
            return {'CANCELLED'}

        total_injected_buffers = 0
        total_modified_inis = 0

        try:
            world_morph_frames = morph_rest_frames(props, active_bones)
            world_chains = authored_chains(props, active_bones)
            chain_counts = {name: len(segments) for name, (segments, _) in world_chains.items()}
            from ..core import get_bone_plugin
            chain_nodes = any(
                get_bone_plugin(get_bone_item(props, name).bone_type).shader_chain_motion_call
                for name in chain_counts
            )
            native_roots = {i: world_chains[name][1][0] for i, name in enumerate(active_bones) if name in world_chains}
            support_groups = {}
            for i in native_roots:
                part = get_bone_item(props, active_bones[i])
                owner = getattr(part, "region_owner", part)
                support_groups[i] = owner.name
            disable_native = [i for i in native_roots if not get_bone_item(props, active_bones[i]).preserve_native_skinning]
            native_peaks = [get_bone_item(props, name).peak_weight for name in active_bones]
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        for ini_path in ini_files:
            mod_folder = os.path.dirname(ini_path)

            pos_buffers = _find_position_buffers(ini_path)
            if not pos_buffers:
                continue

            # INI 구문 기반 SRMI / ZZMI 자동 감지 보정
            effective_game = target_game
            try:
                with open(ini_path, 'r', encoding='utf-8', errors='ignore') as f_chk:
                    ini_raw_low = f_chk.read().lower()
                if "\\srmi\\" in ini_raw_low:
                    effective_game = 'SRMI'
                    props.target_game = 'SRMI'
                elif "\\zzmi\\" in ini_raw_low:
                    effective_game = 'ZZMI'
                    props.target_game = 'ZZMI'
            except Exception:
                pass

            # 3. .ini 파일 백업 (영구 원본 + 타임스탬프 백업)
            backup_ini_file(ini_path)

            # 4. CustomPhysics 서브폴더 생성
            custom_physics_dir = os.path.join(mod_folder, "CustomPhysics")
            os.makedirs(custom_physics_dir, exist_ok=True)

            # 5. 파라미터 및 본 메타데이터 JSON 내보내기
            _export_physics_config_json(custom_physics_dir, props, context)

            from .ini_parser import _parse_ini_sections, _clean_injected_lines
            try:
                with open(ini_path, 'r', encoding='utf-8', errors='ignore') as f_ini:
                    c_lines, _ = _clean_injected_lines(f_ini.readlines())
                    ini_sections = _parse_ini_sections(c_lines)
            except Exception:
                ini_sections = {}

            res_to_filename = {}
            for s_name, s_lines in ini_sections.items():
                if s_name.lower().startswith('resource') and not s_name.lower().startswith('resourcecustomphysics'):
                    for l in s_lines:
                        parts = l.split('=', 1)
                        if len(parts) == 2 and parts[0].strip().lower() == 'filename':
                            res_to_filename[s_name.lower()] = parts[1].strip()

            matched_in_ini = []
            buf_strides = {}
            custom_blend_map = {}
            skinning_bindings = {}
            ini_buf_records = {}
            world_colliders = []
            if world_chains:
                from ..collider.data import collider_specs
                from ..core.hair_colliders import MAX_COLLIDERS

                # 1. 수동 배치한 신체 충돌 캡슐을 최우선 충돌 구체(축 샘플링)로 변환
                for spec in collider_specs(props):
                    s_w = spec["start_world"]
                    e_w = spec["end_world"]
                    r_w = float(spec["radius"])
                    seg_len = float(np.linalg.norm(e_w - s_w))
                    n_samples = 1 if seg_len < max(0.02, r_w * 0.6) else (3 if seg_len > r_w * 2.4 else 2)
                    for si in range(n_samples):
                        t_s = 0.5 if n_samples == 1 else si / float(n_samples - 1)
                        pt = s_w * (1.0 - t_s) + e_w * t_s
                        world_colliders.append((float(pt[0]), float(pt[1]), float(pt[2]), r_w))

                # 2. 남은 슬롯에 자동 헤어-바디 충돌 구체 추가
                if getattr(props, "enable_hair_body_collision", True) and len(world_colliders) < MAX_COLLIDERS:
                    from ..core.hair_colliders import fit_hair_colliders
                    auto_cols = fit_hair_colliders(context, props, world_chains)
                    world_colliders.extend(auto_cols[: max(0, MAX_COLLIDERS - len(world_colliders))])
                world_colliders = world_colliders[:MAX_COLLIDERS]

            def _resolve_blend_file(b_sec):
                for ln in ini_sections.get(b_sec, []):
                    parts = ln.split('=', 1)
                    if len(parts) != 2:
                        continue
                    k = parts[0].strip().lower()
                    if k in ('vb2', r'resource\srmi\blendbuffer'):
                        res_ref = parts[1].strip().replace("ref ", "").replace("copy ", "").strip().lower()
                        bfname = res_to_filename.get(res_ref)
                        if bfname:
                            bpath = os.path.join(mod_folder, bfname)
                            if os.path.isfile(bpath):
                                return bpath
                return None

            for item in pos_buffers:
                if len(item) >= 8:
                    idx, res_name, raw_fname, buf_v_count, norm_path, blend_sec, draw_sec, buf_stride = item[:8]
                    buf_path = norm_path
                elif len(item) == 7:
                    idx, res_name, raw_fname, buf_v_count, norm_path, blend_sec, draw_sec = item
                    buf_path = norm_path
                    buf_stride = 40
                else:
                    idx, res_name, raw_fname, blend_sec, draw_sec = item
                    buf_path = os.path.join(mod_folder, raw_fname)
                    buf_stride = 40
                buf_strides[idx] = buf_stride
                orig_blend_file = _resolve_blend_file(blend_sec)

                if not os.path.exists(buf_path):
                    continue

                buf_np, buf_norm = _read_buf_positions_and_normals_np(buf_path, stride=buf_stride)
                n_buf = len(buf_np)
                if n_buf == 0:
                    continue

                kd_buf = KDTree(n_buf)
                for vi, p in enumerate(buf_np):
                    kd_buf.insert(Vector(p), vi)
                kd_buf.balance()

                # 버퍼와 가장 잘 매칭되는 블렌더 메쉬 탐색
                best_cache = None
                best_mat = None
                best_score = float('inf')

                for mcache in mesh_caches:
                    mat, score = _find_best_transform_for_object(kd_buf, mcache["sample_obj"], mcache["obj"])
                    if score < best_score:
                        best_score = score
                        best_mat = mat
                        best_cache = mcache
                    if score < 1e-4:
                        break

                if best_score > 0.10:
                    ini_buf_records[idx] = {
                        "idx": idx,
                        "raw_fname": raw_fname,
                        "draw_sec": draw_sec,
                        "buf_np": buf_np,
                        "buf_in_world": None,
                        "buf_to_world_mat": None,
                        "world_to_buf_mat": None,
                        "eligible_mask": None,
                        "blend_file": orig_blend_file,
                        "has_physics": False,
                    }
                    matched_in_ini.append((idx, res_name, raw_fname, n_buf, False, 0, 0, blend_sec, draw_sec))
                    continue

                # KD-Tree 기반 정점 가중치 보간 (통합 KD-Tree 활용)
                # best_mat는 오브젝트 로컬 좌표(co) -> 버퍼 좌표(buf_np) 변환 행렬이므로,
                # 버퍼 좌표(buf_np) -> 블렌더 월드 좌표(co_world) 변환은 matrix_world @ best_mat.inverted()
                obj_mw = best_cache["obj"].matrix_world
                buf_to_world_mat = obj_mw @ best_mat.inverted()
                world_to_buf_mat = best_mat @ obj_mw.inverted()
                bw_mat_np = np.array(buf_to_world_mat, dtype=np.float64)
                buf_h = np.column_stack([buf_np, np.ones(n_buf, dtype=np.float64)])
                buf_in_world = (buf_h @ bw_mat_np.T)[:, :3]

                w_out_list = [np.zeros(n_buf, dtype=np.float32) for _ in range(num_bones)]
                rig_out = np.zeros(n_buf, dtype=np.float32)

                best_world = best_cache.get("world")
                best_w_bones = best_cache.get("w_bones_list")
                best_is_rigid = best_cache.get("is_rigid")
                n_best = len(best_world) if best_world is not None else 0
                direct_match_count = 0
                interpolated = np.zeros(n_buf, dtype=bool)

                for vi in range(n_buf):
                    # 1:1 정점 인덱스 매칭이 성립하는 경우(거리 0.5mm 이내), KD-Tree 동일 좌표 모호성 없이 원본 정점 가중치 직접 복사
                    if vi < n_best:
                        dx = float(buf_in_world[vi, 0] - best_world[vi, 0])
                        dy = float(buf_in_world[vi, 1] - best_world[vi, 1])
                        dz = float(buf_in_world[vi, 2] - best_world[vi, 2])
                        if (dx * dx + dy * dy + dz * dz) <= direct_tolerance ** 2:
                            for bi in range(num_bones):
                                w_out_list[bi][vi] = best_w_bones[bi][vi]
                            rig_out[vi] = best_is_rigid[vi]
                            direct_match_count += 1
                            continue

                    pt = Vector(buf_in_world[vi])
                    res = kd_unified.find(pt)
                    if res is not None and res[0] is not None:
                        near_p, near_idx, near_d = res
                        if near_d < 0.015:  # 1.5cm 이내 정점만 가중치 매칭
                            is_near_rigid = (unified_rigid_weights[near_idx] > 0.5)
                            if near_d < 0.0008 or is_near_rigid:  # 0.8mm 이내 또는 강체 정점 (강체는 주변 소프트 정점과 절대 블렌딩 금지)
                                for bi in range(num_bones):
                                    w_out_list[bi][vi] = unified_bone_weights[bi][near_idx]
                                rig_out[vi] = unified_rigid_weights[near_idx]
                            else:
                                hits = kd_unified.find_range(pt, 0.005)
                                if hits:
                                    interpolated[vi] = True
                                    inv_d_sum = sum(1.0 / max(h[2], 1e-5) for h in hits)
                                    for bi in range(num_bones):
                                        w_out_list[bi][vi] = sum(unified_bone_weights[bi][h[1]] * (1.0 / max(h[2], 1e-5)) for h in hits) / inv_d_sum
                                    rig_out[vi] = 1.0 if any(unified_rigid_weights[h[1]] > 0.5 for h in hits) else 0.0
                                else:
                                    for bi in range(num_bones):
                                        w_out_list[bi][vi] = unified_bone_weights[bi][near_idx]
                                    rig_out[vi] = unified_rigid_weights[near_idx]

                        if strict_match and near_d > REGISTERED_POSITION_TOLERANCE:
                            for bi in regions.restricted_columns:
                                w_out_list[bi][vi] = 0.0
                            if regions.rigid_by_object:
                                rig_out[vi] = 0.0

                # Normalize overlap introduced by interpolation. Keep authored direct weights.
                sum_w = sum(w_out_list)
                overlap_mask = interpolated & (sum_w > global_peak_weight) & (rig_out < 0.5)
                if np.any(overlap_mask):
                    scale = global_peak_weight / np.maximum(1e-5, sum_w[overlap_mask])
                    for bi in range(num_bones):
                        w_out_list[bi][overlap_mask] *= scale

                # 2. .ib 인덱스 버퍼 기반 삼각망 찢어짐(Tearing) 완화 (Boundary Gradient Taper):
                #    1:1 정점 매칭된 메쉬는 rebake_mesh_weights_from_rig에서 이미 양방향 테이퍼 및 다층 BVH 등각 동기화가 완료되었으므로,
                #    외부 재토폴로지 버퍼(1:1 매칭 비율 < 90%)인 경우에만 보조 IB 테이퍼를 수행합니다.
                if direct_match_count < n_buf * 0.90:
                    ib_candidates = [
                        os.path.splitext(buf_path)[0] + ".ib",
                        os.path.join(mod_folder, raw_fname.replace("Position.buf", ".ib")),
                        os.path.join(mod_folder, raw_fname.replace("Position", ".ib")),
                    ]
                    base_stem = os.path.splitext(raw_fname)[0].replace("Position", "").replace("Blend", "").replace("TexCoord", "").lower()
                    for root, _, files in os.walk(mod_folder):
                        for f in files:
                            if f.lower().endswith('.ib'):
                                f_stem = os.path.splitext(f)[0].lower()
                                if base_stem in f_stem or f_stem in base_stem:
                                    p_cand = os.path.join(root, f)
                                    if p_cand not in ib_candidates:
                                        ib_candidates.append(p_cand)

                    all_tris_list = []
                    for p_ib in ib_candidates:
                        if os.path.exists(p_ib):
                            try:
                                with open(p_ib, 'rb') as f_ib:
                                    ib_raw = f_ib.read()
                                ib_tris = np.frombuffer(ib_raw, dtype=np.uint32)
                                if len(ib_tris) == 0 or ib_tris.max() >= n_buf:
                                    ib_tris = np.frombuffer(ib_raw, dtype=np.uint16)
                                if len(ib_tris) >= 3 and ib_tris.max() < n_buf:
                                    all_tris_list.append(ib_tris.reshape(-1, 3))
                            except Exception:
                                pass

                    if all_tris_list:
                        tris = np.vstack(all_tris_list)
                        adj_buf = [[] for _ in range(n_buf)]
                        for t0, t1, t2 in tris:
                            adj_buf[t0].append(t1); adj_buf[t0].append(t2)
                            adj_buf[t1].append(t0); adj_buf[t1].append(t2)
                            adj_buf[t2].append(t0); adj_buf[t2].append(t1)

                        from ..core import get_bone_plugin
                        for bi_t, w_arr in enumerate(w_out_list):
                            if bi_t in regions.restricted_columns:
                                continue
                            btype_t = getattr(physical_bone_items(props)[bi_t], "bone_type", "MORPH") if bi_t < len(physical_bone_items(props)) else "MORPH"
                            max_edge_diff = get_bone_plugin(btype_t).ib_taper_max_diff
                            # 고립된 단일 정점 가시(Spike) 선행 제거
                            active_b = np.nonzero((w_arr > 0.01) & (rig_out < 0.5))[0]
                            for vi in active_b:
                                nbrs = adj_buf[vi]
                                if nbrs and max(w_arr[nb] for nb in nbrs) < 0.002:
                                    w_arr[vi] = 0.0
                            for _ in range(3):
                                active_b = np.nonzero((w_arr > 0.01) & (rig_out < 0.5))[0]
                                for vi in active_b:
                                    nbrs = adj_buf[vi]
                                    if not nbrs:
                                        continue
                                    min_nb = min(w_arr[nb] for nb in nbrs)
                                    diff = w_arr[vi] - min_nb
                                    if diff > max_edge_diff:
                                        w_arr[vi] -= (diff - max_edge_diff) * 0.40

                # 3. [절대 최종 단계]: Position.buf 내 모든 동일 위치(UV 심/하드 엣지 분리점) 100% 완전 동기화
                # 3DMigoto 버퍼 상의 분리 정점(Coincident Vertices) 가중치 불일치로 인한 구멍 및 찢어짐 원천 차단
                kd_co = KDTree(n_buf)
                for vi, p in enumerate(buf_np):
                    kd_co.insert(Vector(p), vi)
                kd_co.balance()

                parent = list(range(n_buf))
                def find_p(i):
                    path = []
                    while parent[i] != i:
                        path.append(i)
                        i = parent[i]
                    for node in path:
                        parent[node] = i
                    return i
                def union_p(i, j):
                    pi, pj = find_p(i), find_p(j)
                    if pi != pj:
                        parent[pi] = pj

                active_any_buf = (rig_out > 0.0001)
                for wb in w_out_list:
                    active_any_buf = active_any_buf | (wb > 0.0001)
                active_buf_idx = np.nonzero(active_any_buf)[0]

                for vi in active_buf_idx:
                    hits = kd_co.find_range(Vector(buf_np[vi]), seam_tolerance)
                    for _, hit_k, _ in hits:
                        union_p(vi, hit_k)

                co_groups_map = {}
                for vi in range(n_buf):
                    root = find_p(vi)
                    co_groups_map.setdefault(root, []).append(vi)

                for root, g_list in co_groups_map.items():
                    if len(g_list) > 1 and any(active_any_buf[v] for v in g_list):
                        has_rigid = any(rig_out[v] > 0.5 for v in g_list)
                        if has_rigid:
                            # 강체 정점이 포함된 동일 좌표 그룹은 강체 가중치를 우선 동기화하되, 연질 정점의 rig_out 플래그는 보존
                            rigid_v = [v for v in g_list if rig_out[v] > 0.5][0]
                            for v in g_list:
                                for bi in range(num_bones):
                                    w_out_list[bi][v] = w_out_list[bi][rigid_v]
                        else:
                            max_rig = max(float(rig_out[v]) for v in g_list)
                            max_w = [max(float(w_out_list[bi][v]) for v in g_list) for bi in range(num_bones)]
                            for v in g_list:
                                rig_out[v] = max_rig
                                for bi in range(num_bones):
                                    w_out_list[bi][v] = max_w[bi]

                max_bone_weights = [float(wb.max()) for wb in w_out_list]
                has_physics = any(mw > 0.001 for mw in max_bone_weights) or (float(rig_out.max()) > 0.001)

                if has_physics:
                    if disable_native and any(np.any(w_out_list[i] > 1e-4) for i in disable_native):
                        try:
                            skinning_bindings.update(export_skinning_overrides(
                                custom_physics_dir, idx, effective_game, blend_sec, ini_sections,
                                res_to_filename, buf_in_world, w_out_list, native_peaks,
                                native_roots, disable_native, support_groups,
                            ))
                        except (OSError, ValueError) as error:
                            self.report({'ERROR'}, f"헤어 바닐라 웨이트 설정 적용 실패: {error}")
                            return {'CANCELLED'}
                    # CustomPhysicsMap_{idx}.buf 바이너리 빌드 (stride: (num_bones + 1) * 4)
                    map_cols = [*w_out_list, rig_out]
                    map_bytes = np.column_stack(map_cols).astype('<f4').tobytes()
                    map_buf_path = os.path.join(custom_physics_dir, f"CustomPhysicsMap_{idx}.buf")
                    with open(map_buf_path, 'wb') as f:
                        f.write(map_bytes)

                    # 슬롯별(본 0 ~ 본 N-1) 독립 신체 앵커 정점 탐색 (가중치 0.0인 순수 비물리 정점만 허용하여 자기 피드백 차단)
                    # 또한 .ini에서 주석 처리된(;drawindexed) 비활성 서브메쉬 정점이 앵커로 선택되지 않도록 활성 IB 정점 우선 필터링
                    non_phys_mask = (sum(w_out_list) < 0.0001) & (rig_out < 0.5)
                    if not np.any(non_phys_mask):
                        non_phys_mask = (sum(w_out_list) < 0.01)

                    active_ib_mask = np.zeros(n_buf, dtype=bool)
                    try:
                        with open(ini_path, 'r', encoding='utf-8', errors='ignore') as f_ini_chk:
                            ini_sec_map = {}
                            cur_s = None
                            for ln in f_ini_chk:
                                ls = ln.strip()
                                if ls.startswith('[') and ls.endswith(']'):
                                    cur_s = ls[1:-1].strip()
                                    ini_sec_map[cur_s] = []
                                elif cur_s:
                                    ini_sec_map[cur_s].append(ls)
                        res_ib_map = {}
                        for s_nm, s_lns in ini_sec_map.items():
                            if s_nm.lower().startswith('resource'):
                                for sl in s_lns:
                                    if '=' in sl and sl.split('=', 1)[0].strip().lower() == 'filename':
                                        fn = sl.split('=', 1)[1].strip()
                                        if fn.lower().endswith('.ib'):
                                            res_ib_map[s_nm.lower()] = os.path.join(mod_folder, fn)
                        draw_s_lns = ini_sec_map.get(draw_sec, [])
                        cur_ib_file = None
                        for sl in draw_s_lns:
                            if not sl or sl.startswith(';'):
                                continue
                            s_low = sl.lower()
                            if s_low.startswith('ib ') or s_low.startswith('ib='):
                                r_ib = sl.split('=', 1)[1].strip().lower()
                                for pfx in ('ref ', 'copy '):
                                    if r_ib.startswith(pfx):
                                        r_ib = r_ib[len(pfx):].strip()
                                cur_ib_file = res_ib_map.get(r_ib)
                            elif s_low.startswith('drawindexed') and cur_ib_file and os.path.exists(cur_ib_file):
                                rhs_d = sl.split('=', 1)[1].strip() if '=' in sl else ''
                                d_parts = [p.strip() for p in rhs_d.split(',')]
                                if len(d_parts) >= 2 and d_parts[0].isdigit() and d_parts[1].isdigit():
                                    idx_cnt = int(d_parts[0])
                                    idx_off = int(d_parts[1])
                                    ib_arr = np.fromfile(cur_ib_file, dtype=np.uint32)
                                    if len(ib_arr) == 0 or ib_arr.max() >= n_buf:
                                        ib_arr = np.fromfile(cur_ib_file, dtype=np.uint16)
                                    sub_ib = ib_arr[idx_off:idx_off + idx_cnt]
                                    valid_ib = sub_ib[sub_ib < n_buf]
                                    if len(valid_ib) > 0:
                                        active_ib_mask[valid_ib] = True
                    except Exception:
                        pass

                    if np.any(non_phys_mask & active_ib_mask):
                        non_phys_mask = non_phys_mask & active_ib_mask

                    char_z_min = min(float(unified_world_pts[:, 2].min()), float(buf_in_world[:, 2].min()))
                    char_z_max = max(float(unified_world_pts[:, 2].max()), float(buf_in_world[:, 2].max()))
                    char_height = max(0.20, char_z_max - char_z_min)

                    root_indices = []

                    for bi in range(num_bones):
                        root_idx = 0
                        aux_idx = 0
                        wb = w_out_list[bi]
                        b_head_w = bone_heads_world[bi] if bi < len(bone_heads_world) else None
                        b_tail_w = bone_tails_world[bi] if bi < len(bone_tails_world) else None

                        if b_head_w is not None:
                            c_w = np.array([b_head_w.x, b_head_w.y, b_head_w.z], dtype=np.float64)
                        elif (wb > 0.05).any():
                            c_w = buf_in_world[wb > 0.05].mean(axis=0)
                        elif wb.max() > 1e-4:
                            c_w = buf_in_world[wb.argmax()]
                        else:
                            c_w = buf_in_world.mean(axis=0)

                        from ..core import get_bone_plugin
                        from ..bone.data import get_bone_params

                        btype_str = getattr(physical_bone_items(props)[bi], "bone_type", "MORPH") if bi < len(physical_bone_items(props)) else "MORPH"
                        bn_cur = active_bones[bi] if bi < len(active_bones) else f"Bone_{bi}"
                        b_params = get_bone_params(props, bn_cur)
                        sign_x = 1.0 if float(c_w[0]) >= 0.0 else -1.0
                        is_back_bone = (b_head_w is not None and b_tail_w is not None and (b_tail_w.y - b_head_w.y) > 0.005)

                        plugin = get_bone_plugin(btype_str)
                        target_root_w, target_aux_w, anchor_btype = plugin.resolve_anchor_targets(
                            c_w, sign_x, bi, char_z_min, char_height, is_back_bone=is_back_bone
                        )
                        btype_id = plugin.resolve_shader_type_id(b_params, is_pelvis_fallback=(anchor_btype == 1))
                        if bn_cur in world_chains:
                            _, nodes = world_chains[bn_cur]
                            target_root_w = nodes[0]
                            target_aux_w = nodes[0] - 0.15 * (nodes[1] - nodes[0])

                        dists_root = np.linalg.norm(buf_in_world - target_root_w, axis=1)
                        dists_root[~non_phys_mask] = np.inf
                        if np.isfinite(dists_root).any():
                            root_idx = int(dists_root.argmin())

                        dists_aux = np.linalg.norm(buf_in_world - target_aux_w, axis=1)
                        dists_aux[~non_phys_mask] = np.inf
                        if np.isfinite(dists_aux).any():
                            aux_idx = int(dists_aux.argmin())
                        else:
                            aux_idx = root_idx

                        # 수동 지정된 뿌리 기준 정점 3개가 있으면 최우선으로 매칭
                        if b_params.get("root_anchor_mode") == "MANUAL":
                            a_mesh = b_params.get("root_anchor_mesh")
                            a_verts = b_params.get("root_anchor_vertices", (-1, -1, -1))
                            if (
                                a_mesh is not None
                                and a_mesh.type == "MESH"
                                and len(a_verts) == 3
                                and all(0 <= vi < len(a_mesh.data.vertices) for vi in a_verts)
                            ):
                                m_pts = [np.array(a_mesh.matrix_world @ a_mesh.data.vertices[vi].co, dtype=np.float64) for vi in a_verts]
                                m_root = int(np.linalg.norm(buf_in_world - m_pts[0], axis=1).argmin())
                                m_aux = int(np.linalg.norm(buf_in_world - m_pts[1], axis=1).argmin())
                                root_idx = m_root
                                aux_idx = m_aux if m_aux != m_root else int(np.linalg.norm(buf_in_world - m_pts[2], axis=1).argmin())

                        root_indices.append((root_idx, aux_idx, btype_id, sign_x))

                    # 두부 추적(고개 각속도)을 요구하는 본 플러그인이 있는 경우 추적 정점(Left/Right + Forehead) 도출
                    track_mask = [
                        getattr(get_bone_plugin(get_bone_params(props, bn).get("bone_type", "MORPH")), "requires_head_tracking", False)
                        for bn in active_bones
                    ]
                    needs_head_tracking = any(track_mask)
                    head_track_info = None
                    rest_roots = [buf_np[r[0]][:3].tolist() for r in root_indices]
                    rest_tips = []
                    for bi_t, r_tup in enumerate(root_indices):
                        r0_pos = buf_np[r_tup[0]][:3]
                        bw_t = w_out_list[bi_t] if bi_t < len(w_out_list) else np.zeros(len(buf_np))
                        bw_max = float(bw_t.max()) if len(bw_t) > 0 else 0.0
                        if bw_max > 0.05:
                            tip_mask = bw_t >= bw_max * 0.85
                            tip_pos = buf_np[tip_mask, :3].mean(axis=0).tolist()
                        else:
                            tip_pos = [float(r0_pos[0]), float(r0_pos[1]), float(r0_pos[2] - 0.8)]
                        rest_tips.append(tip_pos)

                    for bone_index, name in enumerate(active_bones):
                        if name in world_chains:
                            _, nodes = world_chains[name]
                            rest_roots[bone_index] = list(world_to_buf_mat @ Vector(nodes[0]))
                            rest_tips[bone_index] = list(world_to_buf_mat @ Vector(nodes[-1]))

                    if needs_head_tracking and len(buf_np) > 0:
                        track_r_indices = [r[0] for bi_h, r in enumerate(root_indices) if bi_h < len(track_mask) and track_mask[bi_h]]
                        left_cands = [r[0] for bi_h, r in enumerate(root_indices) if bi_h < len(track_mask) and track_mask[bi_h] and buf_in_world[r[0]][0] >= -0.01]
                        right_cands = [r[0] for bi_h, r in enumerate(root_indices) if bi_h < len(track_mask) and track_mask[bi_h] and buf_in_world[r[0]][0] < 0.01]
                        idx_L = left_cands[0] if left_cands else track_r_indices[0]
                        idx_R = right_cands[0] if right_cands else track_r_indices[-1]

                        rL_pos = buf_np[idx_L]
                        rR_pos = buf_np[idx_R]
                        z_min = min(rL_pos[2], rR_pos[2]) - 0.20
                        forehead_cands = np.where((np.abs(buf_np[:, 0]) < 0.035) & (buf_np[:, 2] > z_min))[0]
                        if len(forehead_cands) > 0:
                            idx_F = int(forehead_cands[buf_np[forehead_cands, 1].argmin()])
                        else:
                            idx_F = int(idx_L)

                        head_track_info = {
                            "has_head_tracking": True,
                            "head_track_l": int(idx_L),
                            "head_track_r": int(idx_R),
                            "head_track_f": int(idx_F),
                            "head_rest_l": buf_np[idx_L][:3].tolist(),
                            "head_rest_r": buf_np[idx_R][:3].tolist(),
                            "head_rest_f": buf_np[idx_F][:3].tolist(),
                        }

                    # 바닐라 헤어 차동 센서 (두부 고정 이동/스쿠터에서도 바닐라 앞머리/뒷머리/옆머리 움직임 감지)
                    vanilla_sensors = None
                    if np.any(non_phys_mask) and len(buf_np) > 0:
                        non_phys_indices = np.where(non_phys_mask)[0]
                        coords = buf_np[non_phys_mask]

                        z_max = float(coords[:, 2].max())
                        head_box = (coords[:, 2] > z_max - 0.12) & (np.abs(coords[:, 0]) < 0.04) & (coords[:, 1] < 0.05) & (coords[:, 1] > -0.05)
                        if head_box.any():
                            sub = np.where(head_box)[0]
                            best_h = sub[np.linalg.norm(coords[sub, :2], axis=1).argmin()]
                        else:
                            best_h = coords[:, 2].argmax()
                        s_head_idx = int(non_phys_indices[best_h])

                        z_head_min = z_max - 0.40
                        head_z = coords[:, 2] > z_head_min
                        if not np.any(head_z):
                            head_z = np.ones(len(coords), dtype=bool)
                        head_sub = np.where(head_z)[0]

                        best_f = head_sub[coords[head_sub, 1].argmin()]
                        s_front_idx = int(non_phys_indices[best_f])

                        best_b = head_sub[coords[head_sub, 1].argmax()]
                        s_back_idx = int(non_phys_indices[best_b])

                        best_l = head_sub[coords[head_sub, 0].argmin()]
                        s_left_idx = int(non_phys_indices[best_l])

                        best_r = head_sub[coords[head_sub, 0].argmax()]
                        s_right_idx = int(non_phys_indices[best_r])

                        vanilla_sensors = {
                            "head_idx": s_head_idx,
                            "front_idx": s_front_idx,
                            "back_idx": s_back_idx,
                            "left_idx": s_left_idx,
                            "right_idx": s_right_idx,
                            "head_rest": buf_np[s_head_idx][:3].tolist(),
                            "front_rest": buf_np[s_front_idx][:3].tolist(),
                            "back_rest": buf_np[s_back_idx][:3].tolist(),
                            "left_rest": buf_np[s_left_idx][:3].tolist(),
                            "right_rest": buf_np[s_right_idx][:3].tolist(),
                        }

                    # 런타임 물리 상태 버퍼 초기화
                    _export_physics_state_buf(custom_physics_dir, idx, num_bones, track_object_frame=(effective_game == "ZZMI" or (effective_game == "SRMI" and chain_nodes)), chain_nodes=chain_nodes)
                    eligible_anchors = non_phys_mask & (sum(w_out_list) < 1e-4) & (rig_out < 0.5)
                    head_eligible = None
                    if chain_nodes and needs_head_tracking:
                        tracked_roots = np.array([buf_in_world[r[0]] for r, track in zip(root_indices, track_mask) if track])
                        center = tracked_roots.mean(axis=0)
                        head_eligible = (
                            (buf_in_world[:, 2] >= center[2] - 0.08)
                            & (np.linalg.norm(buf_in_world - center, axis=1) <= 0.23)
                        )
                    # Non-physics vertices retain the original weights in the ON buffer.
                    bound_skins = {stem for (section, _, _), (_, stem, _) in skinning_bindings.items()
                                   if section == blend_sec.lower() and stem.startswith(f"CustomPhysicsNativeSkin_{idx}_")}
                    blend_file = orig_blend_file
                    if len(bound_skins) == 1:
                        blend_file = os.path.join(custom_physics_dir, next(iter(bound_skins)) + ".buf")
                    export_actor_anchors(custom_physics_dir, idx, buf_np[:, :3], eligible_anchors, head_eligible, blend_file)
                    if world_chains:
                        export_chain_frames(
                            custom_physics_dir, idx, active_bones, world_chains,
                            world_to_buf_mat, props, colliders=world_colliders,
                        )
                    if world_morph_frames:
                        write_morph_frames(custom_physics_dir, idx, active_bones, world_morph_frames, world_to_buf_mat)

                    # 공용 런타임이 읽을 게임별 물리 설정을 저장합니다.
                    bone_types_list = [r[2] for r in root_indices]
                    if effective_game == 'SRMI':
                        export_vertex_physics_config_srmi(custom_physics_dir, idx, n_buf, props, global_peak_weight, root_indices, rest_roots=rest_roots, rest_tips=rest_tips, chain_counts=chain_counts)
                    else:
                        export_physics_motion_config_zzmi(custom_physics_dir, idx, root_indices, props, head_track_info=head_track_info, rest_roots=rest_roots, rest_tips=rest_tips, vanilla_sensors=vanilla_sensors, chain_counts=chain_counts)
                        export_vertex_physics_config_zzmi(custom_physics_dir, idx, n_buf, props, global_peak_weight, bone_types=bone_types_list, rest_roots=rest_roots)

                    # 본 플러그인이 커스텀 Blend 버퍼(vb2) 재매핑을 요구하는 경우 플러그인에 위임
                    remap_plugins = [
                        get_bone_plugin(get_bone_params(props, bn).get("bone_type", "MORPH"))
                        for bn in active_bones
                    ]
                    remap_plugins = [p for p in remap_plugins if getattr(p, "requires_custom_blend_remapping", False)]
                    if remap_plugins and effective_game == 'ZZMI':
                        for l in ini_sections.get(blend_sec, []):
                            parts = l.split('=', 1)
                            if len(parts) == 2 and parts[0].strip().lower() == 'vb2':
                                orig_vb2_res = parts[1].strip().replace("ref ", "").replace("copy ", "").strip()
                                orig_blend_fname = res_to_filename.get(orig_vb2_res.lower())
                                if orig_blend_fname:
                                    orig_blend_path = os.path.join(mod_folder, orig_blend_fname)
                                    if os.path.exists(orig_blend_path):
                                        out_blend_fname = f"CustomPhysicsBlend_{idx}.buf"
                                        out_blend_path = os.path.join(custom_physics_dir, out_blend_fname)
                                        remap_count = remap_plugins[0].build_custom_blend_buffer(orig_blend_path, out_blend_path)
                                        if remap_count > 0:
                                            c_res_name = f"ResourceCustomPhysicsBlend_{idx}"
                                            c_rel_path = f"CustomPhysics\\{out_blend_fname}"
                                            custom_blend_map[orig_vb2_res.lower()] = (c_res_name, c_rel_path)
                                break

                    total_injected_buffers += 1

                has_chain_in_buf = bool(world_chains) and any(
                    float(w_out_list[bi].max()) > 0.001
                    for bi, bn in enumerate(active_bones)
                    if bn in world_chains
                )
                col_elig_mask = (sum(w_out_list) < 0.0001) & (rig_out < 0.5)
                ini_buf_records[idx] = {
                    "idx": idx,
                    "raw_fname": raw_fname,
                    "draw_sec": draw_sec,
                    "buf_np": buf_np,
                    "buf_in_world": buf_in_world,
                    "buf_to_world_mat": buf_to_world_mat,
                    "world_to_buf_mat": world_to_buf_mat,
                    "eligible_mask": col_elig_mask,
                    "blend_file": orig_blend_file,
                    "has_physics": has_physics,
                    "has_chain": has_chain_in_buf,
                }
                peak_0 = int(w_out_list[0].argmax()) if max_bone_weights[0] > 1e-4 else 0
                peak_1 = int(w_out_list[1].argmax()) if (num_bones > 1 and max_bone_weights[1] > 1e-4) else peak_0
                matched_in_ini.append((idx, res_name, raw_fname, n_buf, has_physics, peak_0, peak_1, blend_sec, draw_sec))

            if matched_in_ini:
                physics_entries = [e for e in matched_in_ini if e[4]]
                if physics_entries:
                    # Prefer a buffer carrying authored hair chains so TrackHead tracks rigid head/scalp vertices
                    # instead of a larger Body mesh that has no head vertices.
                    chain_entries = [e for e in physics_entries if ini_buf_records.get(e[0], {}).get("has_chain")]
                    master_entry = max(chain_entries or physics_entries, key=lambda e: e[3])
                    master_idx = master_entry[0]
                else:
                    master_entry = matched_in_ini[0]
                    master_idx = master_entry[0]

                body_collider_entries = []
                master_rec = ini_buf_records.get(master_idx)
                if world_chains and world_colliders and master_rec and master_rec["buf_to_world_mat"] is not None:
                    from ..core.hair_colliders import bind_colliders_to_buffers

                    master_bw = np.array(master_rec["buf_to_world_mat"], dtype=np.float64)
                    master_scale = max(1e-5, (master_rec["world_to_buf_mat"].to_3x3() @ Vector((1.0, 0.0, 0.0))).length)
                    col_buf_records = []
                    for b_idx, rec in ini_buf_records.items():
                        b_np = rec["buf_np"]
                        if len(b_np) < 2:
                            continue
                        if rec["buf_in_world"] is not None and rec["eligible_mask"] is not None:
                            b_world = rec["buf_in_world"]
                            b_mask = rec["eligible_mask"]
                            b_scale = max(1e-5, (rec["world_to_buf_mat"].to_3x3() @ Vector((1.0, 0.0, 0.0))).length)
                        else:
                            b_h = np.column_stack([b_np, np.ones(len(b_np), dtype=np.float64)])
                            b_world = (b_h @ master_bw.T)[:, :3]
                            b_mask = np.ones(len(b_np), dtype=bool)
                            b_scale = master_scale
                        col_buf_records.append({
                            "idx": b_idx,
                            "buf_in_world": b_world,
                            "eligible_mask": b_mask,
                            "buf_scale": b_scale,
                            "blend_file": rec.get("blend_file"),
                        })

                    col_bindings = bind_colliders_to_buffers(world_colliders, world_chains, col_buf_records)
                    if master_idx in col_bindings:
                        append_live_colliders_to_track(custom_physics_dir, master_idx, col_bindings[master_idx])
                    for b_idx, b_list in col_bindings.items():
                        if b_idx == master_idx:
                            continue
                        b_rec = ini_buf_records.get(b_idx)
                        if b_rec and b_list:
                            export_body_collider_track(custom_physics_dir, b_idx, b_list)
                            body_collider_entries.append((b_idx, b_rec["raw_fname"], b_rec["draw_sec"]))

                if effective_game == 'SRMI':
                    inject_physics_srmi(ini_path, matched_in_ini, props, master_idx, num_bones, has_morph_frames=bool(world_morph_frames), has_chain_frames=bool(world_chains), skinning_bindings=skinning_bindings, body_collider_entries=body_collider_entries, buffer_strides=buf_strides)
                else:
                    unsupported_zzmi = [
                        (e[2], buf_strides.get(e[0], 40))
                        for e in matched_in_ini
                        if e[4] and buf_strides.get(e[0], 40) != 40
                    ]
                    if unsupported_zzmi:
                        fname_u, stride_u = unsupported_zzmi[0]
                        self.report(
                            {'ERROR'},
                            f"ZZMI 모드에서 미지원 Position 버퍼 stride({stride_u}바이트, {fname_u})가 감지되었습니다. 현재 ZZMI 런타임은 stride 40만 지원합니다.",
                        )
                        return {'CANCELLED'}
                    inject_physics_zzmi(ini_path, matched_in_ini, props, master_idx, num_bones, custom_blend_map=custom_blend_map, has_morph_frames=bool(world_morph_frames), has_chain_frames=bool(world_chains), skinning_bindings=skinning_bindings, body_collider_entries=body_collider_entries)
                total_modified_inis += 1

        if total_injected_buffers == 0:
            self.report({'WARNING'}, "모드 버퍼와 매칭되는 물리 정점을 찾지 못했습니다. 모드 폴더의 원본 Position.buf 파일들을 확인해주세요.")
            return {'CANCELLED'}

        self.report(
            {'INFO'},
            f"물리 주입 성공! {total_modified_inis}개 INI 파일 수정, {total_injected_buffers}개 메쉬 버퍼에 물리 쉐이더가 정상 주입되었습니다."
        )
        return {'FINISHED'}


class XXMI_OT_rollback_custom_physics(bpy.types.Operator):
    bl_idname = "object.xxmi_rollback_custom_physics"
    bl_label = "물리 효과 롤백 (원본 복원)"
    bl_description = "주입된 물리 효과를 완전히 제거하고 모드를 원본 상태로 복원합니다"

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and getattr(props, "target_mod_dir", "").strip())

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        target_mod_input = props.target_mod_dir.strip()

        if props.is_preview_running:
            stop_physics_preview(context)

        if not target_mod_input or not os.path.exists(target_mod_input):
            self.report({'ERROR'}, "모드 폴더 경로를 먼저 지정해주세요.")
            return {'CANCELLED'}

        ini_files = []
        if os.path.isfile(target_mod_input) and target_mod_input.lower().endswith('.ini'):
            ini_files.append(target_mod_input)
        elif os.path.isdir(target_mod_input):
            for root, dirs, files in os.walk(target_mod_input):
                for f in files:
                    if f.lower().endswith('.ini'):
                        ini_files.append(os.path.join(root, f))

        cleaned_count = 0
        removed_files = 0

        for ini_path in ini_files:
            mod_folder = os.path.dirname(ini_path)
            bak_path = ini_path + ".bak"

            with open(ini_path, 'r', encoding='utf-8') as f:
                raw_lines = f.readlines()

            clean_lines, modified = _clean_injected_lines(raw_lines)
            if modified:
                with open(ini_path, 'w', encoding='utf-8') as f:
                    f.writelines(clean_lines)
                cleaned_count += 1
            elif os.path.exists(bak_path):
                try:
                    shutil.copy2(bak_path, ini_path)
                    cleaned_count += 1
                except Exception:
                    pass

            # 1. CustomPhysics 서브폴더 삭제
            custom_physics_dir = os.path.join(mod_folder, "CustomPhysics")
            if os.path.isdir(custom_physics_dir):
                shutil.rmtree(custom_physics_dir, ignore_errors=True)
                removed_files += 1

            # 2. 루트에 남아있을 수 있는 커스텀 물리 파일 정리
            for fname in os.listdir(mod_folder):
                fl = fname.lower()
                if (fl.startswith("customphysics") and (fl.endswith(".hlsl") or fl.endswith(".buf"))) or \
                   (fl.startswith("customphysicsmotion") and (fl.endswith(".hlsl") or fl.endswith(".buf"))) or \
                   (fl.startswith("customphysicsstate") and (fl.endswith(".hlsl") or fl.endswith(".buf"))) or \
                   (fl in ("xxmi_physics_config.json", "customphysicsconfig.json")):
                    try:
                        os.remove(os.path.join(mod_folder, fname))
                        removed_files += 1
                    except Exception:
                        pass

        self.report({'INFO'}, f"롤백 완료: 모드가 주입 전 원본 상태로 복원되었습니다. ({cleaned_count}개 .ini 복원, {removed_files}개 임시 파일 정리)")
        return {'FINISHED'}


class XXMI_OT_load_physics_from_mod(bpy.types.Operator):
    bl_idname = "object.xxmi_load_physics_from_mod"
    bl_label = "모드 폴더에서 물리 설정 불러오기"
    bl_description = "지정된 모드 폴더의 설정 파일에서 물리 가중치와 파라미터를 복원합니다"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and props.target_mod_dir.strip())

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        target_dir = props.target_mod_dir.strip() if props.target_mod_dir else ""

        if not target_dir or not os.path.exists(target_dir):
            self.report({'ERROR'}, "모드 폴더 경로를 먼저 지정해주세요.")
            return {'CANCELLED'}

        ini_path = target_dir if os.path.isfile(target_dir) else None
        if ini_path:
            target_dir = os.path.dirname(target_dir)

        if props.is_preview_running:
            stop_physics_preview(context)
        ensure_all_objects_in_object_mode(context)
        try:
            success, msg = _load_physics_from_mod(target_dir, context, props, ini_path=ini_path)
        except (OSError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if not success:
            self.report({'WARNING'}, msg)
            return {'CANCELLED'}

        self.report({'INFO'}, f"{msg}")
        return {'FINISHED'}


class XXMI_OT_update_physics_params(bpy.types.Operator):
    bl_idname = "object.xxmi_update_physics_params"
    bl_label = "파라미터만 빠르게 갱신"
    bl_description = "메쉬·웨이트·INI는 건드리지 않고 이미 주입된 모드의 물리 파라미터(강도·속도·감쇠·관성 등)만 즉시 갱신합니다"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "xxmi_custom_physics_props", None)
        return bool(props and props.target_mod_dir.strip() and len(props.bone_items) > 0)

    def execute(self, context):
        from .param_updater import update_injected_parameters

        props = context.scene.xxmi_custom_physics_props
        target_dir = props.target_mod_dir.strip()
        if not target_dir or not os.path.exists(target_dir):
            self.report({'ERROR'}, "모드 폴더 경로를 먼저 지정해주세요.")
            return {'CANCELLED'}

        try:
            updated_files, bone_count = update_injected_parameters(props, target_dir)
        except (ValueError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

        self.report({'INFO'}, f"물리 파라미터 갱신 완료 ({bone_count}개 본, 버퍼 {updated_files}개). 게임에서 F10으로 다시 불러오세요.")
        return {'FINISHED'}


class XXMI_OT_physics_dir_picker(bpy.types.Operator):
    bl_idname = "object.xxmi_physics_dir_picker"
    bl_label = "모드 폴더 선택"
    bl_description = "모드 파일이 위치한 폴더를 선택합니다"

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    def execute(self, context):
        props = context.scene.xxmi_custom_physics_props
        props.target_mod_dir = self.directory
        return {'FINISHED'}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


classes = (
    XXMI_OT_apply_custom_physics,
    XXMI_OT_update_physics_params,
    XXMI_OT_rollback_custom_physics,
    XXMI_OT_load_physics_from_mod,
    XXMI_OT_physics_dir_picker,
)


def register():
    from ..core.weight_storage import protected_execute
    XXMI_OT_load_physics_from_mod.execute = protected_execute(XXMI_OT_load_physics_from_mod.execute)
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
