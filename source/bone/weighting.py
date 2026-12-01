"""
XXMI Custom Physics - Rig-to-Mesh Weight Orchestrator
코어 수학/메쉬 엔진(source/core/)과 본 종류별 플러그인(source/bone/types/)을 조합하여
씬 내 모든 메쉬의 물리 본 가중치 및 강체(Rigid) 슬롯 가중치를 계산·블렌딩·동기화합니다.
"""

from ..bone.data import physical_bone_items
import numpy as np
import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

from ..utils import (
    ensure_object_visible,
    ensure_all_objects_in_object_mode,
    read_vertex_group_arrays,
    world_vertex_positions,
    mesh_edge_arrays,
    label_components,
    ROLE_RIGID_VG,
)
from ..core import (
    get_bone_plugin,
    calculate_bridged_pair_weights,
    eval_bone_weight_at_point,
    find_connected_islands,
    dilate_mask_topological,
    smooth_mesh_weights,
    normalize_overlapping_bone_weights,
    synchronize_coincident_vertices_across_objects,
    smooth_boundary_gradient_taper,
    enforce_radial_monotonic_non_penetration,
)
from .rig import (
    BREAST_RIG_NAME,
    VG_BREAST_L,
    VG_BREAST_R,
    get_rig_bone_info,
)
from ..rigid.data import get_rigid_data
from .data import get_bone_params, get_bone_item, get_bone_data

VG_RIGID = ROLE_RIGID_VG


def unify_rigid_clusters_across_objects(target_objs, bone_info, falloff_p, peak_w=0.80, exclude_verts_by_obj=None):
    """
    여러 오브젝트에 나뉘어 있는 강체(XXMI_Role_Rigid)들을
    3D 월드 공간에서 서로 맞닿아 있는(5mm 이내) 덩어리끼리 하나의 '통합 강체 클러스터'로 묶어
    완벽히 동일한 단일 가중치를 부여합니다.
    """
    if not target_objs or not bone_info:
        return 0

    if exclude_verts_by_obj is None:
        exclude_verts_by_obj = {}

    islands = []

    for obj in target_objs:
        if obj.type != 'MESH':
            continue
        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        if vg_rigid is None:
            continue

        mesh = obj.data
        n_verts = len(mesh.vertices)
        rigid_mask = read_vertex_group_arrays(obj, {vg_rigid.index: "rigid"})["rigid"] > 0.5

        ex_verts = exclude_verts_by_obj.get(obj.name)
        if ex_verts:
            for ev in ex_verts:
                if ev < n_verts:
                    rigid_mask[ev] = False

        if not rigid_mask.any():
            continue

        e0, e1 = mesh_edge_arrays(mesh)
        lab_all = label_components(n_verts, e0, e1)
        uniq_labs, lab_counts = np.unique(lab_all, return_counts=True)
        for lab_id, cnt in zip(uniq_labs, lab_counts):
            if cnt <= 2500:
                isl_mask = (lab_all == lab_id)
                n_rig = np.count_nonzero(rigid_mask & isl_mask)
                if n_rig >= 5 or (n_rig / cnt) >= 0.15:
                    rigid_mask[isl_mask] = True
                    vg_rigid.add(np.nonzero(isl_mask)[0].tolist(), 1.0, 'REPLACE')

        world = world_vertex_positions(obj)
        sub = rigid_mask[e0] & rigid_mask[e1]
        lab = label_components(n_verts, e0[sub], e1[sub])

        ridx = np.nonzero(rigid_mask)[0]
        _, inv = np.unique(lab[ridx], return_inverse=True)
        order = np.argsort(inv, kind='stable')
        sorted_idx = ridx[order]
        splits = np.cumsum(np.bincount(inv))[:-1]
        for group in np.split(sorted_idx, splits):
            if len(group) == 0:
                continue
            pts = world[group]
            islands.append({
                "obj": obj,
                "verts": group.tolist(),
                "pts": pts,
                "bmin": pts.min(axis=0),
                "bmax": pts.max(axis=0),
                "cent": pts.mean(axis=0),
            })

    if not islands:
        return 0

    n_isl = len(islands)
    margin = 0.025
    parent = list(range(n_isl))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kd_cache = {}

    def _get_kd(i):
        kd = kd_cache.get(i)
        if kd is None:
            pts = islands[i]["pts"]
            kd = KDTree(len(pts))
            for k, p in enumerate(pts.tolist()):
                kd.insert(Vector(p), k)
            kd.balance()
            kd_cache[i] = kd
        return kd

    for i in range(n_isl):
        a = islands[i]
        for j in range(i + 1, n_isl):
            if _find(i) == _find(j):
                continue
            b = islands[j]
            if np.any(a["bmin"] - margin > b["bmax"]) or np.any(a["bmax"] + margin < b["bmin"]):
                continue

            connected = False
            cent_dist = float(np.linalg.norm(a["cent"] - b["cent"]))
            if cent_dist <= 0.06:
                connected = True

            if not connected:
                if (np.all(a["bmin"] - 0.015 <= b["cent"]) and np.all(b["cent"] <= a["bmax"] + 0.015)) or \
                   (np.all(b["bmin"] - 0.015 <= a["cent"]) and np.all(a["cent"] <= b["bmax"] + 0.015)):
                    connected = True

            if not connected:
                step = max(1, len(a["pts"]) // 40)
                kd_b = _get_kd(j)
                for p in a["pts"][::step].tolist():
                    if kd_b.find(Vector(p))[2] <= margin:
                        connected = True
                        break

            if connected:
                parent[_find(i)] = _find(j)

    clusters = {}
    for i in range(n_isl):
        clusters.setdefault(_find(i), []).append(islands[i])

    active_bones = [k for k in bone_info.keys() if k not in ("L", "R")]
    if not active_bones:
        active_bones = list(bone_info.keys())

    for comp in clusters.values():
        all_pts = np.concatenate([isl["pts"] for isl in comp], axis=0)
        c_cent = Vector(all_pts.mean(axis=0).tolist())

        best_bname = None
        best_dist = 1e9
        for bn in active_bones:
            bentry = bone_info.get(bn)
            if bentry:
                d = (c_cent - Vector(bentry["centroid"])).length
                if d < best_dist:
                    best_dist = d
                    best_bname = bn

        if not best_bname:
            continue

        c_w = eval_bone_weight_at_point(c_cent, best_bname, bone_info, falloff_p=falloff_p, peak_w=peak_w)
        vg_name = f"XXMI_{best_bname}"

        for isl in comp:
            obj = isl["obj"]
            verts = isl["verts"]
            vg = obj.vertex_groups.get(vg_name) or obj.vertex_groups.new(name=vg_name)
            if c_w > 0.0:
                vg.add(verts, c_w, 'REPLACE')
            else:
                vg.remove(verts)

    return len(clusters)


def rebake_mesh_weights_from_rig(context, rig, props=None):
    """
    물리 리그(XXMI_Physics_Rig) 내의 본 위치와 각 본 플러그인(BoneTypePlugin)을 기준으로
    씬 내의 모든 관련 메쉬 오브젝트들의 버텍스 가중치를 동적으로 다시 계산합니다.
    """
    if props is None:
        props = context.scene.xxmi_custom_physics_props

    ensure_all_objects_in_object_mode(context)

    if props and hasattr(props, "bone_items"):
        from .rig import sync_slot_bone_to_rig
        for it in physical_bone_items(props):
            if not it.name.strip():
                continue
            plugin_chk = get_bone_plugin(getattr(it, "bone_type", "MORPH"))
            if plugin_chk.is_chain and rig and rig.type == 'ARMATURE':
                db_root = rig.data.bones.get(it.name)
                target_segs = max(1, min(8, int(getattr(it, "chain_segments", 3))))
                sub_chk = f"{it.name}.{target_segs - 1:03d}" if target_segs > 1 else it.name
                if db_root is None or (target_segs > 1 and rig.data.bones.get(sub_chk) is None):
                    sync_slot_bone_to_rig(context, it, is_initial_create=False)

    bone_info = get_rig_bone_info(rig)
    if not bone_info:
        return 0, "유효한 물리 본을 찾을 수 없습니다."

    # 1. 활성 본 슬롯 목록 추출
    active_bones = []
    if props and hasattr(props, "bone_items") and len(props.bone_items) > 0:
        active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]

    if not active_bones:
        active_bones = [k for k in bone_info.keys() if k not in ("L", "R")]

    if not active_bones:
        active_bones = list(bone_info.keys())

    # 2. 대상 메쉬 오브젝트 수집
    active_vg_names = [f"XXMI_{bn}" for bn in active_bones]
    legacy_vg_names = [VG_BREAST_L, VG_BREAST_R]
    all_target_vg_names = set(active_vg_names + legacy_vg_names + [VG_RIGID])

    target_objs = [
        o for o in bpy.data.objects
        if o.type == 'MESH' and any(o.vertex_groups.get(vgn) for vgn in all_target_vg_names)
    ]

    if not target_objs:
        target_objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not target_objs and context.active_object and context.active_object.type == 'MESH':
            target_objs = [context.active_object]
        if not target_objs:
            target_objs = [o for o in bpy.data.objects if o.type == 'MESH']

    if not target_objs:
        return 0, "씬 내에서 대상 메쉬 오브젝트를 찾을 수 없습니다."

    falloff_p = getattr(props, "falloff_power", 1.0)
    peak_w = getattr(props, "peak_weight", 0.40)
    lock_registered = getattr(props, "lock_registered_verts", True)
    updated_obj_count = 0
    total_recomputed_verts = 0

    slot_rigid_by_obj = {}
    for item in getattr(props, "rigid_items", []):
        rdata = get_rigid_data(item)
        if rdata:
            for oname, vis in rdata.items():
                if vis:
                    slot_rigid_by_obj.setdefault(oname, set()).update(vis)
    has_slot_rigid = bool(slot_rigid_by_obj)

    obj_data = {}
    for obj in target_objs:
        ensure_object_visible(context, obj)

        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        world = world_vertex_positions(obj)
        n_verts = len(world)

        rigid_mask = np.zeros(n_verts, dtype=bool)
        if has_slot_rigid:
            reg_r_vis = [v for v in sorted(slot_rigid_by_obj.get(obj.name, set())) if 0 <= v < n_verts]
            if vg_rigid:
                vg_rigid.remove(list(range(n_verts)))
            if reg_r_vis:
                if not vg_rigid:
                    vg_rigid = obj.vertex_groups.new(name=VG_RIGID)
                vg_rigid.add(reg_r_vis, 1.0, 'REPLACE')
                rigid_mask[reg_r_vis] = True
        else:
            if vg_rigid:
                r_arr = read_vertex_group_arrays(obj, {vg_rigid.index: "rigid"}).get("rigid")
                if r_arr is not None:
                    rigid_mask = (r_arr > 0.5)

            if vg_rigid and np.any(rigid_mask):
                e0, e1 = mesh_edge_arrays(obj.data)
                lab_all = label_components(n_verts, e0, e1)
                uniq_labs, lab_counts = np.unique(lab_all, return_counts=True)
                to_add_list = []
                for lab_id, cnt in zip(uniq_labs, lab_counts):
                    if cnt <= 2500:
                        isl_mask = (lab_all == lab_id)
                        n_rig = np.count_nonzero(rigid_mask & isl_mask)
                        if (n_rig / cnt) >= 0.50:
                            diff = np.nonzero(isl_mask & ~rigid_mask)[0]
                            if len(diff) > 0:
                                rigid_mask[isl_mask] = True
                                to_add_list.extend(diff.tolist())
                if to_add_list:
                    vg_rigid.add(to_add_list, 1.0, 'REPLACE')

        obj_data[obj] = {
            "world": world,
            "rigid_mask": rigid_mask,
        }

    updated_obj_count = len(obj_data)

    # 3.0. 활성 본 메타데이터 및 플러그인 수집
    resolved_bones = {}
    slot_verts_by_bone = {}
    for bname in active_bones:
        bentry = bone_info.get(bname)
        if not bentry:
            b_low = bname.lower()
            for k, e in bone_info.items():
                if k.lower() == b_low or e["bname"].lower() == b_low:
                    bentry = e
                    break
        if not bentry:
            continue
        b_item = get_bone_item(props, bname)
        b_type = getattr(b_item, "bone_type", "MORPH") if b_item else "MORPH"
        plugin = get_bone_plugin(b_type)
        resolved_bones[bname] = {
            "entry": bentry,
            "params": get_bone_params(props, bname),
            "item": b_item,
            "bone_type": b_type,
            "plugin": plugin,
        }
        slot_verts_by_bone[bname] = get_bone_data(b_item) if b_item else {}

    for obj, odata in obj_data.items():
        n_v = len(odata["world"])
        rigid_mask = odata["rigid_mask"]
        e0, e1 = mesh_edge_arrays(obj.data)
        odata["e0"] = e0
        odata["e1"] = e1

        per_bone_masks = {}
        dilated_bone_masks = {}
        union_mask = np.zeros(n_v, dtype=bool)
        for bname in resolved_bones.keys():
            vis = slot_verts_by_bone.get(bname, {}).get(obj.name, [])
            if vis:
                bm = np.zeros(n_v, dtype=bool)
                valid_vis = [v for v in vis if v < n_v]
                if valid_vis:
                    bm[valid_vis] = True
                    per_bone_masks[bname] = bm
                    if len(e0) > 0:
                        dilated_bone_masks[bname] = dilate_mask_topological(bm, e0, e1, steps=2)
                    else:
                        dilated_bone_masks[bname] = bm.copy()
                    union_mask |= bm

        if len(dilated_bone_masks) >= 2:
            bn_list = list(dilated_bone_masks.keys())
            for i in range(len(bn_list)):
                for j in range(i + 1, len(bn_list)):
                    union_mask |= (dilated_bone_masks[bn_list[i]] & dilated_bone_masks[bn_list[j]])

        union_mask &= ~rigid_mask
        odata["union_mask"] = union_mask
        odata["has_registered_union"] = bool(np.any(union_mask))
        odata["per_bone_masks"] = per_bone_masks
        odata["dilated_bone_masks"] = dilated_bone_masks
        odata["bone_allowed_masks"] = {}

    # 3.1. 인접/대칭 쌍 브릿지 플러그인(supports_pair_bridge) 본 쌍 자동 감지
    paired_bones = set()
    bridge_pairs = []
    morph_bnames = [
        bn for bn, info in resolved_bones.items()
        if info["plugin"].supports_pair_bridge
    ]
    for i in range(len(morph_bnames)):
        bn_a = morph_bnames[i]
        if bn_a in paired_bones:
            continue
        tb_a = resolved_bones[bn_a]["bone_type"]
        ea = resolved_bones[bn_a]["entry"]
        ha = np.array(ea["head"], dtype=np.float64)
        fa = np.array(ea["fwd_unit"], dtype=np.float64)
        ra = max(0.02, float(ea["radius"]))

        best_partner = None
        best_dist = 1e9
        for j in range(i + 1, len(morph_bnames)):
            bn_b = morph_bnames[j]
            if bn_b in paired_bones:
                continue
            if resolved_bones[bn_b]["bone_type"] != tb_a:
                continue
            eb = resolved_bones[bn_b]["entry"]
            hb = np.array(eb["head"], dtype=np.float64)
            fb = np.array(eb["fwd_unit"], dtype=np.float64)
            rb = max(0.02, float(eb["radius"]))

            d_ab = float(np.linalg.norm(hb - ha))
            dy = abs(float(ha[1] - hb[1]))
            dz = abs(float(ha[2] - hb[2]))
            dir_dot = float(np.dot(fa, fb))
            if 0.015 < d_ab <= (ra + rb) * 2.5 and dz < 0.12 and dy < 0.12 and dir_dot > 0.35 and d_ab < best_dist:
                best_dist = d_ab
                best_partner = bn_b

        if best_partner is not None:
            paired_bones.add(bn_a)
            paired_bones.add(best_partner)
            bridge_pairs.append((bn_a, best_partner))

    # 3.15. 연속 커튼 분할 플러그인(supports_sheet_curtain: 와이드 헤어 등) 다중 줄 그룹 계산
    curtain_groups = {}
    for bn, info in resolved_bones.items():
        plugin = info["plugin"]
        if plugin.supports_sheet_curtain:
            key = (plugin, plugin.curtain_group_key(info["item"]))
            curtain_groups.setdefault(key, []).append(bn)
    for sheet_bnames in curtain_groups.values():
        if len(sheet_bnames) < 2:
            continue
        for bn in sheet_bnames:
            paired_bones.add(bn)

        sheet_plugin = resolved_bones[sheet_bnames[0]]["plugin"]
        for obj, odata in obj_data.items():
            world = odata["world"]
            rigid_mask = odata["rigid_mask"]
            n_v = len(world)
            pbm = odata["per_bone_masks"]

            sheet_union = np.zeros(n_v, dtype=bool)
            active_sheet_bns = []
            for bn in sheet_bnames:
                vg_s = obj.vertex_groups.get(f"XXMI_{bn}") or obj.vertex_groups.new(name=f"XXMI_{bn}")
                non_rig_list = np.nonzero(~rigid_mask)[0].tolist()
                if non_rig_list:
                    vg_s.remove(non_rig_list)
                bm_s = pbm.get(bn)
                if bm_s is not None and np.any(bm_s):
                    sheet_union |= bm_s
                    active_sheet_bns.append(bn)

            sheet_union &= ~rigid_mask
            if not active_sheet_bns:
                continue

            for bn in active_sheet_bns:
                odata["bone_allowed_masks"][bn] = sheet_union.copy()

            cand_idx = np.nonzero(sheet_union)[0]
            if len(cand_idx) == 0:
                continue
            cand_pts = world[cand_idx]

            w_mat_sheet = sheet_plugin.compute_sheet_curtain_weights(
                cand_pts, active_sheet_bns, resolved_bones
            )
            for c_i, bn in enumerate(active_sheet_bns):
                vg_s = obj.vertex_groups.get(f"XXMI_{bn}") or obj.vertex_groups.new(name=f"XXMI_{bn}")
                w_col = w_mat_sheet[c_i]
                for vi, wi in zip(cand_idx.tolist(), w_col.tolist()):
                    if wi > 0.0005:
                        vg_s.add([vi], max(0.0, min(1.0, wi)), 'REPLACE')
                        total_recomputed_verts += 1

    # 3.2. 인접 모핑 본 쌍 브릿지 크로스 블렌딩 가중치 계산
    for bn_a, bn_b in bridge_pairs:
        info_a = resolved_bones[bn_a]
        info_b = resolved_bones[bn_b]
        ea, pa = info_a["entry"], info_a["params"]
        eb, pb = info_b["entry"], info_b["params"]

        ha = np.array(ea["head"], dtype=np.float64)
        ta = np.array(ea["tail"], dtype=np.float64)
        ca = np.array(ea["centroid"], dtype=np.float64)
        fa = np.array(ea["fwd_unit"], dtype=np.float64)
        ra = max(0.02, float(ea["radius"]))

        hb = np.array(eb["head"], dtype=np.float64)
        tb = np.array(eb["tail"], dtype=np.float64)
        cb = np.array(eb["centroid"], dtype=np.float64)
        fb = np.array(eb["fwd_unit"], dtype=np.float64)
        rb = max(0.02, float(eb["radius"]))

        vg_name_a = f"XXMI_{bn_a}"
        vg_name_b = f"XXMI_{bn_b}"
        lock_reg = pa["lock_registered_verts"] and pb["lock_registered_verts"]
        pair_has_any_reg = (
            any(slot_verts_by_bone.get(bn_a, {}).values())
            or any(slot_verts_by_bone.get(bn_b, {}).values())
        )

        pair_cand = []
        for obj, odata in obj_data.items():
            vg_a = obj.vertex_groups.get(vg_name_a) or obj.vertex_groups.new(name=vg_name_a)
            vg_b = obj.vertex_groups.get(vg_name_b) or obj.vertex_groups.new(name=vg_name_b)
            world = odata["world"]
            rigid_mask = odata["rigid_mask"]
            n_v = len(world)

            non_rig_list = np.nonzero(~rigid_mask)[0].tolist()
            if non_rig_list:
                vg_a.remove(non_rig_list)
                vg_b.remove(non_rig_list)

            pbm = odata["per_bone_masks"]
            dbm = odata["dilated_bone_masks"]
            bm_a = pbm.get(bn_a)
            bm_b = pbm.get(bn_b)
            pair_union_mask = np.zeros(n_v, dtype=bool)
            if bm_a is not None:
                pair_union_mask |= bm_a
            if bm_b is not None:
                pair_union_mask |= bm_b
            if bm_a is not None and bm_b is not None:
                pair_union_mask |= (dbm[bn_a] & dbm[bn_b])
            pair_union_mask &= ~rigid_mask
            has_pair_union = bool(np.any(pair_union_mask))

            odata["bone_allowed_masks"][bn_a] = pair_union_mask
            odata["bone_allowed_masks"][bn_b] = pair_union_mask

            if pair_has_any_reg and lock_reg:
                cand_mask = pair_union_mask
            else:
                dist_a = np.linalg.norm(world - ca, axis=1)
                front_a = ((world - ha) @ fa) >= -ra * 0.25
                dist_b = np.linalg.norm(world - cb, axis=1)
                front_b = ((world - hb) @ fb) >= -rb * 0.25
                env_mask = ((dist_a <= ra * 1.30) & front_a) | ((dist_b <= rb * 1.30) & front_b)
                if has_pair_union:
                    cand_mask = (pair_union_mask | env_mask) & ~rigid_mask
                else:
                    cand_mask = env_mask & ~rigid_mask

            cand_idx = np.nonzero(cand_mask)[0]
            for vi in cand_idx.tolist():
                pair_cand.append((obj, vg_a, vg_b, vi, world[vi]))

        if not pair_cand:
            continue

        cand_pts = np.array([c[4] for c in pair_cand], dtype=np.float64)
        w_a_arr, w_b_arr = calculate_bridged_pair_weights(
            cand_pts,
            ha, ta, ra, pa["falloff_power"], pa["peak_weight"],
            hb, tb, rb, pb["falloff_power"], pb["peak_weight"],
        )

        for (obj, vg_a, vg_b, vi, _), wa, wb in zip(pair_cand, w_a_arr.tolist(), w_b_arr.tolist()):
            if wa > 0.0005:
                vg_a.add([vi], max(0.0, min(1.0, wa)), 'REPLACE')
                total_recomputed_verts += 1
            if wb > 0.0005:
                vg_b.add([vi], max(0.0, min(1.0, wb)), 'REPLACE')
                total_recomputed_verts += 1

    # 3.3. 단독 물리 본별 가중치 계산 (플러그인 compute_single_weights 호출)
    # 동일 뿌리(머리끈/두피, 6cm 이내)를 공유하는 동일 측면 체인 본들의 높이 범위(group_z_top, group_z_bot) 사전 동기화:
    # 예: 트윈테일 주 다발과 짧은 바깥 장식 가닥이 별도 본으로 나뉘어 있을 때 높이별 진행도(s) 편차로 갈라지는 현상 원천 차단
    chain_bnames = [
        bn for bn, info in resolved_bones.items()
        if bn not in paired_bones and info["plugin"].is_chain
    ]
    if len(chain_bnames) >= 2:
        chain_z_spans = {}
        for bn in chain_bnames:
            be = resolved_bones[bn]["entry"]
            c_pts = np.array(be.get("chain_pts") or [be["head"], be["tail"]], dtype=np.float64)
            z_hi = float(c_pts[:, 2].max())
            z_lo = float(c_pts[:, 2].min())
            for obj, odata in obj_data.items():
                bm_s = odata["per_bone_masks"].get(bn)
                if bm_s is not None and np.any(bm_s):
                    w_sub = odata["world"][bm_s]
                    z_hi = max(z_hi, float(w_sub[:, 2].max()))
                    z_lo = min(z_lo, float(w_sub[:, 2].min()))
            chain_z_spans[bn] = (np.array(be["head"], dtype=np.float64), z_hi, z_lo)

        for bn_a in chain_bnames:
            ha, z_hi_a, z_lo_a = chain_z_spans[bn_a]
            g_top, g_bot = z_hi_a, z_lo_a
            merged_any = False
            for bn_b in chain_bnames:
                if bn_b == bn_a:
                    continue
                hb, z_hi_b, z_lo_b = chain_z_spans[bn_b]
                if (ha[0] * hb[0]) >= -0.001 and float(np.linalg.norm(ha - hb)) <= 0.065:
                    g_top = max(g_top, z_hi_b)
                    g_bot = min(g_bot, z_lo_b)
                    merged_any = True
            if merged_any:
                resolved_bones[bn_a]["entry"]["group_z_top"] = g_top
                resolved_bones[bn_a]["entry"]["group_z_bot"] = g_bot

    for bname, info in resolved_bones.items():
        if bname in paired_bones:
            continue

        bentry = info["entry"]
        b_params = info["params"]
        plugin = info["plugin"]
        side_lock_registered = b_params["lock_registered_verts"]

        cent = np.array(bentry["centroid"], dtype=np.float64)
        head = np.array(bentry["head"], dtype=np.float64)
        tail = np.array(bentry["tail"], dtype=np.float64)
        fwd_u = np.array(bentry["fwd_unit"], dtype=np.float64)
        eff_radius = max(0.02, float(bentry["radius"]))

        vg_target_name = f"XXMI_{bname}"
        b_item_verts = slot_verts_by_bone.get(bname, {})
        bone_has_any_reg = any(b_item_verts.values())

        side_cand = []
        for obj, odata in obj_data.items():
            vg = obj.vertex_groups.get(vg_target_name) or obj.vertex_groups.new(name=vg_target_name)
            world = odata["world"]
            rigid_mask = odata["rigid_mask"]
            n_v = len(world)

            non_rig_list = np.nonzero(~rigid_mask)[0].tolist()
            if non_rig_list:
                vg.remove(non_rig_list)

            bm_single = odata["per_bone_masks"].get(bname)
            single_mask = (bm_single & ~rigid_mask) if bm_single is not None else np.zeros(n_v, dtype=bool)
            odata["bone_allowed_masks"][bname] = single_mask

            slot_obj_verts = set(b_item_verts.get(obj.name, []))
            if bone_has_any_reg and side_lock_registered:
                cand_mask = single_mask
            elif plugin.is_chain:
                c_pts = np.array(bentry.get("chain_pts") or [head.tolist(), tail.tolist()], dtype=np.float64)
                c_bmin = c_pts.min(axis=0) - eff_radius * 1.65
                c_bmax = c_pts.max(axis=0) + eff_radius * 1.65
                in_box = (
                    (world[:, 0] >= c_bmin[0]) & (world[:, 0] <= c_bmax[0])
                    & (world[:, 1] >= c_bmin[1]) & (world[:, 1] <= c_bmax[1])
                    & (world[:, 2] >= c_bmin[2]) & (world[:, 2] <= c_bmax[2])
                )
                cand_mask = in_box & ~rigid_mask
                if slot_obj_verts:
                    cand_mask |= single_mask
            else:
                dist = np.linalg.norm(world - cent, axis=1)
                in_radius = (dist <= eff_radius * 1.30)
                dot_fwd = (world - head) @ fwd_u
                front_ok = (dot_fwd >= -eff_radius * 0.25)
                cand_mask = (in_radius & front_ok) & ~rigid_mask
                if slot_obj_verts:
                    cand_mask |= single_mask

            cand_idx = np.nonzero(cand_mask)[0]
            for vi in cand_idx.tolist():
                side_cand.append((obj, vg, vi, world[vi]))

        if not side_cand:
            continue

        cand_pts = np.array([c[3] for c in side_cand], dtype=np.float64)
        baked_w = plugin.compute_single_weights(cand_pts, bentry, b_params)

        for (obj, vg, vi, _), wi in zip(side_cand, baked_w.tolist()):
            if wi > 0.0005:
                vg.add([vi], max(0.0, min(1.0, wi)), 'REPLACE')
                total_recomputed_verts += 1

    # 4. 라플라시안 스무딩
    for bname in active_bones:
        b_params = get_bone_params(props, bname)
        s_iters = b_params["smooth_iterations"]
        if s_iters > 0:
            vg_name = f"XXMI_{bname}"
            for obj, odata in obj_data.items():
                vg = obj.vertex_groups.get(vg_name)
                if vg:
                    n_v = len(odata["world"])
                    bone_allowed = odata.get("bone_allowed_masks", {}).get(bname)
                    if bone_allowed is not None and np.any(bone_allowed):
                        allowed_m = bone_allowed.copy()
                    elif odata.get("has_registered_union", False):
                        allowed_m = odata["union_mask"].copy()
                    else:
                        allowed_m = np.zeros(n_v, dtype=bool)
                    cur_arr = read_vertex_group_arrays(obj, {vg.index: "w"}).get("w", np.zeros(n_v))
                    allowed_m |= (cur_arr > 0.0001)

                    smooth_mesh_weights(
                        obj, [vg], odata["rigid_mask"],
                        iters=s_iters, alpha=0.45, lock_registered=lock_registered,
                        allowed_mask=allowed_m
                    )

    all_peaks = [float(peak_w)] + [float(info["params"]["peak_weight"]) for info in resolved_bones.values()]
    target_peak_cap = max(all_peaks)
    active_vg_names = [f"XXMI_{bn}" for bn in active_bones]

    # 5. 강체 표면 밀착 가중치 동기화 (단일 통합 소프트 표면 KD-Tree 기반)
    slot_exclude = {}
    for item in props.rigid_items:
        rdata = get_rigid_data(item)
        if not rdata:
            continue
        for oname, vis in rdata.items():
            slot_exclude.setdefault(oname, set()).update(vis)

    if not slot_exclude:
        unify_rigid_clusters_across_objects(
            target_objs, bone_info, falloff_p, peak_w, exclude_verts_by_obj=slot_exclude
        )

    soft_entries_by_obj = {}
    if slot_exclude:
        for obj, odata in obj_data.items():
            world = odata["world"]
            rigid_mask = odata["rigid_mask"]
            n_v = len(world)
            gmap = {}
            for bname in active_bones:
                vg = obj.vertex_groups.get(f"XXMI_{bname}")
                if vg:
                    gmap[vg.index] = bname
            if not gmap:
                continue
            cur_arrs = read_vertex_group_arrays(obj, gmap)
            w_cols = {bn: cur_arrs.get(bn, np.zeros(n_v, dtype=np.float32)) for bn in active_bones}
            w_sum_arr = sum(w_cols.values())
            soft_vis = np.nonzero((w_sum_arr > 0.001) & ~rigid_mask)[0]
            if len(soft_vis) > 0:
                entries = []
                for vi in soft_vis.tolist():
                    entries.append((Vector(world[vi]), {bn: float(w_cols[bn][vi]) for bn in active_bones}))
                soft_entries_by_obj[obj.name] = entries

    from ..rigid.data import resolve_rigid_allowed_physical_bones

    applied_slots = 0
    for item in props.rigid_items:
        rdata = get_rigid_data(item)
        if not rdata:
            continue

        w_scale = getattr(item, "weight_scale", 1.0)
        slot_objs_data = []
        all_pts_slot = []
        for oname, vis in rdata.items():
            robj = bpy.data.objects.get(oname)
            if not robj or robj.type != 'MESH' or not vis:
                continue
            r_world = obj_data[robj]["world"] if (robj in obj_data and "world" in obj_data[robj]) else world_vertex_positions(robj)
            slot_objs_data.append((robj, vis, r_world))
            for vi in vis:
                if vi < len(r_world):
                    all_pts_slot.append(Vector(r_world[vi]))

        if not all_pts_slot:
            continue

        slot_unified_weights = {bn: 0.0 for bn in active_bones}
        allowed_bones = resolve_rigid_allowed_physical_bones(props, item, active_bones)

        if allowed_bones and soft_entries_by_obj:
            slot_obj_names = {robj.name for robj, _, _ in slot_objs_data}

            def _filter_entries(obj_names):
                pts_out = []
                vecs_out = []
                for onm in obj_names:
                    for pt_v, wvec in soft_entries_by_obj.get(onm, ()):
                        if sum(wvec[bn] for bn in allowed_bones) > 0.001:
                            pts_out.append(pt_v)
                            vecs_out.append(wvec)
                return pts_out, vecs_out

            # 같은 오브젝트의 소프트 정점을 1순위로 탐색하고, 없을 때만 다른 오브젝트를 탐색합니다.
            cand_pts, cand_vecs = _filter_entries(slot_obj_names)
            if not cand_pts:
                other_objs = [onm for onm in soft_entries_by_obj.keys() if onm not in slot_obj_names]
                cand_pts, cand_vecs = _filter_entries(other_objs)

            if cand_pts:
                slot_kd = KDTree(len(cand_pts))
                for k, p in enumerate(cand_pts):
                    slot_kd.insert(p, k)
                slot_kd.balance()

                dists_and_vecs = []
                for pt in all_pts_slot:
                    res = slot_kd.find(pt)
                    if res is not None and res[0] is not None:
                        dists_and_vecs.append((res[2], cand_vecs[res[1]]))

                if dists_and_vecs:
                    min_d = min(d for d, _ in dists_and_vecs)
                    if min_d < 0.08:
                        contact_pts = [(d, wvec) for d, wvec in dists_and_vecs if d <= min_d + 0.015]
                        inv_d_sum = sum(1.0 / max(d, 0.002) for d, _ in contact_pts)
                        dist_factor = max(0.0, 1.0 - max(0.0, min_d - 0.04) / 0.04)
                        for bn in allowed_bones:
                            base_w = sum(wvec[bn] * (1.0 / max(d, 0.002)) for d, wvec in contact_pts) / max(1e-6, inv_d_sum)
                            slot_unified_weights[bn] = base_w * dist_factor * w_scale

                        sum_slot_w = sum(slot_unified_weights.values())
                        max_allowed_slot = target_peak_cap * w_scale
                        if sum_slot_w > max_allowed_slot and sum_slot_w > 1e-6:
                            sc = max_allowed_slot / sum_slot_w
                            for bn in allowed_bones:
                                slot_unified_weights[bn] *= sc

        for robj, vis, _ in slot_objs_data:
            vg_rigid = robj.vertex_groups.get(VG_RIGID) or robj.vertex_groups.new(name=VG_RIGID)
            vg_rigid.add(vis, 1.0, 'REPLACE')
            if robj in obj_data:
                valid_vis = [v for v in vis if v < len(obj_data[robj]["rigid_mask"])]
                if valid_vis:
                    obj_data[robj]["rigid_mask"][valid_vis] = True

            for bn in active_bones:
                vg_target = robj.vertex_groups.get(f"XXMI_{bn}") or robj.vertex_groups.new(name=f"XXMI_{bn}")
                slot_w = float(slot_unified_weights.get(bn, 0.0))
                if slot_w > 0.001:
                    vg_target.add(vis, min(1.0, slot_w), 'REPLACE')
                else:
                    vg_target.remove(vis)

        applied_slots += 1

    # 5.5. 강체와 동일 좌표를 공유하는 연질 봉합선(Seam) 정점 선행 동기화 및 잠금
    seam_locked_by_obj = {obj: np.zeros(len(odata["world"]), dtype=bool) for obj, odata in obj_data.items()}
    rigid_seam_pts = []
    rigid_seam_wvecs = []
    for obj, odata in obj_data.items():
        world = odata["world"]
        rigid_mask = odata["rigid_mask"]
        if not np.any(rigid_mask):
            continue
        n_v = len(world)
        gmap = {}
        for bname in active_bones:
            vg = obj.vertex_groups.get(f"XXMI_{bname}")
            if vg:
                gmap[vg.index] = bname
        cur_arrs = read_vertex_group_arrays(obj, gmap)
        w_cols = {bn: cur_arrs.get(bn, np.zeros(n_v, dtype=np.float32)) for bn in active_bones}
        for vi in np.nonzero(rigid_mask)[0].tolist():
            rigid_seam_pts.append(world[vi])
            rigid_seam_wvecs.append({bn: float(w_cols[bn][vi]) for bn in active_bones})

    if rigid_seam_pts:
        r_pts_arr = np.array(rigid_seam_pts, dtype=np.float64)
        r_bmin = r_pts_arr.min(axis=0) - 0.001
        r_bmax = r_pts_arr.max(axis=0) + 0.001

        kd_rseam = KDTree(len(rigid_seam_pts))
        for k, p in enumerate(rigid_seam_pts):
            kd_rseam.insert(Vector(p), k)
        kd_rseam.balance()

        for obj, odata in obj_data.items():
            world = odata["world"]
            rigid_mask = odata["rigid_mask"]
            seam_locked = seam_locked_by_obj[obj]
            in_rbox = (
                ~rigid_mask
                & (world[:, 0] >= r_bmin[0]) & (world[:, 0] <= r_bmax[0])
                & (world[:, 1] >= r_bmin[1]) & (world[:, 1] <= r_bmax[1])
                & (world[:, 2] >= r_bmin[2]) & (world[:, 2] <= r_bmax[2])
            )
            for vi in np.nonzero(in_rbox)[0].tolist():
                res = kd_rseam.find(Vector(world[vi]))
                if res is not None and res[0] is not None and res[2] <= 0.0002:
                    seam_locked[vi] = True
                    wvec = rigid_seam_wvecs[res[1]]
                    for bn in active_bones:
                        vg_t = obj.vertex_groups.get(f"XXMI_{bn}") or obj.vertex_groups.new(name=f"XXMI_{bn}")
                        rw = float(wvec[bn])
                        if rw > 0.0005:
                            vg_t.add([vi], min(1.0, rw), 'REPLACE')
                        else:
                            vg_t.remove([vi])

    # 6. 경계면 양방향 완만화(Boundary Gradient Taper) 및 고립 정점 가시(Spike)/구멍(Hole) 제거
    taper_groups = {}
    for bn in active_bones:
        p_cls = resolved_bones.get(bn, {}).get("plugin")
        t_key = (
            float(getattr(p_cls, "boundary_taper_max_delta", 0.07)) if p_cls else 0.07,
            int(getattr(p_cls, "boundary_taper_passes", 5)) if p_cls else 5,
        )
        taper_groups.setdefault(t_key, []).append(f"XXMI_{bn}")
    for (t_delta, t_passes), vg_names in taper_groups.items():
        smooth_boundary_gradient_taper(
            target_objs, vg_names, max_delta=t_delta, passes=t_passes, seam_locked_by_obj=seam_locked_by_obj
        )

    # 7. 중앙선 중복 가중치 재정규화
    normalize_overlapping_bone_weights(
        target_objs, active_bones, max_total_weight=target_peak_cap
    )

    # 8. 다층 쉘 무게중심 등각 동기화 (is_morph_shell 플러그인 본 대상)
    morph_only_bones = [
        bn for bn in active_bones
        if resolved_bones.get(bn, {}).get("plugin") and resolved_bones[bn]["plugin"].is_morph_shell
    ]
    if morph_only_bones:
        enforce_radial_monotonic_non_penetration(
            target_objs, bone_info, morph_only_bones, search_radius=0.014
        )

    # 9. [절대 최종 단계]: 모든 동일 위치 공유 정점(UV 심/하드 엣지) 100% 완전 동기화
    num_synced = synchronize_coincident_vertices_across_objects(
        target_objs, vg_names=active_vg_names, tol=0.0002
    )

    return updated_obj_count, f"{updated_obj_count}개 메쉬 ({total_recomputed_verts}개 정점, 동기화 {num_synced}개, 강체슬롯 {applied_slots}개) 가중치 갱신 완료"
