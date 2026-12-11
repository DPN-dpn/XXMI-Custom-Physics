"""
XXMI Custom Physics - Core Mesh Topology, Smoothing, Non-Penetration & Coincident Sync APIs
본 종류에 구애받지 않는 범용 메쉬 가중치 후처리 엔진:
- find_connected_islands / dilate_mask_topological
- smooth_mesh_weights (위상 라플라시안 스무딩)
- smooth_boundary_gradient_taper (외곽 경계면 & 강체 봉합선 양방향 완만화)
- normalize_overlapping_bone_weights (중첩 가중치 비율 보존 정규화)
- enforce_radial_monotonic_non_penetration (다층 쉘 BVH 등각 동기화 및 비침투 배리어)
- synchronize_coincident_vertices_across_objects (UV 심/하드 엣지 100% 동일 가중치 동기화)
"""

from collections import deque
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

from ..utils import (
    read_vertex_group_arrays,
    world_vertex_positions,
    mesh_edge_arrays,
    label_components,
    ROLE_RIGID_VG,
)

VG_RIGID = ROLE_RIGID_VG
VG_BREAST_L = "XXMI_Breast_L"
VG_BREAST_R = "XXMI_Breast_R"


def find_connected_islands(vert_indices, edges_list):
    """선택된 정점들 사이의 연결성(Mesh Islands)을 분석하여 독립된 덩어리들을 반환합니다."""
    adj = {v: [] for v in vert_indices}
    v_set = set(vert_indices)

    for v1, v2 in edges_list:
        if v1 in v_set and v2 in v_set:
            adj[v1].append(v2)
            adj[v2].append(v1)

    visited = set()
    islands = []

    for v in vert_indices:
        if v not in visited:
            island = []
            queue = deque([v])
            visited.add(v)
            while queue:
                curr = queue.popleft()
                island.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            islands.append(island)

    return islands


def dilate_mask_topological(mask, e0, e1, steps=2):
    """메쉬 엣지 연결성을 따라 불리언 마스크를 지정된 링(step) 수만큼 확장합니다."""
    out = mask.copy()
    if len(e0) == 0 or steps <= 0:
        return out
    for _ in range(steps):
        nxt = out.copy()
        nxt[e0] |= out[e1]
        nxt[e1] |= out[e0]
        out = nxt
    return out


def smooth_mesh_weights(obj, vg_list, rigid_mask, iters=2, alpha=0.45, lock_registered=True, allowed_mask=None):
    """메쉬 엣지 위상 구조를 기반으로 지정된 버텍스 그룹들의 가중치를 라플라시안 스무딩합니다."""
    if iters <= 0 or not obj or obj.type != 'MESH' or not vg_list:
        return
    mesh = obj.data
    e0, e1 = mesh_edge_arrays(mesh)
    if len(e0) == 0:
        return
    n_verts = len(mesh.vertices)

    n_cnt = np.zeros(n_verts, dtype=np.int32)
    np.add.at(n_cnt, e0, 1)
    np.add.at(n_cnt, e1, 1)
    has_n = n_cnt > 0
    denom_cnt = np.maximum(1, n_cnt)

    for vg in vg_list:
        if not vg:
            continue
        arrs = read_vertex_group_arrays(obj, {vg.index: "w"})
        w_orig = arrs.get("w", np.zeros(n_verts, dtype=np.float32)).astype(np.float32)
        w = w_orig.copy()
        active_initial = (w > 0.0001) & ~rigid_mask
        if not np.any(active_initial):
            continue

        domain_mask = allowed_mask if (allowed_mask is not None) else active_initial

        for _ in range(iters):
            n_sum = np.zeros(n_verts, dtype=np.float32)
            np.add.at(n_sum, e0, w[e1])
            np.add.at(n_sum, e1, w[e0])
            avg_w = np.where(has_n, n_sum / denom_cnt, w)
            w = np.where(rigid_mask, w, (1.0 - alpha) * w + alpha * avg_w)
            if lock_registered:
                w[~domain_mask & ~rigid_mask] = 0.0

        diff_mask = (np.abs(w - w_orig) > 1e-4) & ~rigid_mask
        if not np.any(diff_mask):
            continue
        rem_idx = np.nonzero(diff_mask & (w <= 0.0005))[0].tolist()
        if rem_idx:
            vg.remove(rem_idx)
        add_idx = np.nonzero(diff_mask & (w > 0.0005))[0].tolist()
        for vi in add_idx:
            vg.add([vi], max(0.0, min(1.0, float(w[vi]))), 'REPLACE')


def normalize_overlapping_bone_weights(target_objs, active_bones, max_total_weight=0.80):
    """
    인접 물리 본들의 영향 영역이 겹치는 정점에서 가중치 합이 max_total_weight를 초과하지 않도록
    본 간 비율을 보존하면서 부드럽게 크로스 블렌딩합니다.
    """
    if not target_objs or len(active_bones) < 2:
        return 0

    valid_objs = [o for o in target_objs if o and o.type == 'MESH']
    total_clamped = 0

    for obj in valid_objs:
        n_verts = len(obj.data.vertices)
        if n_verts == 0:
            continue

        vg_dict = {}
        for bn in active_bones:
            vg = obj.vertex_groups.get(f"XXMI_{bn}")
            if not vg:
                if bn in ("L", "Breast.L"):
                    vg = obj.vertex_groups.get(VG_BREAST_L)
                elif bn in ("R", "Breast.R"):
                    vg = obj.vertex_groups.get(VG_BREAST_R)
            if vg:
                vg_dict[bn] = vg

        if len(vg_dict) < 2:
            continue

        gmap = {vg.index: bn for bn, vg in vg_dict.items()}
        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        if vg_rigid:
            gmap[vg_rigid.index] = "__rigid__"
        arrs = read_vertex_group_arrays(obj, gmap)

        weight_matrix = np.zeros((len(vg_dict), n_verts), dtype=np.float32)
        bn_keys = list(vg_dict.keys())
        for row_idx, bn in enumerate(bn_keys):
            weight_matrix[row_idx] = arrs.get(bn, np.zeros(n_verts, dtype=np.float32))

        sum_w = weight_matrix.sum(axis=0)
        r_data = arrs.get("__rigid__")
        rigid_mask = (r_data > 0.5) if r_data is not None else np.zeros(n_verts, dtype=bool)

        active_counts = (weight_matrix > 0.001).sum(axis=0)
        over_mask = (active_counts >= 2) & (sum_w > max_total_weight) & ~rigid_mask

        if not np.any(over_mask):
            continue

        over_idx = np.nonzero(over_mask)[0]
        for vi in over_idx.tolist():
            s = float(sum_w[vi])
            scale_factor = max_total_weight / s
            for row_idx, bn in enumerate(bn_keys):
                w_orig = float(weight_matrix[row_idx, vi])
                if w_orig > 0.0001:
                    new_w = w_orig * scale_factor
                    vg_dict[bn].add([vi], max(0.0005, min(1.0, new_w)), 'REPLACE')
            total_clamped += 1

    return total_clamped


def synchronize_coincident_vertices_across_objects(target_objs, vg_names=None, tol=0.0002):
    """
    모든 대상 오브젝트에 걸쳐 3D 공간 상에서 동일한 위치(기본 0.2mm 이내)를 공유하는
    모든 정점(UV 심, 하드 엣지 분리점 등)의 가중치를 단일 패스 KD-Tree로 고속 동기화합니다.
    """
    if not target_objs:
        return 0

    valid_objs = [o for o in target_objs if o and o.type == 'MESH' and len(o.data.vertices) > 0]
    if not valid_objs:
        return 0

    if vg_names is None:
        vg_set = set()
        for obj in valid_objs:
            for vg in obj.vertex_groups:
                if vg.name.startswith("XXMI_") and vg.name not in (VG_RIGID, "XXMI_Role_Static", "XXMI_Physics"):
                    vg_set.add(vg.name)
        vg_names = sorted(list(vg_set))

    if not vg_names:
        return 0

    num_vgs = len(vg_names)
    obj_entries = []
    active_pts = []
    active_meta = []

    for o_idx, obj in enumerate(valid_objs):
        gmap = {}
        vg_objs = []
        for bi, vgn in enumerate(vg_names):
            vg = obj.vertex_groups.get(vgn)
            vg_objs.append(vg)
            if vg:
                gmap[vg.index] = f"b_{bi}"
        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        if vg_rigid:
            gmap[vg_rigid.index] = "rigid"

        arrs = read_vertex_group_arrays(obj, gmap)
        world = world_vertex_positions(obj)
        n_verts = len(world)
        e0, e1 = mesh_edge_arrays(obj.data)

        w_mat = np.zeros((num_vgs, n_verts), dtype=np.float32)
        for bi in range(num_vgs):
            if f"b_{bi}" in arrs:
                w_mat[bi] = arrs[f"b_{bi}"]
        rigid = (arrs.get("rigid", np.zeros(n_verts, dtype=np.float32)) > 0.5)

        obj_entries.append({
            "obj": obj,
            "vg_objs": vg_objs,
            "world": world,
            "w_mat": w_mat,
            "rigid": rigid,
            "e0": e0,
            "e1": e1,
            "n": n_verts,
        })

        act_mask = (w_mat.max(axis=0) > 0.0001) | rigid
        act_vis = np.nonzero(act_mask)[0]
        for vi in act_vis.tolist():
            active_pts.append(world[vi])
            active_meta.append((o_idx, vi, bool(rigid[vi])))

    if not active_pts:
        return 0

    act_pts_arr = np.array(active_pts, dtype=np.float64)
    bmin = act_pts_arr.min(axis=0) - tol * 2.0
    bmax = act_pts_arr.max(axis=0) + tol * 2.0

    kd = KDTree(len(active_pts))
    for k, pt in enumerate(active_pts):
        kd.insert(Vector(pt), k)
    kd.balance()

    synced_count = 0

    for o_idx, entry in enumerate(obj_entries):
        world = entry["world"]
        w_mat = entry["w_mat"]
        rigid = entry["rigid"]
        e0 = entry["e0"]
        e1 = entry["e1"]
        n_v = entry["n"]
        obj = entry["obj"]
        vg_objs = entry["vg_objs"]

        in_box = (
            ~rigid
            & (world[:, 0] >= bmin[0]) & (world[:, 0] <= bmax[0])
            & (world[:, 1] >= bmin[1]) & (world[:, 1] <= bmax[1])
            & (world[:, 2] >= bmin[2]) & (world[:, 2] <= bmax[2])
        )
        cand_vis = np.nonzero(in_box)[0]
        if len(cand_vis) == 0:
            continue

        # 각 본별로 인접 정점에 이미 가중치가 있는지 확인하여 비가중치 메쉬 섬의 단일 정점만 끌려가 가시(Spike)가 생기는 현상 차단
        has_weighted_nbr = np.zeros((num_vgs, n_v), dtype=bool)
        if len(e0) > 0:
            for bi in range(num_vgs):
                act_b = w_mat[bi] > 0.001
                if np.any(act_b):
                    nb_m = np.zeros(n_v, dtype=bool)
                    nb_m[e0] |= act_b[e1]
                    nb_m[e1] |= act_b[e0]
                    has_weighted_nbr[bi] = nb_m

        updates_by_bi = [[] for _ in range(num_vgs)]
        removes_by_bi = [[] for _ in range(num_vgs)]

        for vi in cand_vis.tolist():
            hits = kd.find_range(Vector(world[vi]), tol)
            if not hits:
                continue

            min_hit_d = min(h[2] for h in hits)
            rig_hit_k = None
            for _, hk, _ in hits:
                if active_meta[hk][2]:
                    rig_hit_k = hk
                    break

            for bi in range(num_vgs):
                cur_w = float(w_mat[bi, vi])
                if rig_hit_k is not None:
                    ro_idx, r_vi, _ = active_meta[rig_hit_k]
                    target_w = float(obj_entries[ro_idx]["w_mat"][bi, r_vi])
                else:
                    if cur_w <= 0.0001 and not has_weighted_nbr[bi, vi] and min_hit_d > 1e-5:
                        continue
                    target_w = cur_w
                    for _, hk, _ in hits:
                        ho_idx, h_vi, _ = active_meta[hk]
                        hw = float(obj_entries[ho_idx]["w_mat"][bi, h_vi])
                        if hw > target_w:
                            target_w = hw

                if abs(cur_w - target_w) > 1e-4:
                    w_mat[bi, vi] = target_w
                    if target_w > 0.0005:
                        updates_by_bi[bi].append((vi, max(0.0, min(1.0, target_w))))
                    elif target_w <= 0.0001 and cur_w > 0.0001:
                        removes_by_bi[bi].append(vi)
                    synced_count += 1

        # 동기화 후 고립된 단일 정점 가시(Isolated 1-Vertex Spike) 제거
        if len(e0) > 0:
            for bi in range(num_vgs):
                wb = w_mat[bi]
                if wb.max() <= 0.005:
                    continue
                max_only_nb = np.zeros(n_v, dtype=np.float32)
                np.maximum.at(max_only_nb, e0, wb[e1])
                np.maximum.at(max_only_nb, e1, wb[e0])
                has_edge = np.zeros(n_v, dtype=bool)
                has_edge[e0] = True
                has_edge[e1] = True
                spike_vis = np.nonzero(~rigid & has_edge & (wb > 0.015) & (max_only_nb < 0.002))[0]
                if len(spike_vis) > 0:
                    removes_by_bi[bi].extend(spike_vis.tolist())
                    wb[spike_vis] = 0.0

        for bi in range(num_vgs):
            if not updates_by_bi[bi] and not removes_by_bi[bi]:
                continue
            vg = vg_objs[bi] or obj.vertex_groups.new(name=vg_names[bi])
            for vi, nw in updates_by_bi[bi]:
                if w_mat[bi, vi] > 0.0005:
                    vg.add([vi], nw, 'REPLACE')
            if removes_by_bi[bi]:
                vg.remove(list(set(removes_by_bi[bi])))

    return synced_count


def smooth_boundary_gradient_taper(target_objs, vg_names, max_delta=0.08, passes=3, seam_locked_by_obj=None):
    """
    물리 본 경계면에서 급격한 가중치 절벽이나 강체-연질 봉합선(Seam)의 급격한 단차로 인해
    폴리곤이 찢어지는 현상을 방지하기 위해, 연결된 메쉬 엣지를 따라 양방향 그라데이션 완만화(Taper) 및
    고립 정점 가시(Spike)/구멍(Hole) 보정을 적용합니다.
    """
    valid_objs = [o for o in target_objs if o and o.type == 'MESH' and len(o.data.vertices) > 0]
    if not valid_objs or not vg_names:
        return 0

    total_smoothed = 0
    for obj in valid_objs:
        mesh = obj.data
        n_verts = len(mesh.vertices)
        if n_verts == 0 or len(mesh.edges) == 0:
            continue

        e0, e1 = mesh_edge_arrays(mesh)
        if len(e0) == 0:
            continue

        has_edge = np.zeros(n_verts, dtype=bool)
        has_edge[e0] = True
        has_edge[e1] = True

        gmap = {}
        vg_map = {}
        for vgn in vg_names:
            vg = obj.vertex_groups.get(vgn)
            if vg:
                gmap[vg.index] = vgn
                vg_map[vgn] = vg
        if not vg_map:
            continue

        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        if vg_rigid:
            gmap[vg_rigid.index] = "__rigid__"

        arrs = read_vertex_group_arrays(obj, gmap)
        r_data = arrs.get("__rigid__")
        r_arr = (r_data > 0.5) if r_data is not None else np.zeros(n_verts, dtype=bool)

        seam_locked = None
        if seam_locked_by_obj and obj in seam_locked_by_obj:
            seam_locked = seam_locked_by_obj[obj]
        if seam_locked is None:
            seam_locked = np.zeros(n_verts, dtype=bool)

        locked_mask = r_arr | seam_locked
        has_seam_locked = bool(np.any(seam_locked))
        if has_seam_locked:
            near_seam_mask = dilate_mask_topological(seam_locked, e0, e1, steps=6) & ~locked_mask
        else:
            near_seam_mask = np.zeros(n_verts, dtype=bool)

        down_allowed_mask = ~locked_mask & ~near_seam_mask

        for vg_name, vg in vg_map.items():
            w_orig = arrs.get(vg_name, np.zeros(n_verts, dtype=np.float32))
            if w_orig.max() <= 0.005:
                continue
            w = w_orig.copy()

            # 0. 고립된 단일 정점 가시(Spike) 제거 및 선택 누락 구멍(Hole) 메우기
            max_only_nb = np.zeros(n_verts, dtype=np.float32)
            np.maximum.at(max_only_nb, e0, w[e1])
            np.maximum.at(max_only_nb, e1, w[e0])
            spike_mask = down_allowed_mask & has_edge & (w > 0.015) & (max_only_nb < 0.002)
            if np.any(spike_mask):
                w[spike_mask] = 0.0

            min_only_nb = np.full(n_verts, 1e9, dtype=np.float32)
            np.minimum.at(min_only_nb, e0, w[e1])
            np.minimum.at(min_only_nb, e1, w[e0])
            hole_mask = down_allowed_mask & has_edge & (w < 0.002) & (min_only_nb > 0.04) & (min_only_nb < 10.0)
            if np.any(hole_mask):
                w[hole_mask] = 0.5 * (min_only_nb[hole_mask] + max_only_nb[hole_mask])

            for _ in range(passes):
                if has_seam_locked:
                    max_nb = w.copy()
                    np.maximum.at(max_nb, e0, w[e1])
                    np.maximum.at(max_nb, e1, w[e0])
                    up_diff = max_nb - w
                    up_mask = near_seam_mask & (up_diff > max_delta)
                    if np.any(up_mask):
                        w[up_mask] += (up_diff[up_mask] - max_delta) * 0.45

                min_nb = w.copy()
                np.minimum.at(min_nb, e0, w[e1])
                np.minimum.at(min_nb, e1, w[e0])
                down_diff = w - min_nb
                down_mask = down_allowed_mask & (w > 0.005) & (down_diff > max_delta)
                if np.any(down_mask):
                    w[down_mask] -= (down_diff[down_mask] - max_delta) * 0.45

            diff_mask = (np.abs(w - w_orig) > 1e-4) & ~locked_mask
            if not np.any(diff_mask):
                continue

            rem_vis = np.nonzero(diff_mask & (w <= 0.0005))[0].tolist()
            if rem_vis:
                vg.remove(rem_vis)
            add_vis = np.nonzero(diff_mask & (w > 0.0005))[0].tolist()
            for vi in add_vis:
                vg.add([vi], max(0.0, min(1.0, float(w[vi]))), 'REPLACE')
            total_smoothed += len(rem_vis) + len(add_vis)

    return total_smoothed


def _barycentric_weights_3d(p, a, b, c):
    """3D 공간의 점 p를 삼각형 (a, b, c) 평면에 투영한 무게중심 좌표 (u, v, w)를 반환합니다."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    w = max(0.0, min(1.0, w))
    s = u + v + w
    if s > 1e-8:
        return u / s, v / s, w / s
    return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0


def _build_coincident_sync_batches(groups, rigid_mask):
    """Pack disjoint groups for simultaneous updates, preserving overlap order."""
    batches = []
    pending = []
    seen = set()

    def flush():
        sizes = np.fromiter((len(group) for group in pending), dtype=np.intp)
        vertices = np.concatenate(pending).astype(np.intp, copy=False)
        offsets = np.cumsum(sizes) - sizes
        rigid = rigid_mask[vertices]
        rigid_positions = np.where(rigid, np.arange(len(vertices)), len(vertices))
        rigid_first = np.minimum.reduceat(rigid_positions, offsets)
        anchored_groups = np.flatnonzero(rigid_first != len(vertices))
        group_indices = np.repeat(np.arange(len(sizes)), sizes)
        batches.append((
            vertices, offsets, sizes, anchored_groups,
            vertices[rigid_first[anchored_groups]], vertices[~rigid], group_indices[~rigid],
        ))
        pending.clear()
        seen.clear()

    for group in groups:
        if not seen.isdisjoint(group):
            flush()
        pending.append(group)
        seen.update(group)
    if pending:
        flush()
    return batches


def enforce_radial_monotonic_non_penetration(target_objs, bone_info, active_bones, search_radius=0.014):
    """
    [BVH 삼각망 무게중심 투영 기반 다층 쉘 등각 동기화 (Conformal Multi-Shell Synchronization)]:
    활성 물리 영역(in_region_mask)의 국소 서브메쉬만 추출하고 NumPy 행렬 연산으로 변형 BVH를 구축하여
    다층 메쉬(속살-겉옷) 관통을 원천 봉쇄합니다.
    """
    if not target_objs or not active_bones or not bone_info:
        return 0

    valid_objs = [o for o in target_objs if o and o.type == 'MESH' and len(o.data.vertices) > 0]
    if not valid_objs:
        return 0

    bone_heads = []
    bone_radii = []
    for bname in active_bones:
        bentry = bone_info.get(bname)
        if not bentry:
            b_low = bname.lower()
            for k, e in bone_info.items():
                if k.lower() == b_low or e["bname"].lower() == b_low:
                    bentry = e
                    break
        if bentry:
            bone_heads.append(np.array(bentry["head"], dtype=np.float64))
            bone_radii.append(max(0.02, float(bentry.get("radius", 0.08))))

    if not bone_heads:
        return 0

    bone_heads_arr = np.vstack(bone_heads)
    num_bones = len(active_bones)
    vg_names = [f"XXMI_{bn}" for bn in active_bones]
    max_rad = max(bone_radii) * 1.65

    obj_states = []
    cand_shells = {}

    for o_idx, obj in enumerate(valid_objs):
        mesh = obj.data
        mesh.calc_loop_triangles()
        world = world_vertex_positions(obj)
        n_v = len(world)
        n_tris = len(mesh.loop_triangles)
        if n_v == 0 or n_tris == 0:
            continue

        diff_all = world[:, None, :] - bone_heads_arr[None, :, :]
        dists_all = np.linalg.norm(diff_all, axis=2)
        best_b_idx = np.argmin(dists_all, axis=1)
        near_bone_dist = dists_all[np.arange(n_v), best_b_idx]
        best_diff = diff_all[np.arange(n_v), best_b_idx]
        norms = np.linalg.norm(best_diff, axis=1, keepdims=True)
        out_dirs_np = np.where(norms > 1e-8, best_diff / np.maximum(1e-8, norms), np.array([[0.0, -1.0, 0.0]]))

        gmap = {}
        vg_rigid = obj.vertex_groups.get(VG_RIGID)
        if vg_rigid:
            gmap[vg_rigid.index] = "rigid"
        for bi, vgn in enumerate(vg_names):
            vg = obj.vertex_groups.get(vgn)
            if vg:
                gmap[vg.index] = f"b_{bi}"

        arrs = read_vertex_group_arrays(obj, gmap)
        rigid_mask = (arrs.get("rigid", np.zeros(n_v, dtype=np.float32)) > 0.5)
        w_mat = np.zeros((num_bones, n_v), dtype=np.float32)
        for bi in range(num_bones):
            w_mat[bi] = arrs.get(f"b_{bi}", np.zeros(n_v, dtype=np.float32))

        w_sum = w_mat.sum(axis=0)
        in_region_mask = (near_bone_dist <= max_rad) | (w_sum > 0.0005)
        if not np.any(in_region_mask):
            continue

        e0, e1 = mesh_edge_arrays(mesh)
        comp_labels = label_components(n_v, e0, e1)

        tri_verts = np.empty(n_tris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri_verts)
        tri_verts = tri_verts.reshape(-1, 3)
        tri_in_reg = in_region_mask[tri_verts[:, 0]] | in_region_mask[tri_verts[:, 1]] | in_region_mask[tri_verts[:, 2]]
        reg_tris = tri_verts[tri_in_reg]
        if len(reg_tris) == 0:
            continue

        reg_tri_cids = comp_labels[reg_tris[:, 0]]

        reg_vis = np.nonzero(in_region_mask)[0]
        kd_self = KDTree(len(reg_vis))
        for k, vi in enumerate(reg_vis.tolist()):
            kd_self.insert(Vector(world[vi]), vi)
        kd_self.balance()

        coincident_groups = []
        coincident_map = {}
        visited = np.zeros(n_v, dtype=bool)
        for vi in reg_vis.tolist():
            if visited[vi]:
                continue
            hits = kd_self.find_range(Vector(world[vi]), 0.0002)
            grp = [h[1] for h in hits]
            for g_vi in grp:
                visited[g_vi] = True
                coincident_map[g_vi] = grp
            if len(grp) > 1:
                coincident_groups.append(grp)

        st_idx = len(obj_states)
        obj_states.append({
            "obj": obj,
            "world": world,
            "out_dirs_np": out_dirs_np,
            "rigid_mask": rigid_mask,
            "w_mat": w_mat,
            "w_orig": w_mat.copy(),
            "in_region_mask": in_region_mask,
            "coincident_batches": _build_coincident_sync_batches(coincident_groups, rigid_mask),
            "coincident_map": coincident_map,
        })

        shell_vert_mask = (w_sum > 0.0005) | (rigid_mask & in_region_mask)
        uniq_c = np.unique(comp_labels[shell_vert_mask])
        for cid in uniq_c.tolist():
            cid = int(cid)
            c_mask = (comp_labels == cid)
            is_rigid_shell = float(np.mean(rigid_mask[c_mask])) > 0.5
            active_c_vis = np.nonzero(c_mask & (shell_vert_mask if is_rigid_shell else ((w_sum > 0.0005) & ~rigid_mask)))[0]
            if len(active_c_vis) < 3:
                continue

            c_tris_arr = reg_tris[reg_tri_cids == cid]
            if len(c_tris_arr) == 0:
                continue

            c_vis = np.unique(c_tris_arr)
            global_to_local = np.full(n_v, -1, dtype=np.int32)
            global_to_local[c_vis] = np.arange(len(c_vis), dtype=np.int32)

            local_tris_arr = global_to_local[c_tris_arr]
            local_tris = [tuple(row) for row in local_tris_arr.tolist()]
            valid_global_tris = [tuple(row) for row in c_tris_arr.tolist()]
            local_world = world[c_vis]
            local_verts = [Vector(pt) for pt in local_world.tolist()]

            bvh = BVHTree.FromPolygons(local_verts, local_tris)
            cand_shells[(st_idx, cid)] = {
                "o_idx": st_idx,
                "cid": cid,
                "c_vis": c_vis,
                "local_world": local_world,
                "active_c_vis": active_c_vis,
                "bvh": bvh,
                "local_tris": local_tris,
                "global_tris": valid_global_tris,
                "is_rigid_shell": is_rigid_shell,
            }

    if len(cand_shells) < 2:
        return 0

    def _sync_in_memory_coincident(st):
        w_m = st["w_mat"]
        for vertices, offsets, sizes, anchored, anchors, movable, groups in st["coincident_batches"]:
            values = np.add.reduceat(w_m[:, vertices], offsets, axis=1)
            np.divide(values, sizes, out=values)
            values[:, anchored] = w_m[:, anchors]
            w_m[:, movable] = values[:, groups]

    for st in obj_states:
        _sync_in_memory_coincident(st)

    shell_keys = list(cand_shells.keys())
    outer_of = {k: set() for k in shell_keys}
    for key_i in shell_keys:
        sh_i = cand_shells[key_i]
        if sh_i["is_rigid_shell"]:
            continue
        st_i = obj_states[sh_i["o_idx"]]
        world_i = st_i["world"]
        out_dirs_np_i = st_i["out_dirs_np"]
        act_vis_i = sh_i["active_c_vis"]

        step_i = max(1, len(act_vis_i) // 250)
        sample_vis_i = act_vis_i[::step_i]

        for key_j in shell_keys:
            if key_i == key_j:
                continue
            sh_j = cand_shells[key_j]
            bvh_j = sh_j["bvh"]
            max_outer_d = 0.012 if sh_j["is_rigid_shell"] else 0.008
            ds_list = []
            for vi in sample_vis_i.tolist():
                p_i = Vector(world_i[vi])
                loc, norm, tidx, dist = bvh_j.find_nearest(p_i, max_outer_d)
                if loc is not None and norm is not None and 0.00025 <= dist <= max_outer_d:
                    od_v = Vector(out_dirs_np_i[vi])
                    n_vec = Vector(norm)
                    if n_vec.dot(od_v) < 0.0:
                        n_vec = -n_vec
                    ds = (loc - p_i).dot(n_vec)
                    ds_list.append(ds)
            min_req = max(5, int(len(sample_vis_i) * 0.12))
            if len(ds_list) >= min_req:
                arr = np.array(ds_list, dtype=np.float64)
                if float(np.mean(arr > 0.0003)) >= 0.75 and float(np.median(arr)) >= 0.0005:
                    outer_of[key_i].add(key_j)

    ordered_keys = sorted(shell_keys, key=lambda k: len(outer_of[k]))
    total_adjusted = 0

    for key_i in ordered_keys:
        sh_i = cand_shells[key_i]
        if sh_i["is_rigid_shell"]:
            continue
        outers = outer_of[key_i]
        if not outers:
            continue
        st_i = obj_states[sh_i["o_idx"]]
        world_i = st_i["world"]
        out_dirs_np_i = st_i["out_dirs_np"]
        w_mat_i = st_i["w_mat"]
        w_orig_i = st_i["w_orig"]

        proj_map_i = {}
        for vi in sh_i["active_c_vis"].tolist():
            p_i = Vector(world_i[vi])
            od_i = Vector(out_dirs_np_i[vi])

            best_hit = None
            best_dist = 1e9
            for key_j in outers:
                sh_j = cand_shells[key_j]
                loc, norm, tidx, dist = sh_j["bvh"].find_nearest(p_i, search_radius)
                if loc is not None and norm is not None and tidx is not None and dist < best_dist:
                    n_vec = Vector(norm)
                    if n_vec.dot(od_i) < 0.0:
                        n_vec = -n_vec
                    dvec = loc - p_i
                    d_norm = dvec.dot(n_vec)
                    d_tang = (dvec - d_norm * n_vec).length
                    norm_min = -0.002 if sh_j["is_rigid_shell"] else -0.0005
                    tang_limit = 0.012 if sh_j["is_rigid_shell"] else 0.008
                    if d_norm >= norm_min and d_tang <= tang_limit:
                        best_dist = dist
                        best_hit = (sh_j, loc, int(tidx), d_norm, d_tang)

            if best_hit is not None:
                sh_j, loc, tidx, d_norm, d_tang = best_hit
                st_j = obj_states[sh_j["o_idx"]]
                world_j = st_j["world"]
                w_mat_j = st_j["w_mat"]
                t0, t1, t2 = sh_j["global_tris"][tidx]
                bu, bv, bw = _barycentric_weights_3d(
                    loc, Vector(world_j[t0]), Vector(world_j[t1]), Vector(world_j[t2])
                )

                if sh_j["is_rigid_shell"]:
                    alpha = 1.0 if d_tang <= 0.006 else max(0.0, (0.012 - d_tang) / 0.006)
                else:
                    alpha = 1.0 if d_tang <= 0.0025 else max(0.0, (0.008 - d_tang) / 0.0055)
                proj_map_i[vi] = (sh_j, t0, t1, t2, bu, bv, bw, alpha, float(w_mat_i[0, vi]) if num_bones > 0 else 0.0)
                for bi in range(num_bones):
                    w_tri = float(bu * w_mat_j[bi, t0] + bv * w_mat_j[bi, t1] + bw * w_mat_j[bi, t2])
                    w_mat_i[bi, vi] = alpha * w_tri + (1.0 - alpha) * float(w_mat_i[bi, vi])
                total_adjusted += 1
        sh_i["proj_map"] = proj_map_i

    for st in obj_states:
        _sync_in_memory_coincident(st)

    test_disp_mats = [
        np.tile(np.array([[0.0, -0.035, -0.025]], dtype=np.float64), (num_bones, 1)),
        np.tile(np.array([[0.0, 0.035, -0.025]], dtype=np.float64), (num_bones, 1)),
        np.tile(np.array([[0.0, 0.0, -0.040]], dtype=np.float64), (num_bones, 1)),
        np.tile(np.array([[0.0, -0.035, 0.035]], dtype=np.float64), (num_bones, 1)),
        np.tile(np.array([[0.0, 0.035, 0.035]], dtype=np.float64), (num_bones, 1)),
        np.array([
            [0.015, 0.030, -0.030] if (bi % 2 == 0) else [-0.015, -0.020, 0.030]
            for bi in range(num_bones)
        ], dtype=np.float64),
    ]

    rest_overlaps = {}
    active_shell_pairs = []
    for key_i in ordered_keys:
        sh_i = cand_shells[key_i]
        proj_map_i = sh_i.get("proj_map", {})
        if not proj_map_i:
            continue
        projected_outers = {entry[0]["cid"] for entry in proj_map_i.values()}
        for key_j in outer_of[key_i]:
            sh_j = cand_shells[key_j]
            if sh_j["cid"] in projected_outers:
                rest_overlaps[(key_i, key_j)] = set(sh_j["bvh"].overlap(sh_i["bvh"]))
                active_shell_pairs.append((key_i, key_j))

    for _iter in range(10):
        any_overlap_fixed = False
        for key_i, key_j in active_shell_pairs:
            sh_i = cand_shells[key_i]
            st_i = obj_states[sh_i["o_idx"]]
            w_mat_i = st_i["w_mat"]
            rig_i = st_i["rigid_mask"]
            c_vis_i = sh_i["c_vis"]
            local_world_i = sh_i["local_world"]
            local_tris_i = sh_i["local_tris"]
            global_tris_i = sh_i["global_tris"]
            proj_map_i = sh_i.get("proj_map", {})

            sh_j = cand_shells[key_j]
            st_j = obj_states[sh_j["o_idx"]]
            w_mat_j = st_j["w_mat"]
            rig_j = st_j["rigid_mask"]
            c_vis_j = sh_j["c_vis"]
            local_world_j = sh_j["local_world"]
            local_tris_j = sh_j["local_tris"]
            global_tris_j = sh_j["global_tris"]
            rest_ov = rest_overlaps.get((key_i, key_j), set())

            w_sub_i = w_mat_i[:, c_vis_i].T.astype(np.float64)
            w_sub_j = w_mat_j[:, c_vis_j].T.astype(np.float64)

            bad_pairs = set()
            for disp_mat in test_disp_mats:
                pts_i_def = (local_world_i + w_sub_i @ disp_mat).tolist()
                pts_j_def = (local_world_j + w_sub_j @ disp_mat).tolist()
                bvh_i_def = BVHTree.FromPolygons(pts_i_def, local_tris_i)
                bvh_j_def = BVHTree.FromPolygons(pts_j_def, local_tris_j)
                ov = set(bvh_j_def.overlap(bvh_i_def)) - rest_ov
                if ov:
                    bad_pairs.update(ov)

            if not bad_pairs:
                continue

            any_overlap_fixed = True
            prev_proj = {}
            for vi, (p_sh_j, t0, t1, t2, bu, bv, bw, alpha, _) in proj_map_i.items():
                if p_sh_j is sh_j and not rig_i[vi]:
                    prev_proj[vi] = [
                        float(bu * w_mat_j[bi, t0] + bv * w_mat_j[bi, t1] + bw * w_mat_j[bi, t2])
                        for bi in range(num_bones)
                    ]

            cmap_j = st_j["coincident_map"]
            cmap_i = st_i["coincident_map"]
            c_accum = {}
            for tj_idx, ti_idx in bad_pairs:
                c0, c1, c2 = global_tris_j[tj_idx]
                s0, s1, s2 = global_tris_i[ti_idx]
                tw_vec = [
                    float(
                        w_mat_j[bi, c0] + w_mat_j[bi, c1] + w_mat_j[bi, c2]
                        + w_mat_i[bi, s0] + w_mat_i[bi, s1] + w_mat_i[bi, s2]
                    ) / 6.0
                    for bi in range(num_bones)
                ]
                for cv in (c0, c1, c2):
                    for cv_twin in cmap_j.get(cv, [cv]):
                        if not rig_j[cv_twin]:
                            c_accum.setdefault(cv_twin, []).append(tw_vec)

            for cv, tw_list in c_accum.items():
                n_h = float(len(tw_list))
                for bi in range(num_bones):
                    tw = sum(v[bi] for v in tw_list) / n_h
                    w_mat_j[bi, cv] = 0.50 * tw + 0.50 * float(w_mat_j[bi, cv])

            _sync_in_memory_coincident(st_j)

            for vi, (p_sh_j, t0, t1, t2, bu, bv, bw, alpha, _) in proj_map_i.items():
                if vi in prev_proj:
                    old_vec = prev_proj[vi]
                    for bi in range(num_bones):
                        new_w_tri = float(bu * w_mat_j[bi, t0] + bv * w_mat_j[bi, t1] + bw * w_mat_j[bi, t2])
                        w_mat_i[bi, vi] = max(0.0, float(w_mat_i[bi, vi]) + alpha * (new_w_tri - old_vec[bi]))

            s_accum = {}
            for tj_idx, ti_idx in bad_pairs:
                c0, c1, c2 = global_tris_j[tj_idx]
                s0, s1, s2 = global_tris_i[ti_idx]
                c_mean_vec = [
                    float(w_mat_j[bi, c0] + w_mat_j[bi, c1] + w_mat_j[bi, c2]) / 3.0
                    for bi in range(num_bones)
                ]
                for sv in (s0, s1, s2):
                    for sv_twin in cmap_i.get(sv, [sv]):
                        if not rig_i[sv_twin]:
                            s_accum.setdefault(sv_twin, []).append(c_mean_vec)

            blend_to_outer = 0.85 if sh_j["is_rigid_shell"] else 0.70
            for sv, cm_list in s_accum.items():
                n_h = float(len(cm_list))
                for bi in range(num_bones):
                    cm = sum(v[bi] for v in cm_list) / n_h
                    w_mat_i[bi, sv] = blend_to_outer * cm + (1.0 - blend_to_outer) * float(w_mat_i[bi, sv])
                total_adjusted += 1

            _sync_in_memory_coincident(st_i)

        if not any_overlap_fixed:
            break

    for st in obj_states:
        obj = st["obj"]
        w_mat = st["w_mat"]
        w_orig = st["w_orig"]
        rigid_mask = st["rigid_mask"]

        for bi, vgn in enumerate(vg_names):
            vg = obj.vertex_groups.get(vgn) or obj.vertex_groups.new(name=vgn)
            diff_mask = (np.abs(w_mat[bi] - w_orig[bi]) > 1e-4) & ~rigid_mask
            if not np.any(diff_mask):
                continue
            rem_vis = np.nonzero(diff_mask & (w_mat[bi] <= 0.0005))[0].tolist()
            if rem_vis:
                vg.remove(rem_vis)
            add_vis = np.nonzero(diff_mask & (w_mat[bi] > 0.0005))[0].tolist()
            for vi in add_vis:
                vg.add([vi], max(0.0, min(1.0, float(w_mat[bi, vi]))), 'REPLACE')

    return total_adjusted
