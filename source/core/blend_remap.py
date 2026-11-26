"""
XXMI Custom Physics - Core Blend Buffer (vb2) Bone Weight Remapping API
모드 원본 Blend.buf에서 특정 바닐라 본 인덱스들의 가중치를 대상 베이스 본으로 재할당하여
인게임 토글 ON 전용 무손실 커스텀 블렌드 버퍼(vb2)를 생성합니다.
"""

import struct


def remap_blend_buffer_bones(
    orig_blend_path: str,
    out_blend_path: str,
    source_bones=(1, 12, 13),
    target_bone: int = 0
) -> int:
    """
    모드 원본 Blend.buf에서 source_bones(예: 바닐라 꽁지머리 본 1, 12, 13 등)에 할당된 가중치를
    target_bone(기본값 0, Head 등)으로 안전하게 재매핑하여 토글 전용 버퍼를 생성합니다.
    원본 파일은 일절 수정하지 않습니다.

    반환: 수정된 버텍스 수
    """
    try:
        with open(orig_blend_path, 'rb') as f:
            data = bytearray(f.read())
        stride = 32
        count = len(data) // stride
        modified = 0
        src_set = set(source_bones)

        for i in range(count):
            offset = i * stride
            weights = list(struct.unpack("<4f", data[offset : offset + 16]))
            indices = list(struct.unpack("<4I", data[offset + 16 : offset + 32]))

            if any(idx in src_set for idx, wt in zip(indices, weights) if wt > 0.0001):
                modified += 1
                bone_dict = {}
                for idx, wt in zip(indices, weights):
                    if wt <= 0.0001:
                        continue
                    final_bone = target_bone if idx in src_set else idx
                    bone_dict[final_bone] = bone_dict.get(final_bone, 0.0) + wt

                sorted_bones = sorted(bone_dict.items(), key=lambda x: x[1], reverse=True)[:4]
                total_w = sum(w for b, w in sorted_bones)
                new_weights = [0.0, 0.0, 0.0, 0.0]
                new_indices = [0, 0, 0, 0]
                for slot, (b, w) in enumerate(sorted_bones):
                    new_indices[slot] = b
                    new_weights[slot] = (w / total_w) if total_w > 0.0001 else 0.0

                data[offset : offset + 16] = struct.pack("<4f", *new_weights)
                data[offset + 16 : offset + 32] = struct.pack("<4I", *new_indices)

        if modified > 0:
            with open(out_blend_path, 'wb') as f:
                f.write(data)
            return modified
    except Exception:
        pass
    return 0


# XXMI's four float32 weights followed by four uint32 palette indices.
NATIVE_BLEND_STRIDE = 32


def native_skinning_override(original, positions, dominant_slots, roots, unaffected, support_groups=None):
    """Bind selected vertices to the dominant native support near each authored root."""
    import numpy as np

    if len(original) != len(positions) * NATIVE_BLEND_STRIDE:
        raise ValueError("Blend 버퍼의 정점 수 또는 32바이트 레이아웃이 Position 버퍼와 다릅니다.")
    dtype = np.dtype([("weights", "<f4", 4), ("bones", "<u4", 4)])
    source = np.frombuffer(original, dtype=dtype)
    result = source.copy()
    valid = np.isfinite(source["weights"]).all(axis=1) & (source["weights"].sum(axis=1) > 1e-5)
    group_votes = {}
    slots_by_group = {}
    for slot in np.unique(dominant_slots[dominant_slots >= 0]):
        distance = np.linalg.norm(positions - roots[slot], axis=1)
        candidates = np.flatnonzero(valid & unaffected & (distance <= 0.12))
        if not len(candidates):
            candidates = np.flatnonzero(valid & (distance <= 0.12))
        if not len(candidates):
            raise ValueError("헤어 뿌리 부근에서 원본 가중치가 있는 지지 정점을 찾지 못했습니다.")

        candidates = candidates[np.argsort(distance[candidates], kind="stable")]
        _, first = np.unique(positions[candidates], axis=0, return_index=True)
        samples = candidates[np.sort(first)[:12]]
        scores = source["weights"][samples] / np.maximum(distance[samples, None], 0.002)
        bones, groups = np.unique(source["bones"][samples], return_inverse=True)
        totals = np.bincount(groups.ravel(), weights=scores.ravel())
        # Each root gets an equal vote in its sheet's native attachment.
        group = support_groups[slot] if support_groups is not None else slot
        slots_by_group.setdefault(group, []).append(slot)
        votes = group_votes.setdefault(group, {})
        for bone, share in zip(bones, totals / totals.sum()):
            votes[bone] = votes.get(bone, 0.0) + share

    for group, slots in slots_by_group.items():
        votes = group_votes[group]
        support_bone = max(sorted(votes), key=votes.get)
        region = np.isin(dominant_slots, slots)
        result["weights"][region] = (1, 0, 0, 0)
        result["bones"][region] = (support_bone,) * 4
    return result.tobytes()
