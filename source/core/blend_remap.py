"""
XXMI Custom Physics - Core Blend Buffer (vb2) Native Skinning Override
인게임 토글 ON 전용 무손실 커스텀 블렌드 버퍼(vb2)를 생성합니다.
"""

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
