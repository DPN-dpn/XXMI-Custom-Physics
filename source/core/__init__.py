"""
XXMI Custom Physics - Core Engine Package
플러그인처럼 확장 가능한 물리 본 타입 인터페이스(BoneTypePlugin) 및
공통 가중치 수학(math_weights), 메쉬 위상 동기화/비침투(mesh_sync) 코어 API를 제공합니다.
"""

from .bone_plugin import (
    BoneTypePlugin,
    register_bone_plugin,
    get_bone_plugin,
    has_bone_plugin,
    get_all_bone_plugins,
    get_bone_type_enum_items,
)
from .math_weights import (
    sync_coincident_1d,
    calculate_anatomical_dome_weights,
    calculate_chain_polyline_weights,
    calculate_bridged_pair_weights,
    eval_bone_weight_at_point,
)
from .blend_remap import remap_blend_buffer_bones
from .mesh_sync import (
    find_connected_islands,
    dilate_mask_topological,
    smooth_mesh_weights,
    normalize_overlapping_bone_weights,
    synchronize_coincident_vertices_across_objects,
    smooth_boundary_gradient_taper,
    enforce_radial_monotonic_non_penetration,
)
