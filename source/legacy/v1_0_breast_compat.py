"""
[Legacy Compat: <= v1.0.x]
초기 2채널 가슴 전용 이름(XXMI_Breast_Rig, XXMI_Breast_L, XXMI_Breast_R, L/R 키) 호환 헬퍼.
v1.0.x 이하 .blend 파일 및 모드 지원을 중단할 때 이 파일과 호출부를 제거합니다.
"""

import bpy

LEGACY_RIG_NAME = "XXMI_Breast_Rig"
LEGACY_VG_BREAST_L = "XXMI_Breast_L"
LEGACY_VG_BREAST_R = "XXMI_Breast_R"
LEGACY_VG_NAMES = (LEGACY_VG_BREAST_L, LEGACY_VG_BREAST_R)


def find_legacy_rig():
    """Return the legacy XXMI_Breast_Rig armature if present."""
    rig = bpy.data.objects.get(LEGACY_RIG_NAME)
    return rig if (rig and rig.type == "ARMATURE") else None


def legacy_vg_for_column(column: int):
    """Map column 0/1 to legacy XXMI_Breast_L / XXMI_Breast_R."""
    if 0 <= column < len(LEGACY_VG_NAMES):
        return LEGACY_VG_NAMES[column]
    return None


def legacy_vg_for_bone_name(bone_name: str):
    """Map legacy breast bone names (L/R/Breast.L/Breast.R) to legacy vertex group name."""
    low = (bone_name or "").lower()
    if low in ("breast.l", "l"):
        return LEGACY_VG_BREAST_L
    if low in ("breast.r", "r"):
        return LEGACY_VG_BREAST_R
    return None


def populate_legacy_lr_aliases(bone_info: dict):
    """Populate legacy 'L'/'R' lookup keys on bone_info dict for pre-v1.1 callers."""
    if not bone_info:
        return
    if "L" not in bone_info:
        for bname, entry in list(bone_info.items()):
            bl = bname.lower()
            if bl in ("breast.l", "l") or bl.endswith(".l") or "_l" in bl or "좌" in bl or "왼" in bl:
                bone_info["L"] = entry
                break
    if "R" not in bone_info:
        for bname, entry in list(bone_info.items()):
            bl = bname.lower()
            if bl in ("breast.r", "r") or bl.endswith(".r") or "_r" in bl or "우" in bl or "오" in bl:
                bone_info["R"] = entry
                break
