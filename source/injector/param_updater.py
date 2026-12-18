"""Fast in-place update of ZZMI/SRMI physics parameter buffers without re-matching meshes or touching INI."""

import json
import struct
from pathlib import Path

from ..bone.data import get_bone_params, physical_bone_items
from ..core import get_bone_plugin


def _resolve_physics_dir(target_mod_input):
    target_path = Path(target_mod_input.strip())
    if target_path.is_file():
        target_path = target_path.parent
    physics_dir = target_path / "CustomPhysics"
    if physics_dir.is_dir():
        return physics_dir
    if target_path.is_dir() and any(target_path.glob("CustomPhysicsConfig_*.buf")):
        return target_path
    return None


def _collect_bone_runtime_values(props, active_bones):
    entries = []
    max_disp_scale = 0.035
    max_strength = 0.0
    for bn in active_bones:
        params = get_bone_params(props, bn)
        plugin = get_bone_plugin(params.get("bone_type", "MORPH"))
        peak_w = max(0.05, float(params.get("peak_weight", 0.4)))
        strength = float(plugin.get_effective_strength(params))
        max_disp_scale = max(max_disp_scale, float(plugin.ingame_max_disp_scale))
        max_strength = max(max_strength, strength)
        cfg = plugin.pack_shader_motion_config(params)
        p0 = tuple(round(float(v), 4) for v in plugin.pack_shader_vertex_params(params))
        entries.append(
            {
                "name": bn,
                "params": params,
                "plugin": plugin,
                "scale": round((1.0 / peak_w) * strength, 4),
                "peak_w": round(peak_w, 4),
                "p0": p0,
                "stiff_k": round(float(cfg["stiff_k"]), 4),
                "damp_c": round(float(cfg["damp_c"]), 4),
                "inertia": round(float(cfg["inertia"]), 4),
                "idle": round(float(cfg["idle"]), 4),
                "speed": round(float(cfg["speed"]), 4),
                "whip": round(float(cfg["whip"]), 4),
                "gravity": round(float(cfg["gravity"]), 4),
                "head_cancel": round(float(cfg["head_cancel"]), 4),
                "chain_gain": round(strength if plugin.scale_authored_chain_drive else 1.0, 4),
            }
        )
    return entries, max_disp_scale, max_strength


def _patch_zzmi_motion_config(path: Path, entries):
    data = bytearray(path.read_bytes())
    if len(data) < 4:
        raise ValueError(f"{path.name}: 파일 크기가 올바르지 않습니다.")
    num_bones = struct.unpack_from("<I", data, 0)[0]
    # [TODO v2.0 / Legacy Buffer Layout] zzmi.py의 레거시 헤더(27 words) 제거 시 아래 33 -> 6으로 동기화 필요.
    expected_len = (33 + 19 * num_bones) * 4
    if len(data) != expected_len:
        raise ValueError(f"{path.name}: 지원하지 않는 버퍼 형식입니다 (기대 {expected_len}B, 실제 {len(data)}B).")
    if num_bones != len(entries):
        raise ValueError(
            f"{path.name}: 저장된 본 수({num_bones})와 현재 씬의 본 수({len(entries)})가 다릅니다. "
            "[모드에 물리 주입]을 다시 실행해주세요."
        )
    bones_offset = (33 + 6 * num_bones) * 4
    for i, e in enumerate(entries):
        base = bones_offset + i * 13 * 4
        # Keep root_idx(0), aux_idx(1), bone_type(2), chain_segs(3), side_sign(11).
        struct.pack_into(
            "<7f",
            data,
            base + 4 * 4,
            e["stiff_k"],
            e["damp_c"],
            e["inertia"],
            e["idle"],
            e["speed"],
            e["whip"],
            e["gravity"],
        )
        struct.pack_into("<f", data, base + 12 * 4, e["head_cancel"])
    path.write_bytes(data)


def _patch_zzmi_deform_config(path: Path, entries, max_disp_scale, max_strength):
    data = bytearray(path.read_bytes())
    if len(data) < 12:
        raise ValueError(f"{path.name}: 파일 크기가 올바르지 않습니다.")
    num_bones = struct.unpack_from("<I", data, 0)[0]
    expected_len = (3 + 10 * num_bones) * 4
    if len(data) != expected_len:
        raise ValueError(f"{path.name}: 지원하지 않는 버퍼 형식입니다 (기대 {expected_len}B, 실제 {len(data)}B).")
    if num_bones != len(entries):
        raise ValueError(
            f"{path.name}: 저장된 본 수({num_bones})와 현재 씬의 본 수({len(entries)})가 다릅니다. "
            "[모드에 물리 주입]을 다시 실행해주세요."
        )
    global_max_disp = round(max_disp_scale * max(0.1, max_strength), 4)
    struct.pack_into("<f", data, 2 * 4, global_max_disp)

    scale_off = 3 * 4
    peak_off = (3 + num_bones) * 4
    p0_off = (3 + 2 * num_bones) * 4
    for i, e in enumerate(entries):
        struct.pack_into("<f", data, scale_off + i * 4, e["scale"])
        struct.pack_into("<f", data, peak_off + i * 4, e["peak_w"])
        struct.pack_into("<4f", data, p0_off + i * 16, *e["p0"])
    path.write_bytes(data)


def _patch_srmi_config(path: Path, entries, max_disp_scale, max_strength):
    data = bytearray(path.read_bytes())
    if len(data) < 12:
        raise ValueError(f"{path.name}: 파일 크기가 올바르지 않습니다.")
    num_bones = struct.unpack_from("<I", data, 0)[0]
    expected_len = (3 + 26 * num_bones) * 4
    if len(data) != expected_len:
        raise ValueError(f"{path.name}: 지원하지 않는 버퍼 형식입니다 (기대 {expected_len}B, 실제 {len(data)}B).")
    if num_bones != len(entries):
        raise ValueError(
            f"{path.name}: 저장된 본 수({num_bones})와 현재 씬의 본 수({len(entries)})가 다릅니다. "
            "[모드에 물리 주입]을 다시 실행해주세요."
        )
    max_disp = round(max_disp_scale * max_strength, 4)
    struct.pack_into("<f", data, 2 * 4, max_disp)

    scale_off = 3 * 4
    peak_off = (3 + num_bones) * 4
    p0_off = (3 + 3 * num_bones) * 4
    bones_off = (3 + 13 * num_bones) * 4
    for i, e in enumerate(entries):
        struct.pack_into("<f", data, scale_off + i * 4, e["scale"])
        struct.pack_into("<f", data, peak_off + i * 4, e["peak_w"])
        struct.pack_into("<4f", data, p0_off + i * 16, *e["p0"])
        base = bones_off + i * 13 * 4
        struct.pack_into(
            "<7f",
            data,
            base + 4 * 4,
            e["stiff_k"],
            e["damp_c"],
            e["inertia"],
            e["idle"],
            e["speed"],
            e["whip"],
            e["gravity"],
        )
        struct.pack_into("<f", data, base + 12 * 4, e["head_cancel"])
    path.write_bytes(data)


def _patch_chain_frames(path: Path, entries):
    data = bytearray(path.read_bytes())
    if len(data) < 16:
        return False
    magic = struct.unpack_from("<f", data, 0)[0]
    if abs(magic - 31711.0) > 1e-3:
        return False
    num_bones = len(entries)
    if len(data) < (1 + num_bones * 9) * 16:
        return False
    for i, e in enumerate(entries):
        base_row = 1 + i * 9
        seg_count = int(struct.unpack_from("<f", data, base_row * 16 + 12)[0])
        if seg_count <= 0:
            continue
        # Row 1 w stores chain drive gain.
        struct.pack_into("<f", data, (base_row + 1) * 16 + 12, e["chain_gain"])
    path.write_bytes(data)
    return True


def _update_config_json(physics_dir: Path, props, entries):
    cfg_path = physics_dir / "XXMI_Physics_Config.json"
    if not cfg_path.is_file():
        return False
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    by_name = {e["name"]: e["params"] for e in entries}
    items = payload.get("bone_items")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if name not in by_name:
                continue
            params = by_name[name]
            for key in (
                "strength",
                "speed",
                "damping",
                "inertia",
                "idle_motion",
                "peak_weight",
                "falloff_power",
                "smooth_iterations",
                "stiffness",
                "wind_flutter",
                "drag_lift",
                "gravity_weight",
            ):
                if key in params:
                    item[key] = params[key]
    cfg_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def update_injected_parameters(props, target_mod_input):
    """Update parameter buffers in an already-injected ZZMI or SRMI mod folder."""
    physics_dir = _resolve_physics_dir(target_mod_input)
    if physics_dir is None:
        raise ValueError("CustomPhysics 폴더를 찾을 수 없습니다. 먼저 [모드에 물리 주입]을 실행해주세요.")

    active_bones = [it.name for it in physical_bone_items(props) if it.name.strip()]
    if not active_bones:
        raise ValueError("등록된 물리 본 슬롯이 없습니다.")

    entries, max_disp_scale, max_strength = _collect_bone_runtime_values(props, active_bones)

    config_files = sorted(physics_dir.glob("CustomPhysicsConfig_*.buf"))
    motion_files = sorted(physics_dir.glob("CustomPhysicsMotionConfig_*.buf"))
    chain_files = sorted(physics_dir.glob("CustomPhysicsChainFrames_*.buf"))

    if not config_files and not motion_files:
        raise ValueError("갱신할 물리 설정 버퍼(CustomPhysicsConfig_*.buf)가 없습니다. 먼저 [모드에 물리 주입]을 실행해주세요.")

    updated_files = 0
    if motion_files:
        # ZZMI split MotionConfig + DeformConfig layout
        for path in motion_files:
            _patch_zzmi_motion_config(path, entries)
            updated_files += 1
        for path in config_files:
            _patch_zzmi_deform_config(path, entries, max_disp_scale, max_strength)
            updated_files += 1
    else:
        # SRMI unified Config layout (or ZZMI deform-only check by size)
        for path in config_files:
            size = path.stat().st_size
            num_bones = struct.unpack_from("<I", path.read_bytes(), 0)[0]
            if size == (3 + 26 * num_bones) * 4:
                _patch_srmi_config(path, entries, max_disp_scale, max_strength)
            elif size == (3 + 10 * num_bones) * 4:
                _patch_zzmi_deform_config(path, entries, max_disp_scale, max_strength)
            else:
                raise ValueError(f"{path.name}: 지원하지 않는 설정 버퍼 크기({size}B)입니다. 전체 재주입이 필요합니다.")
            updated_files += 1

    for path in chain_files:
        if _patch_chain_frames(path, entries):
            updated_files += 1

    _update_config_json(physics_dir, props, entries)
    return updated_files, len(entries)
