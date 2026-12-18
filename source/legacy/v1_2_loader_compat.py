"""
[Legacy Compat: <= v1.2.x]
XXMI_Physics_Config.json이 없던 구버전 인라인 HLSL/INI 파싱 및 2본 Map.buf 역추정 로더.
v1.2.x 이하 모드 불러오기 지원을 중단할 때 이 파일과 loader.py 호출부를 제거합니다.
"""

import math
import os
import re
import struct
from mathutils import Vector


def parse_legacy_inline_hlsl(physics_dir: str, mod_folder: str, props) -> str:
    """Parse physics parameters from pre-v1.3 inline CustomPhysicsMotion*.hlsl / .ini files."""
    parsed_any = False
    search_dirs = [physics_dir] if physics_dir == mod_folder else [physics_dir, mod_folder]
    for sdir in search_dirs:
        if not os.path.isdir(sdir):
            continue
        for fname in os.listdir(sdir):
            fl = fname.lower()
            if fl.startswith("customphysicsmotion") and fl.endswith(".hlsl"):
                p = os.path.join(sdir, fname)
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        txt = f.read()
                    m_k = re.search(r"STIFF_K\s*=\s*([\d.]+)", txt)
                    m_c = re.search(r"DAMP_C\s*=\s*([\d.]+)", txt)
                    m_i = re.search(r"INERTIA_SCALE\s*=\s*([\d.]+)", txt)
                    m_idle = re.search(r"IDLE_SCALE\s*=\s*([\d.]+)", txt)

                    if m_k:
                        k = float(m_k.group(1))
                        omega_0 = math.sqrt(k)
                        props.speed = round(omega_0 / 12.0, 2)
                        if m_c:
                            c = float(m_c.group(1))
                            props.damping = round(c / (2.0 * omega_0 * 0.55), 2)
                    if m_i:
                        props.inertia = round(float(m_i.group(1)), 2)
                    if m_idle:
                        props.idle_motion = round(float(m_idle.group(1)), 2)
                    parsed_any = True
                except Exception:
                    pass

            elif fl.startswith("customphysics_") and fl.endswith(".hlsl"):
                p = os.path.join(sdir, fname)
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        txt = f.read()
                    m_s = re.search(r"STRENGTH_SCALE\s*=\s*([\d.]+)", txt)
                    if m_s:
                        props.strength = round(float(m_s.group(1)), 2)
                        parsed_any = True
                except Exception:
                    pass

            elif fl.endswith(".ini"):
                p = os.path.join(sdir, fname)
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        lines = f.readlines()
                    for line in lines:
                        if "KeyXXMIPhysToggle" in line:
                            props.debug_mode = True
                            parsed_any = True
                        if props.debug_mode and line.strip().lower().startswith("key ="):
                            k_val = line.split("=", 1)[1].strip()
                            if k_val:
                                props.debug_toggle_key = k_val
                except Exception:
                    pass

    return "주입된 HLSL 및 .ini 파싱 (레거시 v1.2)" if parsed_any else ""


def reconstruct_legacy_2bone_from_map(pairs) -> dict:
    """Reconstruct Breast.L / Breast.R bones from pre-v1.3 2-channel Map.buf + Position.buf pairs."""
    bones_data = {}
    all_l_pts = []
    all_r_pts = []

    for mp, pp, map_v_count, pos_stride in pairs:
        with open(mp, "rb") as f:
            map_data = f.read()
        with open(pp, "rb") as f:
            pos_data = f.read()

        n_floats = max(2, len(map_data) // (map_v_count * 4))
        stride_bytes = n_floats * 4
        fmt_str = f"<{n_floats}f"
        for i in range(map_v_count):
            vals = struct.unpack_from(fmt_str, map_data, i * stride_bytes)
            wl = vals[0]
            wr = vals[1] if n_floats >= 3 else 0.0
            px, py, pz = struct.unpack_from("<3f", pos_data, i * pos_stride)
            pt = Vector((px, py, pz))
            if wl > 0.15:
                all_l_pts.append((pt, wl))
            if wr > 0.15:
                all_r_pts.append((pt, wr))

    for _, pts, bname in (("L", all_l_pts, "Breast.L"), ("R", all_r_pts, "Breast.R")):
        if not pts:
            continue
        total_w = sum(w for _, w in pts)
        cent = sum((p * w for p, w in pts), Vector((0.0, 0.0, 0.0))) / total_w
        tip = max((p for p, _ in pts), key=lambda p: p.z)
        fwd = tip - cent
        if fwd.length < 0.01:
            fwd = Vector((0.0, 0.06, 0.0))
        else:
            fwd = fwd.normalized() * max(0.04, fwd.length * 1.2)
        head = cent - fwd * 0.4
        tail = cent + fwd * 0.6
        radius = max(0.03, (cent - tip).length * 0.75)
        bones_data[bname] = {
            "head": [head.x, head.y, head.z],
            "tail": [tail.x, tail.y, tail.z],
            "radius": radius,
        }
    return bones_data
