"""Create and bind alternate native weights only during custom physics."""

from pathlib import Path

import numpy as np

from ..core.blend_remap import NATIVE_BLEND_STRIDE, native_skinning_override
from .ini_parser import _extract_res_name


SRMI_BLEND = r"resource\srmi\blendbuffer"


def export_skinning_overrides(directory, idx, game, section, ini_sections, buffer_files,
                              positions, weights, peaks, roots, disable_slots, support_groups=None):
    columns = np.column_stack(weights)
    normalized = columns / np.maximum(peaks, 0.05)
    disabled = np.zeros(len(peaks), dtype=bool)
    disabled[list(disable_slots)] = True
    enabled_peak = normalized[:, ~disabled].max(axis=1, initial=0)
    disabled_strength = np.where(disabled, normalized, 0.0)
    winning = (disabled_strength.max(axis=1) > enabled_peak) & (columns[:, disabled].max(axis=1) > 1e-4)
    if not np.any(winning):
        return {}
    slots = np.where(winning, disabled_strength.argmax(axis=1), -1)
    unaffected = (columns <= 1e-4).all(axis=1)

    bindings = {}
    generated = {}
    required = SRMI_BLEND if game == "SRMI" else "vb2"
    lines = ini_sections.get(section, ())
    for line in lines:
        left, sep, right = line.partition("=")
        target = left.strip().lower()
        if not sep or target not in {"vb2", required}:
            continue
        original = _extract_res_name(right).lower()
        filename = buffer_files.get(original)
        if not filename:
            raise ValueError(f"원본 Blend 리소스 파일을 찾지 못했습니다: {original}")

        source_path = (Path(directory).parent / filename).resolve()
        if source_path not in generated:
            replacement = native_skinning_override(source_path.read_bytes(), positions, slots, roots, unaffected, support_groups)
            stem = f"CustomPhysicsNativeSkin_{idx}_{len(generated)}"
            generated[source_path] = stem, replacement
        stem, _ = generated[source_path]
        structured = target == SRMI_BLEND
        suffix = "CS" if structured else "VB"
        name = f"Resource{stem}{suffix}"
        bindings[(section.lower(), target, original)] = name, stem, structured

    if not any(target == required for _, target, _ in bindings):
        raise ValueError(f"헤어 바닐라 웨이트를 끌 수 있는 Blend 바인딩을 찾지 못했습니다: [{section}]")
    for stem, data in generated.values():
        (Path(directory) / f"{stem}.buf").write_bytes(data)
    return bindings


def skinning_override_lines(bindings, section, line, condition):
    if not bindings:
        return None
    left, sep, right = line.partition("=")
    target = left.strip()
    original = _extract_res_name(right)
    binding = bindings.get((section, target.lower(), original.lower())) if sep else None
    if binding is None:
        return None
    resource, _, _ = binding
    prefix = right.strip().split(maxsplit=1)[0].lower()
    qualifier = prefix + " " if prefix in ("ref", "copy") else ""
    indent = left[:len(left) - len(left.lstrip())]
    return [
        f"{indent}; [XXMI-PHYSICS-VB-START]\n",
        f"{indent}; [XXMI-PHYSICS-ORIG] {line.strip()}\n",
        f"{indent}if {condition}\n",
        f"{indent}    {target} = {qualifier}{resource}\n",
        f"{indent}else\n",
        f"{indent}    {line.strip()}\n",
        f"{indent}endif\n",
        f"{indent}; [XXMI-PHYSICS-VB-END]\n",
    ]


def skinning_resource_sections(bindings):
    return "".join(
        f"[{resource}]\ntype = {'StructuredBuffer' if structured else 'Buffer'}\n"
        f"stride = {NATIVE_BLEND_STRIDE}\nfilename = CustomPhysics/{stem}.buf\n\n"
        for resource, stem, structured in sorted(set(bindings.values()))
    )
