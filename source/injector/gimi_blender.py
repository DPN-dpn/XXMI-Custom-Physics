"""Transfer authored Blender weights for the shared GIMI physics runtime."""

from ..bone.data import physical_bone_items
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from ..core import get_bone_plugin
from ..bone.frames import morph_rest_frames, to_game_axes
from ..bone.regions import PhysicsRegions, REGISTERED_POSITION_TOLERANCE
from ..utils import read_vertex_group_arrays, world_vertex_positions
from . import gimi
from .buffer_io import build_physics_config


def _ini_files(path):
    path = Path(bpy.path.abspath(path)).resolve()
    if path.is_file() and path.suffix.lower() == '.ini':
        return [path]
    if path.is_dir():
        return sorted(
            ini for ini in path.rglob('*.ini')
            if not any(part.casefold().startswith('disabled') or part.casefold() == 'physicsdata'
                       for part in ini.relative_to(path).parts)
            and ini.name.casefold() != 'desktop.ini'
        )
    raise ValueError('원신 모드 폴더 또는 INI 파일을 지정해주세요.')


def _collect_bones(props):
    bones = []
    for slot in physical_bone_items(props):
        if not slot.name.strip():
            continue
        kind = get_bone_plugin(slot.bone_type).gimi_runtime_kind
        if kind is None:
            raise ValueError(f"원신 공용 런타임에서 지원하지 않는 본입니다: {slot.name}")
        bone = {'name': slot.name, 'bone_type': kind}
        for key in ('strength', 'speed', 'damping', 'inertia', 'idle_motion', 'peak_weight'):
            bone[key] = float(getattr(slot, key))
        bones.append(bone)
    if not 1 <= len(bones) <= 64 or len({bone['name'] for bone in bones}) != len(bones):
        raise ValueError('서로 다른 이름의 GIMI 지원 본을 1~64개 등록해주세요.')
    return bones


def _collect_weights(context, props, bones):
    bone_names = [bone["name"] for bone in bones]
    names = [f"XXMI_{name}" for name in bone_names]
    regions = PhysicsRegions(props, bone_names)
    points = []
    weights = []
    rigid = []
    for obj in context.scene.objects:
        if obj.type != 'MESH' or not obj.data.vertices:
            continue
        groups = {group.index: group.name for group in obj.vertex_groups
                  if group.name in names or group.name == 'XXMI_Role_Rigid'}
        if not any(name in names for name in groups.values()):
            continue
        values = read_vertex_group_arrays(obj, groups)
        world = world_vertex_positions(obj)
        zeros = np.zeros(len(world), dtype=np.float32)
        points.append(world[:, [0, 2, 1]] * (1, 1, -1))
        columns, rigid_flags = regions.mask(
            obj, [values.get(name, zeros) for name in names], values.get("XXMI_Role_Rigid", zeros),
        )
        weights.append(np.column_stack(columns))
        rigid.append(rigid_flags)
    if not points or not any(np.any(batch > 1e-5) for batch in weights):
        raise ValueError('먼저 물리 웨이트를 계산하거나 버텍스 그룹에 직접 할당해주세요.')
    points = np.concatenate(points)
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return tree, np.concatenate(weights), np.concatenate(rigid), regions


def _map_weights(positions, source, tolerance):
    tree, source_weights, source_rigid, regions = source
    weights = np.zeros((len(positions), source_weights.shape[1]), dtype=np.float32)
    rigid = np.zeros(len(positions), dtype=np.float32)
    for index, point in enumerate(positions):
        _, nearest, distance = tree.find(point)
        if distance <= tolerance:
            weights[index] = source_weights[nearest]
            rigid[index] = source_rigid[nearest]
            if distance > REGISTERED_POSITION_TOLERANCE:
                weights[index, list(regions.restricted_columns)] = 0
                if regions.rigid_by_object:
                    rigid[index] = 0
    _, groups = np.unique(positions, axis=0, return_inverse=True)
    shared = np.zeros((int(groups.max()) + 1, weights.shape[1]), dtype=np.float32)
    np.maximum.at(shared, groups, weights)
    anchors = np.full(len(shared), len(positions), dtype=np.intp)
    rigid_indices = np.flatnonzero(rigid)
    np.minimum.at(anchors, groups[rigid_indices], rigid_indices)
    protected = anchors < len(positions)
    shared[protected] = weights[anchors[protected]]
    return shared[groups], rigid


def _existing_profiles(ini, text):
    profiles = {}
    for ident in re.findall(r'(?m)^global(?: persist)? \$gcp_([a-f0-9]{12})_enabled\s*=', text):
        path = ini.parent / 'PhysicsData' / ident / 'physics-profile.json'
        profile = json.loads(path.read_text(encoding='utf-8'))
        if profile.get('schema') != gimi.SCHEMA or profile.get('profile_id') != ident:
            raise ValueError(f'기존 원신 물리 프로필과 INI 연결이 다릅니다: {ident}')
        for field in ('enabled', 'morph_vertical_strength', 'morph_lateral_strength', 'runtime_strength'):
            match = re.search(rf'(?m)^global(?: persist)? \$gcp_{ident}_{field}\s*=\s*([^;\r\n]+)', text)
            if match:
                value = float(match[1])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'모드 INI의 물리 값이 유효하지 않습니다: {field}')
                profile[field] = value
        profiles[ident] = profile
    return profiles


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as temp:
        staged = Path(temp.name)
        temp.write(data)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def export_physics(context, props, path):
    """Plan writes before replacing INIs, preserving unmatched outfits and weights."""
    bones = _collect_bones(props)
    frames = morph_rest_frames(props, [bone["name"] for bone in bones])
    for bone in bones:
        head, tail = to_game_axes(frames[bone["name"]])
        bone.update(root_head=head.tolist(), root_tail=tail.tolist())
    source = _collect_weights(context, props, bones)
    resource_filter = props.gimi_position_resource.strip().casefold()
    plans = []
    for ini in _ini_files(path):
        original = ini.read_bytes()
        try:
            text = original.decode('utf-8-sig')
        except UnicodeError:
            continue
        clean = gimi.strip_generated(text)
        namespace_text = clean.casefold().replace('\\', '/')
        if any(f'/{game}/' in namespace_text for game in ('srmi', 'zzmi')):
            continue
        choices, merged = gimi.position_choices(ini, clean)
        if not choices:
            continue
        existing = _existing_profiles(ini, text)
        if any(profile['flags'] & ~(39 | 64) for profile in existing.values()):
            raise ValueError('다른 GIMI 내보내기 도구의 확장 프로필입니다. 원본 사본에 적용해주세요.')
        index_bindings, _ = gimi.position_choices(ini, clean, binding='ib') if merged else ([], False)
        mapped = {}
        updates = {}
        for choice in choices:
            resource = choice['resource']
            condition = choice['condition'] if merged else ''
            if resource_filter and resource.casefold() != resource_filter:
                continue
            ident = gimi.profile_id(ini.name, f'{resource}|{condition}' if condition else resource)
            if ident in updates:
                continue
            if resource not in mapped:
                positions = np.fromfile(choice['path'], dtype='<f4').reshape(-1, 10)[:, :3].copy()
                if not np.isfinite(positions).all():
                    raise ValueError(f'Position 버퍼에 유효하지 않은 좌표가 있습니다: {resource}')
                weights, rigid = _map_weights(positions, source, props.gimi_match_tolerance)
                mapped[resource] = positions, weights, rigid
            positions, weights, rigid = mapped[resource]
            if not np.any(weights > 1e-5):
                continue
            indices = gimi.index_targets(ini, clean, choice, len(positions))
            if condition:
                compatible = {entry['resource'].casefold() for entry in index_bindings
                              if not entry['condition'] or entry['condition'] == condition}
                indices = [entry for entry in indices if entry['resource'].casefold() in compatible]
                if not indices:
                    raise ValueError(f'원신 의상 분기와 연결된 인덱스 버퍼를 찾지 못했습니다: {resource}')
                unguarded = gimi.profile_id(ini.name, resource)
                if unguarded in existing:
                    raise ValueError(f'분기 전체에 연결된 기존 물리를 먼저 롤백해주세요: {resource}')
            previous = existing.get(ident)
            anchors = None
            if previous and previous['position_sha256'] == hashlib.sha256(choice['path'].read_bytes()).hexdigest():
                try:
                    anchors, _, _ = gimi.choose_anchors(
                        positions, weights, rigid, indices, previous['anchor_vertex_indices'],
                    )
                except ValueError:
                    pass
            profile, data = gimi.build_profile(ini, choice, positions, weights, rigid, indices, bones, anchors)
            if previous:
                for field in ('enabled', 'morph_vertical_strength', 'morph_lateral_strength', 'runtime_strength'):
                    if field in previous:
                        profile[field] = previous[field]
            profile['profile_id'] = ident
            if condition:
                profile['outfit_condition'] = condition
            data['physics-profile.json'] = json.dumps(profile, ensure_ascii=False, indent=2).encode('utf-8')
            updates[ident] = (profile, data)
        if updates:
            profiles = {**existing, **{key: profile for key, (profile, _) in updates.items()}}
            output = gimi.inject_text(
                clean, list(profiles.values()), props.debug_toggle_key if props.debug_mode else None,
            )
            encoding = 'utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8'
            plans.append((ini, original, output.encode(encoding), updates))
    if not plans:
        raise ValueError('물리 웨이트와 일치하는 GIMI Position 버퍼가 없습니다.')
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    scene_config = json.dumps(build_physics_config(props), ensure_ascii=False, indent=2).encode('utf-8')
    for ini, original, output, updates in plans:
        if ini.read_bytes() != original:
            raise ValueError(f'내보내기 중 INI가 변경되었습니다: {ini}')
        storage = ini.parent / 'PhysicsData'
        backup = storage / 'Backups' / timestamp / ini.name
        _write(backup / 'original.ini', original)
        changed = []
        try:
            for ident, (_, files) in updates.items():
                for name, data in files.items():
                    target = storage / ident / name
                    saved = backup / ident / name if target.exists() else None
                    if saved is not None:
                        _write(saved, target.read_bytes())
                    _write(target, data)
                    changed.append((target, saved))
            config = storage / 'XXMI_Physics_Config.json'
            saved = backup / config.name if config.exists() else None
            if saved is not None:
                _write(saved, config.read_bytes())
            _write(config, scene_config)
            changed.append((config, saved))
            _write(ini, output)
        except OSError:
            for target, saved in reversed(changed):
                if saved is None:
                    target.unlink(missing_ok=True)
                else:
                    _write(target, saved.read_bytes())
            raise
    return len(plans), sum(len(updates) for _, _, _, updates in plans)


def rollback_physics(path):
    count = 0
    for ini in _ini_files(path):
        original = ini.read_bytes()
        if gimi.START.encode('ascii') not in original:
            continue
        clean = gimi.strip_generated(original.decode('utf-8-sig'))
        encoding = 'utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8'
        _write(ini, clean.encode(encoding))
        count += 1
    return count


def saved_weight_pairs(folder, ini_path, bone_names):
    """Find export buffers for the active outfits with the restored bone order."""
    folder = Path(folder)
    ini_files = [Path(ini_path)] if ini_path else sorted(folder.glob('*.ini'))
    pairs = []
    for ini in ini_files:
        text = ini.read_text(encoding='utf-8-sig')
        for ident, profile in _existing_profiles(ini, text).items():
            if [bone['name'] for bone in profile['bones']] != bone_names:
                continue
            weights = ini.parent / 'PhysicsData' / ident / profile['weights_file']
            position = gimi.resource_file(ini, profile['position_file'])
            count = profile['vertex_count']
            if (count > 0 and position.is_file() and weights.is_file()
                    and position.stat().st_size == count * 40
                    and weights.stat().st_size == count * (len(bone_names) + 1) * 4):
                pairs.append((str(weights), str(position), count))
    return pairs
