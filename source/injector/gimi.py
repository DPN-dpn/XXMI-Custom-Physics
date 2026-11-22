"""Portable GIMI v1 data and reversible INI generation.

No Blender imports: serialization, geometry and rollback can be checked separately.
Each generated INI binds its own mod data and bundled shader files.
Adapted from GIMI-Custom-Physics 1.0.25 (MIT, see the repository LICENSE).
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

SCHEMA = 'gimi-custom-physics/v1'
START = '; [GIMI-SHARED-PHYSICS-START]'
END = '; [GIMI-SHARED-PHYSICS-END]'
ORIG = '; [GIMI-SHARED-PHYSICS-ORIG] '
NO_FINAL_NEWLINE = '; [GIMI-SHARED-PHYSICS-NO-FINAL-NEWLINE]'


def strip_generated(text):
    """Recover original lines including whitespace, comments and newline style."""
    out, inside, no_final_newline = [], False, False
    for line in text.splitlines(keepends=True):
        marker = line.strip()
        if marker == START:
            if inside:
                raise ValueError('Nested GIMI physics markers')
            inside = True
        elif marker == END:
            if not inside:
                raise ValueError('Unexpected GIMI physics end marker')
            inside = False
        elif inside:
            if marker == NO_FINAL_NEWLINE:
                no_final_newline = True
            offset = line.find(ORIG)
            if offset >= 0:
                out.append(line[offset + len(ORIG):])
        else:
            out.append(line)
    if inside:
        raise ValueError('Unclosed GIMI physics block')
    result = ''.join(out)
    if no_final_newline:
        result = result[:-2] if result.endswith('\r\n') else result[:-1] if result.endswith('\n') else result
    return result


def sections(text):
    result, current = {}, None
    for line in text.splitlines():
        match = re.match(r'^\s*\[([^\]]+)\]\s*(?:;.*)?$', line)
        if match:
            current = match[1].strip()
            if current.casefold() in (x.casefold() for x in result):
                raise ValueError('Duplicate INI section: ' + current)
            result[current] = []
        elif current:
            result[current].append(line)
    return result


def assignments(lines):
    for line in lines:
        clean = line.split(';', 1)[0].strip()
        if '=' in clean:
            left, right = clean.split('=', 1)
            yield left.strip().lower(), right.strip()


def reference(rhs):
    return re.sub(r'^(?:ref|copy)\s+', '', rhs, flags=re.I).strip()


def resources(text):
    return {name: dict(assignments(lines)) for name, lines in sections(text).items()
            if name.lower().startswith('resource')}


def resource_file(ini_path, filename):
    return (Path(ini_path).parent / filename.replace('\\', '/')).resolve()


def position_targets(ini_path, text):
    """Keep every conditional outfit resource, not only the last vb0 in a section."""
    data = resources(text)
    by_name = {name.casefold(): name for name in data}
    targets = {}
    for name, lines in sections(text).items():
        if name.lower().startswith('resource'):
            continue
        for key, rhs in assignments(lines):
            if key != 'vb0':
                continue
            res = by_name.get(reference(rhs).casefold())
            if not res or res in targets:
                continue
            info = data[res]
            path = resource_file(ini_path, info.get('filename', ''))
            if info.get('stride') == '40' and path.is_file() and path.stat().st_size > 0 and path.stat().st_size % 40 == 0:
                targets[res] = {'resource': res, 'filename': info['filename'], 'path': path}
    return list(targets.values())


def _conditioned_lines(lines):
    """Keep branch exclusions: an else is not an unconditional alternative."""
    stack = []
    for line in lines:
        clean = line.split(';', 1)[0].strip()
        branch = re.match(r'^(?:else\s+if|elif)\s+(.+)$', clean, re.I)
        if branch:
            if not stack or stack[-1]['else']:
                raise ValueError('잘못된 INI 조건 분기입니다.')
            frame = stack[-1]
            expr = branch.group(1)
            frame['active'] = _and_conditions(*['!('+x+')' for x in frame['previous']], expr)
            frame['previous'].append(expr)
        elif clean.lower().startswith('if '):
            expr = clean[3:].strip()
            stack.append({'active': expr, 'previous': [expr], 'else': False})
        elif clean.lower() == 'else':
            if not stack or stack[-1]['else']:
                raise ValueError('잘못된 INI else 분기입니다.')
            frame = stack[-1]
            frame['active'] = _and_conditions(*['!('+x+')' for x in frame['previous']])
            frame['else'] = True
        elif clean.lower() == 'endif':
            if not stack:
                raise ValueError('INI endif에 대응하는 if가 없습니다.')
            stack.pop()
        else:
            yield line, _and_conditions(*(frame['active'] for frame in stack))
    if stack:
        raise ValueError('INI 조건문이 닫히지 않았습니다.')


def _and_conditions(*conditions):
    unique = list(dict.fromkeys(x for x in conditions if x))
    return unique[0] if len(unique) == 1 else ' && '.join('('+x+')' for x in unique)


def position_choices(ini_path, text, binding='vb0'):
    """Find reachable Position bindings and their full local call/branch context.

    Conditions are copied, never evaluated as Python. External command lists
    are left alone. A shared resource can have separately selectable branches.
    """
    clean = strip_generated(text)
    if binding == 'vb0':
        targets = {t['resource'].casefold(): t for t in position_targets(ini_path, clean)}
    else:
        targets = {}
        for name, info in resources(clean).items():
            if info.get('filename', '').lower().endswith('.ib'):
                targets[name.casefold()] = {'resource': name, 'filename': info['filename'],
                                           'path': resource_file(ini_path, info['filename'])}
    table = {name.casefold(): lines for name, lines in sections(clean).items()}
    found = {}

    def visit(name, inherited='', trail=(), binding_family=''):
        if name in trail or len(trail) >= 32:
            raise ValueError('순환하거나 지나치게 깊은 INI 명령 연결입니다: '+name)
        for line, condition in _conditioned_lines(table[name]):
            values = list(assignments([line]))
            if not values:
                continue
            key, rhs = values[0]
            guard = _and_conditions(inherited, condition)
            if key == 'run' and rhs.casefold() in table and rhs.casefold().startswith('commandlist'):
                visit(rhs.casefold(), guard, (*trail, name), binding_family)
            elif key == binding and reference(rhs).casefold() in targets:
                target = targets[reference(rhs).casefold()]
                identity = str(Path(ini_path).resolve()).casefold()+'|'+target['resource'].casefold()+'|'+guard
                ident = hashlib.sha256(identity.encode()).hexdigest()[:20]
                found[ident] = {**target, 'key': ident, 'ini': str(Path(ini_path).resolve()),
                                'condition': guard, 'section': name, 'binding_family': binding_family}

    for name in table:
        if not name.startswith(('resource', 'commandlist')):
            visit(name, binding_family=dict(assignments(table[name])).get('hash', name).casefold())
    # Unreferenced lists are not silently treated as active outfits.
    choices = list(found.values())
    families = {}
    for item in choices:
        family = item['binding_family']
        families.setdefault(family, []).append(item)
    merged = any(len({(x['resource'].casefold(), x['condition']) for x in group}) > 1
                 and any(x['condition'] for x in group) for group in families.values())
    return choices, merged


def index_targets(ini_path, text, position_target, vertex_count):
    """Use declared index format and geometry family; never guess 16/32-bit width."""
    result, named_result = [], []
    position_path = position_target['path']
    stem = re.sub('position$', '', position_path.stem, flags=re.I).casefold()
    resource_name = position_target['resource'].casefold()
    prefix, _, suffix = resource_name.partition('position')
    for name, info in resources(text).items():
        if 'filename' not in info:
            continue
        path = resource_file(ini_path, info['filename'])
        if path.suffix.lower() != '.ib' or not path.is_file() or path.parent != position_path.parent:
            continue
        named_family = 'position' in resource_name and name.casefold().startswith(prefix) and (not suffix or name.casefold().endswith(suffix))
        if not named_family and not path.stem.casefold().startswith(stem):
            continue
        fmt = info.get('format', '').upper().removeprefix('DXGI_FORMAT_')
        if fmt not in ('R16_UINT', 'R32_UINT'):
            continue
        raw = path.read_bytes()
        unit = 2 if fmt == 'R16_UINT' else 4
        if len(raw) % (3*unit):
            raise ValueError('Incomplete index triangles: ' + str(path))
        tri = np.frombuffer(raw, dtype='<u2' if unit == 2 else '<u4').reshape(-1, 3).astype(np.int64)
        if len(tri) and tri.max() < vertex_count:
            entry = {'resource': name, 'path': path, 'triangles': tri}
            result.append(entry)
            if named_family:
                named_result.append(entry)
    if not result:
        raise ValueError('Position 버퍼와 대응하는 R16/R32 인덱스 버퍼를 찾지 못했습니다: ' + position_target['resource'])
    return named_result or result


def choose_anchors(positions, weights, rigid, indices, requested=None):
    """Select one unpainted triangle for the v1 actor coordinate frame.

    Springs and their parameters are independent; this v1 engine measures the
    actor's vertical input from a common frame, not per-bone FK root motion.
    """
    non_physics = (np.max(weights, axis=1) < 1e-6) & (rigid < .5)
    center = positions[np.max(weights, axis=1) > 1e-5].mean(axis=0)
    candidates = []
    for entry in indices:
        tri = entry['triangles']
        if requested is not None:
            wanted = set(requested)
            tri = tri[np.array([set(row) == wanted for row in tri], dtype=bool)]
        tri = tri[np.all(non_physics[tri], axis=1)]
        if not len(tri):
            continue
        a, b, c = (positions[tri[:, i]] for i in range(3))
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        edge = np.linalg.norm(b-a, axis=1)
        good = (area > 1e-7) & (area < .03) & (edge > 1e-5)
        for row, distance in zip(tri[good], np.linalg.norm((a+b+c)[good]/3-center, axis=1)):
            candidates.append((float(distance), entry['resource'], row))
    if not candidates:
        raise ValueError('움직이지 않는 영역에 유효한 앵커 삼각형이 없습니다. 가중치가 없는 몸통 삼각형 3개 정점을 지정해주세요.')
    _, index_resource, row = min(candidates, key=lambda item: item[0])
    if requested is not None:
        row = np.asarray(requested, dtype=np.int64)
    a, b, c = positions[row]
    tangent = (b-a)/np.linalg.norm(b-a)
    normal = np.cross(b-a, c-a); normal /= np.linalg.norm(normal)
    frame = np.column_stack([np.stack([tangent, np.cross(normal, tangent), normal]), np.zeros(3)])
    return row.tolist(), frame.astype('<f4'), index_resource


def gradients(positions, weights, rigid, triangles):
    """Area-weighted surface gradients of raw weights; rigid parts stay undeformed."""
    n, count = weights.shape
    result = np.zeros((n, count, 3), dtype=np.float64)
    mass = np.zeros(n, dtype=np.float64)
    a, b, c = (positions[triangles[:, i]] for i in range(3))
    e, f = b-a, c-a
    normal = np.cross(e, f)
    area2 = np.linalg.norm(normal, axis=1)
    valid = area2 > 1e-12
    tri, e, f, normal, area2 = triangles[valid], e[valid], f[valid], normal[valid], area2[valid]
    unit = normal / area2[:, None]
    dw1, dw2 = weights[tri[:, 1]]-weights[tri[:, 0]], weights[tri[:, 2]]-weights[tri[:, 0]]
    grad = (dw1[:, :, None]*np.cross(f, unit)[:, None, :] + dw2[:, :, None]*np.cross(unit, e)[:, None, :]) / area2[:, None, None]
    for i in range(3):
        np.add.at(result, tri[:, i], grad*area2[:, None, None])
        np.add.at(mass, tri[:, i], area2)
    result /= np.maximum(mass, 1e-30)[:, None, None]
    # Coincident UV/hard-edge copies use identical gradients as well as weights.
    _, groups = np.unique(positions.astype('<f4'), axis=0, return_inverse=True)
    sums = np.zeros((int(groups.max())+1, count, 3), dtype=np.float64)
    np.add.at(sums, groups, result)
    sums /= np.bincount(groups)[:, None, None]
    result = sums[groups]
    result[rigid > .5] = 0
    result[weights <= 0] = 0
    return result.astype('<f4')


def parameters(bones):
    rows = []
    for bone in bones:
        # Explicit engine tuning is profile data, never baked into shaders.
        rows.extend([
            [bone['strength'], bone['speed'], bone['damping'], bone['inertia']],
            [bone['idle_motion'], bone['peak_weight'], .012, .007],
            [bone.get('phase', 0), 2.5, .55, bone.get('kick_velocity', .22)],
        ])
    data = np.asarray(rows, dtype='<f4')
    if not np.isfinite(data).all():
        raise ValueError('Non-finite physical parameters')
    return data.tobytes()


def profile_id(ini_name, resource):
    return hashlib.sha256((ini_name.casefold()+'\0'+resource.casefold()).encode()).hexdigest()[:12]


def root_frames(bones):
    rows = []
    for bone in bones:
        head, tail = np.asarray(bone['root_head'], dtype=np.float64), np.asarray(bone['root_tail'], dtype=np.float64)
        if head.shape != (3,) or tail.shape != (3,) or not np.isfinite([head, tail]).all():
            raise ValueError('본 뿌리 좌표가 유효하지 않습니다: '+bone['name'])
        delta = tail-head
        length = np.linalg.norm(delta)
        angle = float(bone.get('max_swing_degrees', 45.))
        if length <= 1e-5 or not np.isfinite(angle) or not 0 < angle < 85:
            raise ValueError('본 길이 또는 최대 회전각이 유효하지 않습니다: '+bone['name'])
        rows.extend([[*head, length], [*(delta/length), np.tan(np.deg2rad(angle))]])
    return np.asarray(rows, dtype='<f4').tobytes()


def with_bone_strengths(profile, previous=None):
    """Migrate type gains to named bones, preserving edited INI gains on reexport."""
    profile = dict(profile)
    previous = previous or {}
    old_bones = {bone['name']: bone for bone in previous.get('bones', [])}
    old_gains = {row['name']: row for row in previous.get('bone_strengths', [])}
    rows = []
    for bone in profile['bones']:
        row = {'name': bone['name']}
        prefix = 'reverse' if bone.get('bone_type') == 'REVERSE_MORPH' else 'morph'
        for axis, default in [('vertical', 1), ('lateral', .5)]:
            field = axis+'_strength'
            authored = float(bone.get(field, default))
            old_bone = old_bones.get(bone['name'], {})
            if bone['name'] in old_gains and authored == old_bone.get(field, default):
                value = old_gains[bone['name']][axis]
            elif field not in old_bone and authored == default:
                gain = profile.get(prefix+'_strength', profile.get('global_strength', 1))
                value = profile.get(prefix+'_'+field, gain*(profile.get('lateral_strength', .5) if axis == 'lateral' else 1))
            else:
                value = authored
            if not np.isfinite(value) or value < 0:
                raise ValueError('본별 강도는 0 이상의 유한한 값이어야 합니다: '+bone['name'])
            row[axis] = float(value)
        rows.append(row)
    profile['bone_strengths'] = rows
    profile['flags'] = (profile['flags'] & ~16) | 32 | 128
    profile['required_runtime_features'] = 5
    for prefix in ('morph', 'reverse'):
        for suffix in ('strength', 'vertical_strength', 'lateral_strength'):
            profile.pop(prefix+'_'+suffix, None)
    profile.pop('global_strength', None)
    profile.pop('lateral_strength', None)
    return profile


def build_profile(ini_path, target, positions, weights, rigid, indices, bones, requested=None):
    count = len(bones)
    kinds = [bone.get('bone_type', 'MORPH') for bone in bones]
    if any(kind not in {'MORPH', 'REVERSE_MORPH'} for kind in kinds):
        raise ValueError('지원하지 않는 물리 본 종류입니다.')
    reverse = 'REVERSE_MORPH' in kinds
    if not 1 <= count <= 64 or weights.shape != (len(positions), count):
        raise ValueError('GIMI 공용 엔진은 1~64개의 모핑 본을 지원합니다.')
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError('Invalid morph weights')
    strength_types = list(dict.fromkeys(kind for index, kind in enumerate(kinds)
                                       if np.any(weights[:, index] > 1e-5)))
    if not np.isfinite(positions).all() or rigid.shape != (len(positions),) or not np.isfinite(rigid).all():
        raise ValueError('Invalid vertex positions or rigid mask')
    anchor, frame, ib = choose_anchors(positions, weights, rigid, indices, requested)
    ident = profile_id(Path(ini_path).name, target['resource'])
    profile = {
        'schema': SCHEMA, 'api_version': 1, 'name': target['resource'],
        'profile_id': ident, 'vertex_count': len(positions), 'vertex_stride': 40,
        'bone_count': count, 'mode': 'vertical_lateral', 'gradient_enabled': True, 'flags': 47 if reverse else 39,
        'strength_types': strength_types,
        **({'morph_vertical_strength': 1, 'morph_lateral_strength': .5} if 'MORPH' in strength_types else {}),
        **({'reverse_vertical_strength': 1, 'reverse_lateral_strength': .5} if 'REVERSE_MORPH' in strength_types else {}),
        'lateral_directions': [-1 if kind == 'REVERSE_MORPH' else 1 for kind in kinds],
        'lateral_directions_file': 'LateralDirections.buf',
        'required_runtime_features': 3,
        'lateral_strength': .5,
        'position_resource': target['resource'], 'position_file': target['filename'],
        'position_sha256': hashlib.sha256(target['path'].read_bytes()).hexdigest(),
        'source_ini': Path(ini_path).name, 'body_index_resource': ib,
        'anchor_vertex_indices': anchor, 'bind_frame_rows': frame.tolist(),
        'parameter_rows_per_bone': 3, 'state_float4_rows': 8+3*count,
        'weights_file': 'Weights.buf', 'gradients_file': 'Gradients.buf',
        'parameters_file': 'Parameters.buf', 'bind_frame_file': 'BindFrame.buf',
        'actor_frame_file': 'ActorFrame.buf', 'state_file': 'State.buf', 'bones': bones,
    }
    tri = np.vstack([entry['triangles'] for entry in indices])
    data = {
        'Weights.buf': np.column_stack([weights, rigid]).astype('<f4').tobytes(),
        'LateralDirections.buf': np.asarray(profile['lateral_directions'], dtype='<f4').tobytes(),
        'Gradients.buf': gradients(positions, weights, rigid, tri).tobytes(),
        'Parameters.buf': parameters(bones), 'BindFrame.buf': frame.tobytes(),
        'ActorFrame.buf': bytes(160), 'State.buf': bytes((8+3*count)*16),
        'physics-profile.json': (json.dumps(profile, ensure_ascii=False, indent=2)+'\n').encode('utf-8'),
    }
    if any('root_head' in bone for bone in bones):
        if not all('root_head' in bone and 'root_tail' in bone for bone in bones):
            raise ValueError('모든 물리 본의 뿌리 정보를 내보내야 합니다.')
        data['RootFrames.buf'] = root_frames(bones)
        profile.update(flags=profile['flags'] | 64, deformation_mode='root_rotation',
                       root_frames_file='RootFrames.buf', root_frame_rows_per_bone=2, required_runtime_features=4)
    else:
        profile['deformation_mode'] = 'translation'
    data['physics-profile.json'] = (json.dumps(profile, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
    return profile, data


def _block(lines, newline, original=None):
    result = [START+newline]
    if original is not None:
        result.append(ORIG+original+(newline if not original.endswith('\n') else ''))
    result.extend(line+newline for line in lines)
    result.append(END+newline)
    return ''.join(result)


def render_adapter(profile, data_relative):
    ident = profile['profile_id']
    code = (Path(__file__).parent/'templates/gimi_adapter.ini.txt').read_text(encoding='utf-8')
    bone_controls, bone_restore = [], []
    if profile['flags'] & 128:
        strength_controls = 'y238 = 1'
        assert len(profile['bone_strengths']) == profile['bone_count']
        for index in range(profile['bone_count']):
            for axis_index, axis in enumerate(('vertical', 'lateral')):
                slot = 'xyzw'[(index % 2)*2+axis_index]+str(200+index//2)
                local = f'$cp_saved_bone_{index+1:02d}_{axis}'
                bone_controls.extend([f'local {local} = {slot}',f'{slot} = $cp_bone_{index+1:02d}_{axis}_strength'])
                bone_restore.append(f'{slot} = {local}')
    elif profile['flags'] & 32:
        controls = ['y238 = 1']
        for slot, kind, name in [('z239', 'MORPH', 'morph_vertical_strength'),
                                 ('w239', 'REVERSE_MORPH', 'reverse_vertical_strength'),
                                 ('z240', 'MORPH', 'morph_lateral_strength'),
                                 ('w240', 'REVERSE_MORPH', 'reverse_lateral_strength')]:
            controls.append(slot+' = '+('$cp_'+name if kind in profile.get('strength_types', []) else '0'))
        strength_controls = '\n    '.join(controls)
    elif profile['flags'] & 16:
        strength_controls = 'y238 = 1\n    z239 = '+('$cp_morph_strength' if 'MORPH' in profile.get('strength_types', []) else '0')+'\n    w239 = '+('$cp_reverse_strength' if 'REVERSE_MORPH' in profile.get('strength_types', []) else '0')
    else:
        strength_controls = 'y238 = $cp_strength'
    code = code.replace('    @BONE_CONTROLS@\n', ''.join('    '+line+'\n' for line in bone_controls))
    code = code.replace('    @BONE_RESTORE@\n', ''.join('    '+line+'\n' for line in bone_restore))
    for marker, value in {
        '@VERTICES@': profile['vertex_count'], '@BONES@': profile['bone_count'],
        '@GROUPS@': (profile['vertex_count']+63)//64,
        '@FLAGS@': profile['flags'],
        '@DIRECTION_BINDING@': 'cs-t5 = ResourceCPLateralDirections' if profile['flags'] & 8 else '',
        '@ROOT_BINDING@': 'cs-t6 = ResourceCPRootFrames' if profile['flags'] & 64 else '',
        '@STRENGTH_CONTROLS@': strength_controls,
        '@LATERAL_CONTROL@': 'y239 = 1' if profile['flags'] & 32 else 'y239 = $cp_lateral_strength',
        **{'@ANCHOR'+str(i)+'@': index for i, index in enumerate(profile['anchor_vertex_indices'])},
    }.items():
        code = code.replace(marker, str(value))
    if re.search('@[A-Z0-9]+@', code):
        raise ValueError('Unresolved adapter template')
    code = code.replace('$cp_', f'$gcp_{ident}_').replace('ResourceCP', f'ResourceGCP{ident}').replace('CommandListCP', f'CommandListGCP{ident}').replace('TextureOverrideCP', f'TextureOverrideGCP{ident}')
    if profile['flags'] & (8 | 16 | 32 | 64 | 128):
        # Old providers return no feature bit: keep the original mesh selected.
        required = 5 if profile['flags'] & 128 else 4 if profile['flags'] & 64 else 3 if profile['flags'] & 32 else 2 if profile['flags'] & 16 else 1
        code = code.replace(f'if $gcp_{ident}_online &&', f'if $gcp_{ident}_features >= {required} && $gcp_{ident}_online &&')
    resource = f'ResourceGCP{ident}'
    v = '$gcp_'+ident+'_'
    condition = profile.get('outfit_condition', '')
    if condition:
        for operation in ('Capture', 'Apply'):
            header = f'[CommandListGCP{ident}{operation}]\n'
            code = code.replace(header, header+f'run = CommandListGCP{ident}Outfit\n', 1)
        code = code.replace(v+'enabled && $costume_mods', v+'enabled && '+v+'outfit_active && $costume_mods')
        code += '\n'.join([
            '', f'[CommandListGCP{ident}Outfit]',
            '; Outfit physics: '+profile['position_resource'],
            '; EDIT: 1 = physics on, 0 = original mesh. Keep the condition in sync with the merge.',
            'if '+condition, f'    {v}outfit_active = {profile.get("outfit_physics_enabled", 1)}', 'else', f'    {v}outfit_active = 0', 'endif',
            f'if {v}outfit_active != {v}outfit_previous',
            f'    clear = {resource}State', f'    {v}has_actor = 0', f'    {v}prepared = 0',
            f'    {v}outfit_previous = {v}outfit_active', 'endif', '',
        ])
    def section(name, contents=''):
        return '\n['+resource+name+']\n'+contents+'\n'
    code += section('API')
    code += section('Base', 'type = StructuredBuffer\nstride = 40\nfilename = '+profile['position_file'])
    for name in ('Weights', 'Gradients'):
        code += section(name, f'type = Buffer\nformat = R32_TYPELESS\nmisc_flags = buffer_allow_raw_views\nbind_flags = shader_resource\nstride = 4\nfilename = {data_relative}/{name}.buf')
    for name in ('Parameters', 'BindFrame'):
        code += section(name, f'type = StructuredBuffer\nstride = 16\nfilename = {data_relative}/{name}.buf')
    if profile['flags'] & 8:
        code += section('LateralDirections', f'type = StructuredBuffer\nstride = 4\nfilename = {data_relative}/LateralDirections.buf')
    if profile['flags'] & 64:
        code += section('RootFrames', f'type = StructuredBuffer\nstride = 16\nfilename = {data_relative}/RootFrames.buf')
    code += section('State', f'type = RWStructuredBuffer\nstride = 16\nfilename = {data_relative}/State.buf')
    code += section('ActorFrame', 'type = RWStructuredBuffer\nstride = 16\narray = 10')
    code += section('ActorSnapshot', f'type = Buffer\nbind_flags = constant_buffer\nfilename = {data_relative}/ActorFrame.buf')
    code += section('LiveObject', 'type = Buffer\nbind_flags = constant_buffer')
    for name in 'ABC':
        code += section('Live'+name, 'type = Buffer\nformat = R32_TYPELESS\nmisc_flags = buffer_allow_raw_views\nbind_flags = shader_resource\nstride = 4')
    code += section('Output', 'type = RWBuffer\nformat = R32_TYPELESS\nmisc_flags = buffer_allow_raw_views\nbind_flags = vertex_buffer shader_resource unordered_access\nstride = 40\nfilename = '+profile['position_file'])
    for name in ('CB13', 'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T120', 'U0'):
        code += section('Saved'+name)
    constants = []
    values = {'enabled': profile.get('enabled', 1), 'online': 0, 'features': 0, 'prepared': 0, 'seen': 0, 'has_actor': 0,
              'kick': 0, 'reset': 0}
    if profile['flags'] & 128:
        for index, row in enumerate(profile['bone_strengths'], 1):
            for axis in ('vertical', 'lateral'):
                values[f'bone_{index:02d}_{axis}_strength'] = row[axis]
    elif profile['flags'] & 32:
        for kind, prefix in [('MORPH', 'morph'), ('REVERSE_MORPH', 'reverse')]:
            if kind in profile.get('strength_types', []):
                values[prefix+'_vertical_strength'] = profile.get(prefix+'_vertical_strength', 1)
                values[prefix+'_lateral_strength'] = profile.get(prefix+'_lateral_strength', .5)
    elif profile['flags'] & 16:
        for kind, name in [('MORPH', 'morph_strength'), ('REVERSE_MORPH', 'reverse_strength')]:
            if kind in profile.get('strength_types', []):
                values[name] = profile.get(name, profile.get('global_strength', 1))
    else:
        values['strength'] = profile.get('global_strength', 1)
    if not profile['flags'] & 32:
        values['lateral_strength'] = profile.get('lateral_strength', .5)
    for name, value in values.items():
        if name.startswith('bone_'):
            index = int(name.split('_')[1])-1
            bone = profile['bones'][index]
            label = bone['name'].replace('\n',' ').replace('\r',' ')
            constants.append('; '+label+' · '+('상하 강도' if '_vertical_' in name else '좌우 강도'))
        if name in {'morph_strength', 'reverse_strength'}:
            constants.append('; '+('모핑 본 강도' if name == 'morph_strength' else '리버스 본 강도'))
        if name in {'morph_vertical_strength', 'morph_lateral_strength', 'reverse_vertical_strength', 'reverse_lateral_strength'}:
            constants.append('; '+('모핑 본 ' if name.startswith('morph_') else '리버스 본 ')+('상하 강도' if '_vertical_' in name else '좌우 강도'))
        constants.append(f'global $gcp_{ident}_{name} = {value:.17g}')
    if condition:
        constants.extend([f'global {v}outfit_active = 0', f'global {v}outfit_previous = 0'])
    for name in ('token', 'online', 'api', 'apply'):
        constants.append(f'global persist $gcp_{ident}_diag_{name} = 0')
    present = [f'run = CommandListGCP{ident}Probe', f'if !{v}seen || !{v}online || !{v}enabled || !$costume_mods', f'    clear = {resource}State', f'    {v}has_actor = 0', 'endif', f'{v}seen = 0', f'{v}prepared = 0']
    if condition:
        present.insert(0, f'run = CommandListGCP{ident}Outfit')
        present[2] += ' || !'+v+'outfit_active'
    return code, constants, present


def inject_text(original, profiles, debug_key=None):
    clean = strip_generated(original)
    if 'global $cp_' in clean or '[XXMI-PHYSICS-START]' in clean:
        raise ValueError('기존 다른 물리 연결이 있습니다. 원본 복사본을 선택하거나 먼저 기존 주입을 롤백해주세요.')
    newline = '\r\n' if '\r\n' in clean else '\n'
    footer, constants, present = [], [], []
    position_map, index_map = {}, {}
    for p in profiles:
        ident = p['profile_id']; directory = 'PhysicsData/'+ident
        code, c, pr = render_adapter(p, directory)
        footer.extend(code.splitlines()); constants.extend(c); present.extend(pr)
        position_map.setdefault(p['position_resource'].casefold(), []).append(p)
        index_map.setdefault(p['body_index_resource'].casefold(), []).append(p)
    if debug_key:
        if not re.fullmatch(r'[a-zA-Z0-9_+ ]+', debug_key):
            raise ValueError('Invalid debug key')
        footer.extend(['[KeyGCPDebugToggle]', 'key = '+debug_key, 'type = cycle'])
        footer.extend('$gcp_'+p['profile_id']+'_enabled = 1,0' for p in profiles)
    out, current = [], ''
    added_c, added_p, bound, captured = False, False, set(), set()
    for line in clean.splitlines(keepends=True):
        match = re.match(r'^\s*\[([^\]]+)\]\s*(?:;.*)?$', line)
        if match:
            current = match[1].strip().casefold()
            out.append(line)
            if current == 'constants':
                out.append(_block(constants, newline)); added_c = True
            elif current == 'present':
                out.append(_block(present, newline)); added_p = True
            continue
        match = re.match(r'^(\s*)(vb0|ib)\s*=\s*(.*?)(?:\s*;.*)?(?:\r?\n)?$', line, re.I)
        if match and not current.startswith('resource'):
            indent, key, rhs = match.groups(); name = reference(rhs).casefold()
            matches = position_map.get(name) if key.lower() == 'vb0' else None
            if matches:
                body = [line.rstrip('\r\n')]
                for p in matches:
                    ident = p['profile_id']; v = '$gcp_'+ident+'_'
                    guard = v+'outfit_active && ' if p.get('outfit_condition') else ''
                    body.extend([indent+f'run = CommandListGCP{ident}Apply', indent+f'if {guard}{v}online && {v}enabled && {v}prepared && $costume_mods', indent+f'    vb0 = ref ResourceGCP{ident}Output', indent+'endif'])
                    bound.add(ident)
                out.append(_block(body, newline, original=line))
                continue
            if key.lower() == 'ib' and name in index_map:
                body = [line.rstrip('\r\n')]
                for p in index_map[name]:
                    body.append(indent+f'run = CommandListGCP{p["profile_id"]}Capture'); captured.add(p['profile_id'])
                out.append(_block(body, newline, original=line))
                continue
        out.append(line)
    expected = {p['profile_id'] for p in profiles}
    if bound != expected or captured != expected:
        raise ValueError('원본 INI에서 Position 교체 또는 몸통 IB 연결 위치를 확인할 수 없습니다.')
    if not added_c:
        footer = ['[Constants]', *constants, *footer]
    if not added_p:
        footer = ['[Present]', *present, *footer]
    if clean and not clean.endswith(('\n', '\r')):
        if out and not out[-1].endswith('\n'):
            out.append(newline)
        footer.append(NO_FINAL_NEWLINE)
    out.append(_block(footer, newline))
    result = ''.join(out)
    sections(result)
    if strip_generated(result) != clean:
        raise ValueError('INI lossless rollback check failed')
    return result
