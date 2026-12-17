"""Binary configuration and INI bindings for the versioned ZZMI/SRMI runtimes."""

from pathlib import Path
from struct import pack


CONFIG_SLOT = 55
DEFORM_GROUPS = 256
DEFORM_THREADS = 64

BONE_CONFIG = (("root_idx", "uint"), ("aux_idx", "uint"), ("bone_type", "uint"),
               ("chain_segs", "uint"), ("stiff_k", "float"), ("damp_c", "float"),
               ("inertia_scale", "float"), ("idle_scale", "float"), ("speed", "float"),
               ("whip_extra", "float"), ("gravity_factor", "float"),
               ("side_sign", "float"), ("head_cancel", "float"))


def namespace(game):
    return rf"CustomPhysicsLib\{game}"


def available(game):
    return rf"$\{namespace(game)}\available == 1"


def enabled(game):
    return rf"$\{namespace(game)}\enable == 1"


def toggle_command(game):
    return rf"run = CommandList\{namespace(game)}\Toggle"


def toggle_runtime_ini():
    return (
        "[CommandListToggle]\n"
        "if $last_toggle_time != time\n"
        "    $last_toggle_time = time\n"
        "    if $enable == 0\n"
        "        $enable = 1\n"
        "        pre Resource\\ShaderFixes\\help.ini\\Notification = ResourceXXMIPhysOn\n"
        "    else\n"
        "        $enable = 0\n"
        "        pre Resource\\ShaderFixes\\help.ini\\Notification = ResourceXXMIPhysOff\n"
        "    endif\n"
        "    pre run = CustomShader\\ShaderFixes\\help.ini\\FormatText\n"
        "    pre $\\ShaderFixes\\help.ini\\notification_timeout = time + 1.0\n"
        "endif\n\n"
        "[ResourceXXMIPhysOn]\n"
        "type = Buffer\n"
        "data = \"Custom Physics: ON\"\n\n"
        "[ResourceXXMIPhysOff]\n"
        "type = Buffer\n"
        "data = \"Custom Physics: OFF\"\n"
    )


def toggle_key_section(game, toggle_key):
    return (
        "[KeyXXMIPhysToggle]\n"
        f"Key = {toggle_key}\n"
        f"condition = $xxmi_phys_active == 1 && {available(game)}\n"
        "type = hold\n"
        f"{toggle_command(game)}\n\n"
    )


def run_shader(game, stage):
    return rf"run = CustomShader\{namespace(game)}\{stage}"


def shader_resources(section, filename):
    return f"""[{section}]
type = StructuredBuffer
stride = 4
filename = CustomPhysics/{filename}.buf

"""


class ShaderConfig:
    """Store each field in 32-bit words, using the same layout for Python and HLSL."""

    def __init__(self, num_bones):
        self.num_bones = num_bones
        self.header = []
        self.bone_fields = []
        self.scalar("NUM_BONES", "uint", num_bones)

    def scalar(self, name, kind, value):
        self.header.append((name, (kind,), [value]))

    def vector(self, name, value):
        self.header.append((name, ("float",) * len(value), [value]))

    def array(self, name, kind, values):
        self.bone_fields.append((name, (kind,), values))

    def vectors(self, name, width, values):
        self.bone_fields.append((name, ("float",) * width, values))

    def configs(self, values):
        self.bone_fields.append(("BONES", tuple(kind for _, kind in BONE_CONFIG), values))

    def write(self, export_dir, stem):
        payload = bytearray()
        for name, kinds, values in self.header + self.bone_fields:
            fmt = "<" + "".join("I" if kind == "uint" else "f" for kind in kinds)
            for value in values:
                packed = (value,) if len(kinds) == 1 else value
                payload.extend(pack(fmt, *packed))
        path = Path(export_dir) / f"{stem}.buf"
        path.write_bytes(payload)
        return path

    def hlsl(self):
        lines = [f"StructuredBuffer<uint> PhysicsConfig : register(t{CONFIG_SLOT});"]
        if any(name == "BONES" for name, _, _ in self.bone_fields):
            members = "\n".join(f"    {kind} {name};" for name, kind in BONE_CONFIG)
            lines.extend(("struct BoneConfig {", members, "};"))
        header_width = sum(len(kinds) for _, kinds, _ in self.header)
        header_offset = 0
        bone_offset = 0
        fields = [(False, field) for field in self.header]
        fields.extend((True, field) for field in self.bone_fields)
        for indexed, (name, kinds, _) in fields:
            width = len(kinds)
            kind = kinds[0] if width == 1 else f"float{width}"
            if indexed:
                offset = f"{header_width} + NUM_BONES * {bone_offset} + b * {width}"
                bone_offset += width
            else:
                offset = str(header_offset)
                header_offset += width
            words = [f"PhysicsConfig[{offset} + {i}]" for i in range(width)]
            values = [f"asfloat({word})" if t == "float" else word for t, word in zip(kinds, words)]
            if name == "BONES":
                assignments = " ".join(
                    f"cfg.{field} = {value};" for (field, _), value in zip(BONE_CONFIG, values)
                )
                lines.append(f"BoneConfig BONES(uint b) {{ BoneConfig cfg; {assignments} return cfg; }}")
            else:
                expression = values[0] if width == 1 else f"{kind}({', '.join(values)})"
                if indexed:
                    lines.append(f"{kind} {name}(uint b) {{ return {expression}; }}")
                else:
                    lines.append(f"#define {name} ({expression})")
        return "\n".join(lines)


def rest_positions(num_bones, roots, tips, default_root=(0.0, 0.0, 1.5)):
    root_values, tip_values = [], []
    for index in range(num_bones):
        root = roots[index] if roots and index < len(roots) else None
        root = default_root if root is None else root
        tip = tips[index] if tips and index < len(tips) else None
        tip = (root[0], root[1], root[2] - 0.8) if tip is None else tip
        root_values.append(tuple(round(value, 6) for value in root))
        tip_values.append(tuple(round(value, 6) for value in tip))
    return root_values, tip_values


def rounded_bone_configs(configs):
    return [(*cfg[:4], *(round(value, 4) for value in cfg[4:])) for cfg in configs]


def _tracking_triangle(positions, eligible):
    import numpy as np

    candidates = np.flatnonzero(eligible & np.isfinite(positions).all(axis=1))
    indices = (0, 0, 0)
    if len(candidates) >= 3:
        points = positions[candidates]
        a = int(((points - points.mean(axis=0)) ** 2).sum(axis=1).argmin())
        edges = points - points[a]
        b = int((edges ** 2).sum(axis=1).argmax())
        areas = (np.cross(edges[b], edges) ** 2).sum(axis=1)
        c = int(areas.argmax())
        if areas[c] > 1e-10:
            indices = tuple(int(candidates[i]) for i in (a, b, c))
    return indices


def _rigid_bone_triangle(positions, eligible, blend_file, prefer_center=False):
    import numpy as np

    skin = np.fromfile(blend_file, dtype="<f4")
    if skin.size != len(positions) * 8:
        return None
    skin = skin.reshape(-1, 8)
    weights = skin[:, :4]
    lane = weights.argmax(axis=1)
    rows = np.arange(len(skin))
    pure = eligible & (weights[rows, lane] >= 0.99999)
    if not np.any(pure):
        return None
    indices = skin[:, 4:].copy().view("<u4")[rows, lane]
    bones, counts = np.unique(indices[pure], return_counts=True)
    ordered = bones[np.argsort(-counts, kind="stable")]

    if prefer_center:
        elig_pts = positions[eligible & np.isfinite(positions).all(axis=1)]
        x_mid = float(np.median(elig_pts[:, 0])) if len(elig_pts) else 0.0
        centered = []
        fallback = []
        for bone in ordered:
            b_mask = pure & (indices == bone)
            b_pts = positions[b_mask]
            if len(b_pts) < 3:
                continue
            x_off = abs(float(np.median(b_pts[:, 0])) - x_mid)
            if x_off <= 0.18:
                centered.append(bone)
            else:
                fallback.append(bone)
        ordered = list(centered) + list(fallback)

    for bone in ordered:
        triangle = _tracking_triangle(positions, pure & (indices == bone))
        if len(set(triangle)) == 3:
            return triangle
    return None


def export_actor_anchors(export_dir, idx, positions, eligible, head_eligible=None, blend_file=None):
    """Keep the actor and optional head tracking samples independent and on rigid core bones."""
    import numpy as np

    rigid_actor = _rigid_bone_triangle(positions, eligible, blend_file, prefer_center=True) if blend_file else None
    if rigid_actor is not None:
        indices = rigid_actor
    else:
        valid = eligible & np.isfinite(positions).all(axis=1)
        if np.any(valid):
            x_mid = float(np.median(positions[valid, 0]))
            core = valid & (np.abs(positions[:, 0] - x_mid) <= 0.18)
            core_tri = _tracking_triangle(positions, core) if int(np.count_nonzero(core)) >= 3 else (0, 0, 0)
            indices = core_tri if len(set(core_tri)) == 3 else _tracking_triangle(positions, eligible)
        else:
            indices = _tracking_triangle(positions, eligible)

    if head_eligible is not None:
        region = eligible & head_eligible
        rigid = _rigid_bone_triangle(positions, region, blend_file, prefer_center=False) if blend_file else None
        indices += rigid or _tracking_triangle(positions, region)
    (Path(export_dir) / f"CustomPhysicsTrack_{idx}.buf").write_bytes(pack(f"<{len(indices)}I", *indices))


def append_live_colliders_to_track(export_dir, idx, bindings):
    """Append inline live collider vertex pairs to CustomPhysicsTrack_{idx}.buf."""
    from ..core.hair_colliders import LIVE_COL_MAGIC_INLINE, MAX_COLLIDERS

    if not bindings:
        return
    track_path = Path(export_dir) / f"CustomPhysicsTrack_{idx}.buf"
    if not track_path.is_file():
        return
    raw = bytearray(track_path.read_bytes())
    # Ensure at least 6 uints (actor + head triangles) precede the inline collider block.
    while len(raw) < 24:
        raw.extend(pack("<I", 0))
    items = list(bindings)[:MAX_COLLIDERS]
    raw.extend(pack("<2I", LIVE_COL_MAGIC_INLINE, len(items)))
    for slot_ci, vA, vB, rad_buf in items:
        raw.extend(pack("<3If", int(slot_ci), int(vA), int(vB), float(rad_buf)))
    track_path.write_bytes(bytes(raw))


def export_body_collider_track(export_dir, idx, bindings):
    """Write standalone collider-only track buffer for split-buffer Body/Head draw sections."""
    from ..core.hair_colliders import LIVE_COL_MAGIC_BODY, MAX_COLLIDERS

    items = list(bindings or ())[:MAX_COLLIDERS]
    if not items:
        return None
    payload = bytearray(pack("<2I", LIVE_COL_MAGIC_BODY, len(items)))
    for slot_ci, vA, vB, rad_buf in items:
        payload.extend(pack("<3If", int(slot_ci), int(vA), int(vB), float(rad_buf)))
    out_path = Path(export_dir) / f"CustomPhysicsColTrack_{idx}.buf"
    out_path.write_bytes(bytes(payload))
    return out_path


ACTOR_MOTION_HLSL = """
float3 LiveToRestVector(float3 v, float time, uint boneCount)
{
    uint actor = boneCount * 8;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < actor + 24)
        return v;
    float4 live = PhysState[actor + 2];
    float4 restX = PhysState[actor + 21];
    if (restX.w < 0.5 || live.w < 0.5 || abs(time - live.x) > 0.04)
        return v;
    uint head = boneCount * (8 + 17) + 24;
    bool headBasis = restX.w > 1.5 && rows >= head + 3;
    float3 x = PhysState[headBasis ? head : actor + 4].xyz;
    float3 y = PhysState[headBasis ? head + 1 : actor + 5].xyz;
    return restX.xyz * dot(v, x) + PhysState[actor + 22].xyz * dot(v, y)
         + PhysState[actor + 23].xyz * dot(v, cross(x, y));
}

float3 HeadTurnInRestFrame(float time, uint boneCount)
{
    uint head = boneCount * (8 + 17) + 24;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    if (rows < head + 3)
        return 0;
    float4 turn = PhysState[head + 2];
    return abs(time - turn.w) <= 0.0001 ? turn.xyz : 0;
}

// The tracker writes current and previous orthonormal frames after validating the sample.
float3 StabilizeActorDelta(float3 measured, float3 root, float time, float dt, uint boneCount)
{
    uint slot = boneCount * 8 + 2;
    float4 sample = PhysState[slot];
    if (sample.z < 0.5 || abs(time - sample.x) > 0.0001 ||
            abs(sample.y - dt) > 0.002)
        return measured;

    float3 center = PhysState[slot + 1].xyz;
    float3 offset = root - center;
    float3 x = PhysState[slot + 2].xyz;
    float3 y = PhysState[slot + 3].xyz;
    float3 z = cross(x, y);
    float3 oldX = PhysState[slot + 5].xyz;
    float3 oldY = PhysState[slot + 6].xyz;
    float3 previous = PhysState[slot + 4].xyz +
        oldX * dot(offset, x) + oldY * dot(offset, y) + cross(oldX, oldY) * dot(offset, z);
    float3 bodyDelta = root - previous;
    float3 localDelta = measured - bodyDelta;
    float3 smoothBody = (PhysState[slot + 7].xyz + cross(PhysState[slot + 8].xyz, offset)) * sample.y;
    return length(bodyDelta) < 0.25 ? localDelta + lerp(bodyDelta, smoothBody, 0.25) : measured;
}
"""


def actor_tracking_ini(game, idx, stage="Track"):
    return f"""cs-t56 = ref ResourcePhysicsTrack_{idx}
{run_shader(game, stage)}
cs-t56 = null"""


def write_morph_frames(export_dir, idx, names, world_frames, world_to_buffer):
    from ..bone.frames import swing_frame
    from mathutils import Vector
    import numpy as np

    payload = bytearray(pack("<4f", 31415.0, 0.0, 0.0, 0.0))
    for name in names:
        if name in world_frames:
            points = [world_to_buffer @ Vector(p) for p in world_frames[name]]
            payload.extend(pack("<8f", *swing_frame(np.asarray(points))))
        else:
            payload.extend(bytes(32))
    (Path(export_dir) / f"CustomPhysicsMorphFrames_{idx}.buf").write_bytes(payload)


def morph_frames_resource(idx):
    return f"""[ResourcePhysicsMorphFrames_{idx}]
type = StructuredBuffer
stride = 16
filename = CustomPhysics/CustomPhysicsMorphFrames_{idx}.buf

"""


MORPH_SWING_HLSL = """
StructuredBuffer<float4> MorphFrames : register(t57);

bool HasMorphFrames(uint count)
{
    uint rows, stride;
    MorphFrames.GetDimensions(rows, stride);
    return rows == count * 2 + 1 && MorphFrames[0].x == 31415.0;
}

void BlendMorphSwing(uint bone, float weight, float3 drive, inout float4 real, inout float4 dual)
{
    float4 frame = MorphFrames[1 + bone * 2];
    float4 axis = MorphFrames[2 + bone * 2];
    float3 offset = (drive - axis.xyz * dot(axis.xyz, drive)) / frame.w;
    float slope = length(offset);
    if (slope < 1e-10)
        return;
    float3 target = normalize(axis.xyz + offset * min(1.0, axis.w / slope));
    float4 rotation = normalize(float4(cross(axis.xyz, target), 1.0 + dot(axis.xyz, target)));
    real += weight * (rotation - float4(0, 0, 0, 1));
    dual.xyz += weight * cross(frame.xyz, rotation.xyz);
}

float3 MorphSquashOffset(uint bone, float weight, float3 drive, float3 pos)
{
    float4 frame = MorphFrames[1 + bone * 2];
    float sz = 1.0 + clamp(-drive.z * 1.4, -0.045, 0.045);
    float sxy = rsqrt(max(sz, 0.5));
    float3 rel = pos - frame.xyz;
    return rel * (float3(sxy, sxy, sz) - 1.0) * weight;
}

float3 RotateMorphVector(float3 direction, float4 q)
{
    return direction + 2.0 * cross(q.xyz, cross(q.xyz, direction) + q.w * direction);
}

void ApplyMorphSwing(inout Vertex v, float4 real, float4 dual)
{
    float scale = rcp(length(real));
    float4 q = real * scale;
    float4 d = dual * scale;
    d -= q * dot(q, d);
    float3 translation = 2.0 * (q.w * d.xyz - d.w * q.xyz + cross(q.xyz, d.xyz));
    v.position = RotateMorphVector(v.position, q) + translation;
    v.normal = RotateMorphVector(v.normal, q);
    v.tangent.xyz = RotateMorphVector(v.tangent.xyz, q);
#ifdef XXMI_VERTEX_STRIDE_56
    v.tangent1.xyz = RotateMorphVector(v.tangent1.xyz, q);
#endif
}
"""


def export_chain_frames(export_dir, idx, names, chains, world_to_buffer, props, colliders=None):
    from mathutils import Vector
    from ..core.chain_skinning import MAX_SEGMENTS
    from ..core.hair_colliders import MAX_COLLIDERS
    from ..core import get_bone_plugin
    from ..bone.data import get_bone_params

    colliders = list(colliders or ())[:MAX_COLLIDERS]
    payload = bytearray(pack("<4f", 31711.0, float(len(colliders)), 0.0, 0.0))
    for name in names:
        if name not in chains:
            payload.extend(bytes(16 * (MAX_SEGMENTS + 1)))
            continue
        _, points = chains[name]
        params = get_bone_params(props, name)
        plugin = get_bone_plugin(params["bone_type"])
        gain = plugin.get_effective_strength(params) if plugin.scale_authored_chain_drive else 1.0
        positions = [world_to_buffer @ Vector(point) for point in points]
        lengths = [(b - a).length for a, b in zip(positions, positions[1:])]
        metadata = (len(points) - 1, gain, plugin.chain_root_transition(params, lengths))
        for i, position in enumerate(positions):
            payload.extend(pack("<4f", *position, metadata[i] if i < len(metadata) else 0))
        for i in range(len(positions), MAX_SEGMENTS + 1):
            payload.extend(pack("<4f", 0, 0, 0, metadata[i] if i < len(metadata) else 0))

    if colliders:
        buf_scale = max(1e-5, (world_to_buffer.to_3x3() @ Vector((1.0, 0.0, 0.0))).length)
        for cx, cy, cz, radius in colliders:
            center_buf = world_to_buffer @ Vector((cx, cy, cz))
            payload.extend(pack("<4f", center_buf.x, center_buf.y, center_buf.z, float(radius) * buf_scale))

    (Path(export_dir) / f"CustomPhysicsChainFrames_{idx}.buf").write_bytes(payload)


def chain_frames_resource(idx):
    return f"""[ResourcePhysicsChainFrames_{idx}]
type = StructuredBuffer
stride = 16
filename = CustomPhysics/CustomPhysicsChainFrames_{idx}.buf

"""


CHAIN_FRAMES_HLSL = """
StructuredBuffer<float4> ChainFrames : register(t58);

uint ChainSegmentCount(uint bone, uint boneCount)
{
    uint rows, stride;
    ChainFrames.GetDimensions(rows, stride);
    if (rows < boneCount * 9 + 1 || ChainFrames[0].x != 31711.0)
        return 0;
    return min(8u, (uint)ChainFrames[1 + bone * 9].w);
}

uint ChainColliderCount(uint boneCount)
{
    uint rows, stride;
    ChainFrames.GetDimensions(rows, stride);
    if (rows < boneCount * 9 + 1 || ChainFrames[0].x != 31711.0)
        return 0;
    uint count = min(12u, (uint)ChainFrames[0].y);
    return (rows >= boneCount * 9 + 1 + count) ? count : 0;
}

"""

CHAIN_NODE_STATE_HLSL = """
uint ChainNodeStateBase(uint bone)
{
    return NUM_BONES * 8 + 24 + bone * 17;
}

bool HasChainNodeState(uint bone)
{
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    return rows >= ChainNodeStateBase(bone) + 17;
}

float3 ChainNodeOffset(uint bone, uint node)
{
    return PhysState[ChainNodeStateBase(bone) + 1 + node * 2].xyz;
}
"""

CHAIN_SKINNING_HLSL = """
bool ChainNodesReady(uint b)
{
    return HasChainNodeState(b) && PhysState[ChainNodeStateBase(b)].w == 2.0;
}

float4 AccumulateChainRotation(float4 parent, float3 angle)
{
    float magnitude = length(angle);
    float halfAngle = magnitude * 0.5;
    float4 local = float4(angle * (sin(halfAngle) / max(magnitude, 1e-8)), cos(halfAngle));
    float3 v = parent.w * local.xyz + local.w * parent.xyz + cross(parent.xyz, local.xyz);
    return normalize(float4(v, parent.w * local.w - dot(parent.xyz, local.xyz)));
}

float3 RigidChainDisplacement(uint b, uint count, float weight)
{
    uint base = 1 + b * 9;
    float node = saturate(weight / PEAK_WEIGHT(b)) * count;
    float4 rotation = float4(0, 0, 0, 1);
    float3 shift = 0;
    for (uint i = 0; i < count; ++i) {
        float fraction = saturate(node - i);
        if (fraction <= 0) break;
        float3 edge = ChainFrames[base + i + 1].xyz - ChainFrames[base + i].xyz;
        rotation = AccumulateChainRotation(rotation, ChainNodeOffset(b, i) * ChainFrames[base + 1].w);
        shift += (RotateMorphVector(edge, rotation) - edge) * fraction;
    }
    return shift;
}

float3 SkinAuthoredChain(uint b, uint count, float weight, float3 position)
{
    uint base = 1 + b * 9;
    float totalLength = 0;
    for (uint index = 0; index < count; ++index)
        totalLength += distance(ChainFrames[base + index].xyz, ChainFrames[base + index + 1].xyz);

    float3 posed[9];
    float4 rotations[8];
    posed[0] = ChainFrames[base].xyz;
    float3 previousDrive = 0;
    float lengthSoFar = 0;
    float nearest = 3.402823e+38;
    uint selected = 0;
    float fraction = 0;
    float selectedArc = 0;
    float3 radial = 0;
    float peak = PEAK_WEIGHT(b);
#ifdef XXMI_WORLD_CHAIN_FOLLOW
    uint followBase = 25 * NUM_BONES + 27 + 25 * b;
    uint rows, stride;
    PhysState.GetDimensions(rows, stride);
    bool useFollow = false;
    if (rows >= followBase + 25)
        useFollow = PhysState[followBase].w == 1;
#endif
    bool useNodes = ChainNodesReady(b);
    float4 parentRotation = float4(0, 0, 0, 1);
    for (uint s = 0; s < count; ++s) {
        float3 start = ChainFrames[base + s].xyz;
        float3 edge = ChainFrames[base + s + 1].xyz - start;
        float segmentLength = length(edge);
        if (segmentLength < 1e-5)
            return 0;
        float3 axis = edge / segmentLength;
        float u = saturate(dot(position - start, axis) / segmentLength);
        float3 offset = position - (start + u * edge);
        float metric = dot(offset, offset);
        if (metric < nearest) {
            nearest = metric;
            selected = s;
            fraction = u;
            selectedArc = lengthSoFar + u * segmentLength;
            radial = offset;
        }
        lengthSoFar += segmentLength;
        if (useNodes) {
            parentRotation = AccumulateChainRotation(parentRotation, ChainNodeOffset(b, s) * ChainFrames[base + 1].w);
#ifdef XXMI_WORLD_CHAIN_FOLLOW
            if (useFollow) parentRotation = PhysState[followBase + 17 + s];
#endif
            rotations[s] = parentRotation;
            posed[s + 1] = posed[s] + RotateMorphVector(edge, parentRotation);
        } else {
            float3 drive = ChainFrames[base + 1].w *
                ApplyBoneDisplacement(b, peak * saturate(lengthSoFar / totalLength), position);
            float3 slope = (drive - previousDrive) / segmentLength;
            slope -= axis * dot(axis, slope);
            slope *= min(1.0, 0.7 / max(1e-12, length(slope)));
            float3 direction = normalize(axis + slope);
            rotations[s] = normalize(float4(cross(axis, direction), 1.0 + dot(axis, direction)));
            posed[s + 1] = posed[s] + direction * segmentLength;
            previousDrive = drive;
        }
    }
    // q and -q describe the same pose. Align adjacent segments before blending.
    for (uint joint = 1; joint < count; ++joint) {
        if (dot(rotations[joint - 1], rotations[joint]) < 0)
            rotations[joint] = -rotations[joint];
    }
    float4 startRotation = rotations[selected];
    float4 endRotation = startRotation;
    if (selected > 0) startRotation = normalize(startRotation + rotations[selected - 1]);
    if (selected + 1 < count) endRotation = normalize(endRotation + rotations[selected + 1]);
    float4 rotation = normalize(lerp(startRotation, endRotation, fraction));
    float3 center = lerp(posed[selected], posed[selected + 1], fraction);
    float transition = ChainFrames[base + 2].w;
    float rootBlend = transition > 0 ? smoothstep(0.0, transition, selectedArc) : 1.0;
    return (center + RotateMorphVector(radial, rotation) - position) * saturate(weight / peak) * rootBlend;
}
"""


def chain_motion_dispatch(plugin, fallback):
    if not plugin.shader_chain_motion_call:
        return fallback
    return (
        "if (HasChainNodeState(b) && ChainSegmentCount(b, NUM_BONES) > 0) { "
        + plugin.shader_chain_motion_call + " } else { " + fallback + " }"
    )
