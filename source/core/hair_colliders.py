"""Automatic body/head collision sphere fitting from non-hair mod mesh vertices.

Fits up to MAX_COLLIDERS compact spheres directly to the character's non-hair
vertices around the hair chains, clamping each radius against authored hair rest
positions so the rest pose is never disturbed while preventing hair from piercing
the head, neck, shoulders, chest, and back during motion.
"""

import numpy as np

MAX_COLLIDERS = 12
REST_CLEARANCE = 0.008
MIN_RADIUS = 0.025
MAX_RADIUS = 0.22
LIVE_COL_MAGIC_INLINE = 0x434F4C31  # "COL1": appended to master Track buffer
LIVE_COL_MAGIC_BODY = 0x434F4C32    # "COL2": standalone collider-only Track buffer


def _collect_non_hair_world_points(context, props, world_chains):
    """Collect world-space coordinates of visible non-hair mesh vertices."""
    from ..bone.data import get_bone_data, get_bone_item
    from ..utils import world_vertex_positions

    hair_names = set(world_chains.keys())
    if not hair_names:
        return np.empty((0, 3), dtype=np.float64)

    # Gather registered hair vertex indices per object.
    hair_verts_by_obj = {}
    for name in hair_names:
        item = get_bone_item(props, name)
        if item is None:
            continue
        owner = getattr(item, "region_owner", item)
        for obj_name, indices in get_bone_data(owner).items():
            hair_verts_by_obj.setdefault(obj_name, set()).update(indices)

    hair_vgroup_names = {f"XXMI_{bn}" for bn in hair_names}
    chunks = []

    for obj in context.scene.objects:
        if obj.type != 'MESH' or obj.hide_viewport or obj.hide_get():
            continue
        if obj.name.startswith("XXMI_"):
            continue
        mesh = obj.data
        n_verts = len(mesh.vertices)
        if n_verts == 0:
            continue

        mask = np.ones(n_verts, dtype=bool)
        reg_idx = hair_verts_by_obj.get(obj.name)
        if reg_idx:
            valid = [i for i in reg_idx if 0 <= i < n_verts]
            if valid:
                mask[valid] = False

        # Also exclude any vertex with meaningful weight on a hair bone group.
        hair_gids = {vg.index for vg in obj.vertex_groups if vg.name in hair_vgroup_names}
        if hair_gids:
            for v in mesh.vertices:
                if not mask[v.index]:
                    continue
                for g in v.groups:
                    if g.group in hair_gids and g.weight > 0.05:
                        mask[v.index] = False
                        break

        if not np.any(mask):
            continue
        world_pts = world_vertex_positions(obj)
        chunks.append(world_pts[mask])

    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def _sample_chain_rest_points(world_chains):
    """Sample all hair rest nodes and segment midpoints for clearance clamping."""
    samples = []
    roots = []
    for _, points in world_chains.values():
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 2:
            continue
        roots.append(pts[0])
        samples.append(pts)
        samples.append(0.5 * (pts[:-1] + pts[1:]))
    if not samples:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.vstack(samples), np.asarray(roots, dtype=np.float64)


def _append_minimal_core_colliders(selected, body_pts, hair_samples, hair_roots, max_colliders):
    """Fill uncovered vertical hair spans with a slim central head/neck/spine core.

    Never guesses wide shoulders or clothing; only places a conservative inner axis
    (<= 6.5cm spine, <= 8.5cm head, strictly >= 12mm inside rest hair) when no real
    body mesh covers that height, preventing hair from curling straight through the
    character's centerline when the body is vanilla or in another mod.
    """
    if len(selected) >= max_colliders or len(hair_samples) == 0 or len(hair_roots) == 0:
        return selected

    z_top = float(hair_roots[:, 2].max())
    z_root_mean = float(hair_roots[:, 2].mean())
    z_bot = float(hair_samples[:, 2].min())
    if z_top - z_bot < 0.04:
        return selected

    # Determine character centerline (cx, cy) from real head/body points if available,
    # otherwise fall back to the standard origin centerline (0, 0) near world origin.
    if selected:
        cx = float(np.median([s[0] for s in selected]))
        cy = float(np.median([s[1] for s in selected]))
    elif len(body_pts) >= 8:
        near_head = body_pts[np.abs(body_pts[:, 2] - z_root_mean) <= 0.22]
        ref = near_head if len(near_head) >= 8 else body_pts
        cx = float(np.median(ref[:, 0]))
        cy = float(np.median(ref[:, 1]))
    else:
        mean_xy = hair_roots[:, :2].mean(axis=0)
        if abs(float(mean_xy[0])) < 0.25 and abs(float(mean_xy[1])) < 0.25:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = float(mean_xy[0]), float(mean_xy[1])

    # Place slim core nodes every ~11cm along the hair's vertical span where no real body collider exists.
    n_steps = max(2, min(6, int(round((z_top - z_bot) / 0.11)) + 1))
    z_levels = np.linspace(z_top - 0.03, z_bot + 0.03, n_steps)
    core_clearance = max(REST_CLEARANCE, 0.012)

    out = list(selected)
    for z in z_levels:
        if len(out) >= max_colliders:
            break
        # Skip heights already covered by real body mesh colliders.
        if any(abs(s[2] - float(z)) <= max(s[3] * 0.95, 0.09) for s in selected):
            continue
        center = np.array((cx, cy, float(z)), dtype=np.float64)
        min_h = float(np.min(np.linalg.norm(hair_samples - center[None, :], axis=1)))
        max_core_r = 0.085 if float(z) >= z_root_mean - 0.08 else 0.065
        safe_r = min(max_core_r, min_h - core_clearance)
        if safe_r < MIN_RADIUS:
            continue
        out.append((cx, cy, float(z), float(safe_r)))

    return out


def fit_colliders_from_points(body_pts, hair_samples, hair_roots, max_colliders=MAX_COLLIDERS):
    """Fit tight, rest-safe collision spheres (cx, cy, cz, r) to non-hair body vertices."""
    if len(hair_samples) == 0 or len(hair_roots) == 0:
        return []
    if len(body_pts) < 12:
        return _append_minimal_core_colliders([], body_pts, hair_samples, hair_roots, max_colliders)

    z_min = float(hair_samples[:, 2].min()) - 0.10
    z_max = float(hair_samples[:, 2].max()) + 0.14
    xy_center = hair_roots[:, :2].mean(axis=0)

    # Filter to core head/neck/shoulder/torso envelope around the hair chains
    # (excludes distant legs, wings, weapons, or floating props).
    horiz_dist = np.linalg.norm(body_pts[:, :2] - xy_center[None, :], axis=1)
    keep = (body_pts[:, 2] >= z_min) & (body_pts[:, 2] <= z_max) & (horiz_dist <= 0.34)
    pts = body_pts[keep]
    if len(pts) < 12:
        return _append_minimal_core_colliders([], body_pts, hair_samples, hair_roots, max_colliders)

    # Further restrict to vertices within 0.38m of at least one hair sample point.
    # Subsample if huge for instant fitting speed.
    if len(pts) > 8000:
        step = max(1, len(pts) // 8000)
        pts = pts[::step]

    d2 = np.sum((pts[:, None, :] - hair_samples[None, :, :]) ** 2, axis=2)
    near_mask = d2.min(axis=1) <= (0.38 * 0.38)
    pts = pts[near_mask]
    if len(pts) < 12:
        return _append_minimal_core_colliders([], body_pts, hair_samples, hair_roots, max_colliders)

    p_z_min = float(pts[:, 2].min())
    p_z_max = float(pts[:, 2].max())
    z_span = max(p_z_max - p_z_min, 0.08)

    # Slice into 6 vertical bands (head crown -> face/head -> neck -> upper shoulders/chest -> mid torso -> lower back).
    n_bands = 6
    edges = np.linspace(p_z_max, p_z_min, n_bands + 1)
    candidates = []

    def add_sphere(cluster_pts):
        if len(cluster_pts) < 8:
            return
        center = np.median(cluster_pts, axis=0)
        dists = np.linalg.norm(cluster_pts - center[None, :], axis=1)
        raw_r = float(np.percentile(dists, 82))
        if raw_r < MIN_RADIUS:
            return
        # Clamp strictly against all hair rest samples so rest pose is 100% undisturbed.
        hair_dists = np.linalg.norm(hair_samples - center[None, :], axis=1)
        min_h = float(hair_dists.min())
        safe_r = min(raw_r, MAX_RADIUS, min_h - REST_CLEARANCE)
        if safe_r < MIN_RADIUS:
            return
        # Score by relevance (large collider close to hair).
        score = safe_r / max(min_h, 0.04)
        candidates.append((score, (float(center[0]), float(center[1]), float(center[2]), float(safe_r))))

    x_mid = float(xy_center[0])
    for b in range(n_bands):
        hi = edges[b]
        lo = edges[b + 1]
        band = pts[(pts[:, 2] <= hi + 1e-5) & (pts[:, 2] >= lo - 1e-5)]
        if len(band) < 8:
            continue
        x_span = float(band[:, 0].max() - band[:, 0].min())
        # Upper 2 bands: head/neck single centered sphere.
        # Lower bands: if wide (shoulders/chest), split into left/center/right for tight contour.
        if b >= 2 and x_span > 0.18:
            add_sphere(band[band[:, 0] < x_mid - 0.035])
            add_sphere(band[np.abs(band[:, 0] - x_mid) <= 0.085])
            add_sphere(band[band[:, 0] > x_mid + 0.035])
        else:
            add_sphere(band)

    # Sort by relevance and deduplicate heavily overlapping spheres.
    # If the hair extends well below the lowest real body vertex (e.g. head-only mesh on a vanilla body),
    # reserve enough slots for the slim inner spine core so lower hair tips are also protected.
    uncovered_drop = max(0.0, p_z_min - float(hair_samples[:, 2].min()))
    reserve_core = min(5, int(round(uncovered_drop / 0.11)) + 1) if uncovered_drop > 0.10 else 0
    mesh_limit = max(4, max_colliders - reserve_core)

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []
    for _, sph in candidates:
        c_new = np.array(sph[:3], dtype=np.float64)
        r_new = sph[3]
        redundant = False
        for prev in selected:
            c_old = np.array(prev[:3], dtype=np.float64)
            if float(np.linalg.norm(c_new - c_old)) < min(r_new, prev[3]) * 0.45:
                redundant = True
                break
        if not redundant:
            selected.append(sph)
            if len(selected) >= mesh_limit:
                break

    return _append_minimal_core_colliders(selected, body_pts, hair_samples, hair_roots, max_colliders)


def fit_hair_colliders(context, props, world_chains, max_colliders=MAX_COLLIDERS):
    """Fit collision spheres in Blender world space from the scene's non-hair mesh vertices."""
    if not world_chains:
        return []
    body_pts = _collect_non_hair_world_points(context, props, world_chains)
    hair_samples, hair_roots = _sample_chain_rest_points(world_chains)
    return fit_colliders_from_points(body_pts, hair_samples, hair_roots, max_colliders=max_colliders)


def bind_colliders_to_buffers(colliders, world_chains, buffer_records):
    """Bind each fitted collision sphere to an antipodal vertex pair (vA, vB) in a live mod buffer.

    Works uniformly for both single-buffer mods (body + hair in one vb0) and split-buffer mods
    (hair in one vb0, body/head in separate vb0s). Any collider that cannot be cleanly bound
    to a live buffer vertex pair is omitted so HLSL falls back to its rest-pose ChainFrames sphere.

    Returns: dict[buf_idx, list[(slot_ci, vA, vB, radius_in_buf_units)]]
    """
    if not colliders or not buffer_records:
        return {}

    hair_samples, _ = _sample_chain_rest_points(world_chains) if world_chains else (np.empty((0, 3)), np.empty((0, 3)))
    prepared = []
    for rec in buffer_records:
        pts = np.asarray(rec["buf_in_world"], dtype=np.float64)
        mask = np.asarray(rec["eligible_mask"], dtype=bool)
        if len(pts) < 2 or not np.any(mask):
            continue
        elig_idx = np.flatnonzero(mask)
        prepared.append((rec["idx"], pts[elig_idx], elig_idx, float(rec.get("buf_scale", 1.0))))

    if not prepared:
        return {}

    bindings = {}
    for ci, (cx, cy, cz, radius) in enumerate(colliders[:MAX_COLLIDERS]):
        center = np.array((float(cx), float(cy), float(cz)), dtype=np.float64)
        rad = float(radius)
        search_r = rad + 0.05
        max_mid_err = max(0.05, rad * 0.65)
        max_span = rad * 2.4 + 0.08

        best = None  # (mid_err, buf_idx, vA, vB, safe_r_buf)
        for buf_idx, pts, orig_idx, buf_scale in prepared:
            dists = np.linalg.norm(pts - center[None, :], axis=1)
            local = np.flatnonzero(dists <= search_r)
            if len(local) < 2:
                continue
            if len(local) > 64:
                # Prefer surface vertices close to the sphere radius plus nearest interior points.
                order = np.argsort(np.abs(dists[local] - rad))
                local = local[order[:64]]

            sub_pts = pts[local]
            # All pairwise midpoints (K <= 64 -> <= 4096 pairs, < 0.1ms).
            mids = 0.5 * (sub_pts[:, None, :] + sub_pts[None, :, :])
            spans = np.linalg.norm(sub_pts[:, None, :] - sub_pts[None, :, :], axis=2)
            errs = np.linalg.norm(mids - center[None, None, :], axis=2)
            errs[spans > max_span] = 1e9

            flat_best = int(np.argmin(errs))
            a_i, b_i = divmod(flat_best, len(local))
            mid_err = float(errs[a_i, b_i])
            if mid_err > max_mid_err:
                continue

            midpoint = mids[a_i, b_i]
            safe_r = rad
            if len(hair_samples) > 0:
                min_h = float(np.min(np.linalg.norm(hair_samples - midpoint[None, :], axis=1)))
                safe_r = min(rad, min_h - REST_CLEARANCE)
            if safe_r < MIN_RADIUS:
                continue

            if best is None or mid_err < best[0]:
                vA = int(orig_idx[local[a_i]])
                vB = int(orig_idx[local[b_i]])
                best = (mid_err, buf_idx, vA, vB, safe_r * buf_scale)

        if best is not None:
            _, buf_idx, vA, vB, safe_r_buf = best
            bindings.setdefault(buf_idx, []).append((ci, vA, vB, float(safe_r_buf)))

    return bindings
