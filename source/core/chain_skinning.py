"""Fixed-length chain posing and segment-based vertex binding."""

import numpy as np

from .root_rotation import quaternion_product, rotate_vectors


MAX_SEGMENTS = 8
MAX_SLOPE = 0.7


def pose_chain(rest, drives):
    edges = np.diff(rest, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    axes = edges / lengths[:, None]
    slopes = np.diff(drives, axis=0) / lengths[:, None]
    slopes -= axes * np.sum(axes * slopes, axis=1, keepdims=True)
    slopes *= np.minimum(1.0, MAX_SLOPE / np.maximum(np.linalg.norm(slopes, axis=1), 1e-12))[:, None]
    directions = axes + slopes
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    rotations = np.column_stack((np.cross(axes, directions), 1 + np.sum(axes * directions, axis=1)))
    rotations /= np.linalg.norm(rotations, axis=1)[:, None]
    posed = np.vstack((rest[0], rest[0] + np.cumsum(directions * lengths[:, None], axis=0)))
    return posed, rotations


def pose_joint_chain(rest, angles):
    """Apply each joint's rotation relative to the already rotated parent."""
    posed = np.empty_like(rest)
    posed[0] = rest[0]
    rotations = np.empty((len(angles), 4), dtype=np.float64)
    parent = np.array((0.0, 0.0, 0.0, 1.0))
    for i, (edge, angular) in enumerate(zip(np.diff(rest, axis=0), angles)):
        magnitude = np.linalg.norm(angular)
        half = magnitude * 0.5
        local = np.r_[angular * (np.sin(half) / max(magnitude, 1e-8)), np.cos(half)]
        parent = quaternion_product(parent, local)
        parent /= np.linalg.norm(parent)
        rotations[i] = parent
        posed[i + 1] = posed[i] + rotate_vectors(edge, parent)
    return posed, rotations


def bind_chain(points, rest):
    edges = np.diff(rest, axis=0)
    offset = points[:, None, :] - rest[:-1]
    t = np.clip(np.einsum("nsi,si->ns", offset, edges) / np.einsum("si,si->s", edges, edges), 0, 1)
    offsets = offset - t[..., None] * edges
    segment = np.argmin(np.einsum("nsi,nsi->ns", offsets, offsets), axis=1)
    rows = np.arange(len(points))
    return segment, t[rows, segment], offsets[rows, segment]


def deform_chain(points, binds, posed, rotations, weights):
    segment, t, offset = binds
    # Average the two segment orientations at a shared joint, then interpolate.
    alignment = np.sum(rotations[:-1] * rotations[1:], axis=1)
    signs = np.r_[1, np.cumprod(np.where(alignment < 0, -1, 1))]
    rotations = rotations * signs[:, None]
    joints = np.vstack((rotations[0], rotations[:-1] + rotations[1:], rotations[-1]))
    joints /= np.linalg.norm(joints, axis=1)[:, None]
    q = joints[segment] * (1 - t[:, None]) + joints[segment + 1] * t[:, None]
    q /= np.linalg.norm(q, axis=1)[:, None]
    center = posed[segment] * (1 - t[:, None]) + posed[segment + 1] * t[:, None]
    return (center + rotate_vectors(offset, q) - points) * weights[:, None]
