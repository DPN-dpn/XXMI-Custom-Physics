"""Root-pivot swing and dual-quaternion blending; no Blender dependencies.

Unlike blending translated or rotated positions, normalized dual quaternions
keep a one-bone vertex on its arc even at fractional weight. A constant weight
vector produces one rigid transform, including overlapping bones/accessories.
Positions, frames and drives must use the same coordinate system.
"""
import numpy as np


def quaternion_product(a, b):
    a, b = np.asarray(a), np.asarray(b)
    xyz = a[..., 3, None]*b[..., :3]+b[..., 3, None]*a[..., :3]+np.cross(a[..., :3], b[..., :3])
    w = a[..., 3]*b[..., 3]-np.sum(a[..., :3]*b[..., :3], axis=-1)
    return np.concatenate([xyz, w[..., None]], axis=-1)


def swing_transform(frame, drive):
    """frame: [root.xyz,length,forward.xyz,max_tan_angle]. No trig per vertex."""
    frame = np.asarray(frame, dtype=np.float64)
    drive = np.asarray(drive, dtype=np.float64)
    if frame.shape != (8,) or not np.isfinite(frame).all() or frame[3] <= 1e-5:
        raise ValueError('유효한 본 뿌리와 길이가 필요합니다.')
    forward = frame[4:7]
    norm = np.linalg.norm(forward)
    if norm < 1e-6 or not np.isfinite(drive).all():
        raise ValueError('본 방향 또는 변위가 유효하지 않습니다.')
    forward = forward/norm
    offset = (drive-forward*np.dot(forward, drive))/frame[3]
    slope = np.linalg.norm(offset)
    identity = np.array([0., 0., 0., 1.])
    if slope < 1e-10:
        return identity, np.zeros(4)
    offset *= min(1., max(0., frame[7])/slope)
    target = forward+offset
    target /= np.linalg.norm(target)
    real = np.r_[np.cross(forward, target), 1.+np.dot(forward, target)]
    real /= np.linalg.norm(real)
    dual = np.r_[np.cross(frame[:3], real[:3]), 0.]
    return real, dual


def blend_transforms(weights, transforms):
    weights = np.asarray(weights, dtype=np.float64)
    identity = np.array([0., 0., 0., 1.])
    rotations, translations = zip(*transforms)
    rotations, translations = np.asarray(rotations), np.asarray(translations)
    raw_real = identity+weights@(rotations-identity)
    raw_dual = weights@translations
    length = np.linalg.norm(raw_real, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError('회전 가중치가 유효한 변환을 만들지 못했습니다.')
    real, dual = raw_real/length, raw_dual/length
    dual -= real*np.sum(real*dual, axis=-1, keepdims=True)
    return real, dual


def rotate_vectors(vectors, real):
    return vectors + 2 * np.cross(
        real[..., :3], np.cross(real[..., :3], vectors) + real[..., 3, None] * vectors,
    )


def deform_positions(positions, weights, transforms):
    positions = np.asarray(positions, dtype=np.float64)
    real, dual = blend_transforms(weights, transforms)
    rotated = rotate_vectors(positions, real)
    conjugate = real*np.array([-1., -1., -1., 1.])
    translation = 2*quaternion_product(dual, conjugate)[..., :3]
    return rotated+translation
