"""View-Invariant Upper-Body 3D Feature Extractor & Multi-View Simulation (MVS).

Shared module between offline Direction-1 LOSO training and live Raspberry Pi 5 inference.
Follows:
- BlazePose 3D World Landmarks (Bazarevsky et al., 2020)
- Body-Centric Canonical View Adaptation (Zhang et al., IEEE TPAMI 2019)
- Multi-View Simulation Augmentation (Cao et al., KeypointNet, MDPI Electronics 2025)
- ISO 11226:2000 / RULA / Craniovertebral Angle biomechanical criteria
"""

from __future__ import annotations

import math
import numpy as np

# 7 core upper-body MediaPipe Pose landmarks (order matches MediaPipe indices)
UPPER_BODY_JOINTS: tuple[str, ...] = (
    "nose",            # MP #0
    "left_ear",        # MP #7
    "right_ear",       # MP #8
    "left_shoulder",   # MP #11
    "right_shoulder",  # MP #12
    "left_hip",        # MP #23
    "right_hip",       # MP #24
)

MEDIAPIPE_UPPER_INDICES: tuple[int, ...] = (0, 7, 8, 11, 12, 23, 24)

UPPER_CLASSES: tuple[str, ...] = ("TUP", "TLF", "TLB", "TLL", "TLR")
UPPER_CLASS_NAMES_VI: dict[str, str] = {
    "TUP": "Ngồi thẳng (Chuẩn)",
    "TLF": "Cúi gập / Gù về trước",
    "TLB": "Ngả sâu ra sau",
    "TLL": "Nghiêng sang trái",
    "TLR": "Nghiêng sang phải",
}

BIOMECH_FEATURE_NAMES: tuple[str, ...] = (
    "torso_pitch_deg",
    "torso_roll_deg",
    "neck_pitch_deg",
    "neck_roll_deg",
    "shoulder_slope_deg",
    "head_protrusion_ratio",
)


def extract_raw_7_joints_from_df(df) -> np.ndarray:
    """Return array of shape (N, 7, 3) in raw MediaPipe World Coordinates (meters)."""
    cols = []
    for j in UPPER_BODY_JOINTS:
        cols.extend([f"{j}_x", f"{j}_y", f"{j}_z"])
    arr = df[cols].to_numpy(dtype=np.float32)
    return arr.reshape(-1, len(UPPER_BODY_JOINTS), 3)


def simulate_multiview_batch(
    joints_raw: np.ndarray,
    yaw_deg: np.ndarray | float,
    pitch_deg: np.ndarray | float = 0.0,
    camera_z_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply virtual camera viewpoint rotation (MVS) in MediaPipe World space.

    MediaPipe World axes:
      +x = subject left (in frontal view)
      -y = upward (gravity points along +y)
      -z = forward toward camera

    Rotating the camera by (yaw, pitch) around the vertical y-axis and lateral x-axis
    rotates the 3D skeleton in camera frame, and monocular depth noise is injected
    strictly along the virtual camera's Z axis.
    """
    pts = np.asarray(joints_raw, dtype=np.float32).copy()
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]
    n = pts.shape[0]

    yaw = np.full(n, float(yaw_deg), dtype=np.float32) if np.ndim(yaw_deg) == 0 else np.asarray(yaw_deg, dtype=np.float32)
    pitch = np.full(n, float(pitch_deg), dtype=np.float32) if np.ndim(pitch_deg) == 0 else np.asarray(pitch_deg, dtype=np.float32)

    ry = np.deg2rad(yaw)
    rx = np.deg2rad(pitch)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)

    # Rotate around vertical Y axis (yaw)
    x = pts[:, :, 0]
    y = pts[:, :, 1]
    z = pts[:, :, 2]

    x1 = cy[:, None] * x + sy[:, None] * z
    y1 = y
    z1 = -sy[:, None] * x + cy[:, None] * z

    # Rotate around camera X axis (pitch / camera elevation)
    x2 = x1
    y2 = cx[:, None] * y1 - sx[:, None] * z1
    z2 = sx[:, None] * y1 + cx[:, None] * z1

    out = np.stack([x2, y2, z2], axis=-1)

    # Optional monocular depth estimation noise along virtual camera Z axis
    if camera_z_noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng(42)
        out[:, :, 2] += rng.normal(0.0, camera_z_noise_std, size=out[:, :, 2].shape).astype(np.float32)

    return out[0] if single else out


def canonicalize_and_extract_features(joints_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw MediaPipe 7-joint 3D World Landmarks into View-Invariant 27-dim features.

    Args:
        joints_raw: shape (N, 7, 3) or (7, 3) in MediaPipe World coords (+x left, -y up, -z fwd).

    Returns:
        features: shape (N, 27) or (27,) -> [21 canonical normalized coords, 6 biomechanical features]
        biomech:  shape (N, 6) or (6,)   -> [torso_pitch, torso_roll, neck_pitch, neck_roll, shoulder_slope, head_protrusion]
    """
    pts = np.asarray(joints_raw, dtype=np.float32)
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]

    # Map to anatomical Up-Positive / Forward-Positive coordinates: (left=+x, up=-y, fwd=-z)
    anat = np.stack([pts[:, :, 0], -pts[:, :, 1], -pts[:, :, 2]], axis=-1)

    # Joint indices: 0=nose, 1=l_ear, 2=r_ear, 3=l_sh, 4=r_sh, 5=l_hip, 6=r_hip
    nose = anat[:, 0, :]
    l_ear, r_ear = anat[:, 1, :], anat[:, 2, :]
    l_sh, r_sh = anat[:, 3, :], anat[:, 4, :]
    l_hip, r_hip = anat[:, 5, :], anat[:, 6, :]

    m_hip = 0.5 * (l_hip + r_hip)
    m_sh = 0.5 * (l_sh + r_sh)

    # Center at hip midpoint and normalize scale by torso length
    centered = anat - m_hip[:, None, :]
    torso_vec = m_sh - m_hip
    torso_len = np.linalg.norm(torso_vec, axis=-1, keepdims=True)
    torso_len = np.maximum(torso_len, 1e-4)
    normed = centered / torso_len[:, None, :]

    # Construct yaw-invariant horizontal body-left axis in the horizontal (left, fwd) plane
    hip_lat = normed[:, 5, :] - normed[:, 6, :]       # L_hip - R_hip
    sh_lat = normed[:, 3, :] - normed[:, 4, :]        # L_sh - R_sh
    lat_raw = 0.65 * hip_lat + 0.35 * sh_lat
    # Project onto horizontal plane (zero out vertical 'up' component)
    lat_horiz = lat_raw.copy()
    lat_horiz[:, 1] = 0.0
    lat_norm = np.linalg.norm(lat_horiz, axis=-1, keepdims=True)
    # Fallback if horizontal projection is degenerate
    degenerate = (lat_norm[:, 0] < 1e-4)
    lat_horiz[degenerate] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    lat_norm = np.maximum(lat_norm, 1e-4)
    e_left = lat_horiz / lat_norm

    e_up = np.zeros_like(e_left)
    e_up[:, 1] = 1.0
    # Right-handed forward axis: e_fwd = e_left x e_up
    e_fwd = np.cross(e_left, e_up)

    # Project all 7 joints onto canonical basis (e_left, e_up, e_fwd)
    c_left = np.einsum("njc,nc->nj", normed, e_left)
    c_up = np.einsum("njc,nc->nj", normed, e_up)
    c_fwd = np.einsum("njc,nc->nj", normed, e_fwd)
    canonical = np.stack([c_left, c_up, c_fwd], axis=-1)  # (N, 7, 3)

    # Extract 6 ISO 11226 / RULA / CVA view-invariant biomechanical features
    c_nose = canonical[:, 0, :]
    c_m_ear = 0.5 * (canonical[:, 1, :] + canonical[:, 2, :])
    c_l_sh, c_r_sh = canonical[:, 3, :], canonical[:, 4, :]
    c_m_sh = 0.5 * (c_l_sh + c_r_sh)

    # 1. Torso pitch (+ = lean forward, - = lean backward)
    torso_pitch = np.rad2deg(np.arctan2(c_m_sh[:, 2], np.maximum(c_m_sh[:, 1], 1e-4)))
    # 2. Torso roll (+ = lean left, - = lean right)
    torso_roll = np.rad2deg(np.arctan2(c_m_sh[:, 0], np.maximum(c_m_sh[:, 1], 1e-4)))
    # 3. Neck pitch / forward head inclination (ear midpoint relative to shoulder midpoint)
    neck_vec = c_m_ear - c_m_sh
    neck_pitch = np.rad2deg(np.arctan2(neck_vec[:, 2], np.maximum(neck_vec[:, 1], 1e-4)))
    # 4. Neck lateral roll
    neck_roll = np.rad2deg(np.arctan2(neck_vec[:, 0], np.maximum(neck_vec[:, 1], 1e-4)))
    # 5. Shoulder slope (vertical difference / horizontal width)
    sh_dy = c_l_sh[:, 1] - c_r_sh[:, 1]
    sh_dx = np.maximum(np.abs(c_l_sh[:, 0] - c_r_sh[:, 0]), 1e-3)
    shoulder_slope = np.rad2deg(np.arctan2(sh_dy, sh_dx))
    # 6. Head forward protrusion ratio (normalized by torso length = 1.0)
    head_protrusion = c_nose[:, 2] - c_m_sh[:, 2]

    biomech = np.stack(
        [torso_pitch, torso_roll, neck_pitch, neck_roll, shoulder_slope, head_protrusion],
        axis=-1,
    ).astype(np.float32)

    feats = np.concatenate([canonical.reshape(-1, 21), biomech], axis=-1).astype(np.float32)
    if single:
        return feats[0], biomech[0]
    return feats, biomech


def biomech_dict(biomech_vec: np.ndarray) -> dict[str, float]:
    """Return human-readable ergonomic angle dictionary for UI/logging."""
    v = np.asarray(biomech_vec, dtype=float).ravel()
    return {
        "torso_pitch_deg": round(float(v[0]), 2),
        "torso_roll_deg": round(float(v[1]), 2),
        "neck_pitch_deg": round(float(v[2]), 2),
        "neck_roll_deg": round(float(v[3]), 2),
        "shoulder_slope_deg": round(float(v[4]), 2),
        "head_protrusion_ratio": round(float(v[5]), 3),
        # Approximate CVA (90 - neck_pitch) for clinical display
        "approx_cva_deg": round(float(90.0 - v[2]), 1),
    }


def compute_yaw_estimate_deg(joints_raw: np.ndarray) -> float:
    """Estimate horizontal camera azimuth angle relative to user's facing direction (0=frontal, +-90=side)."""
    pts = np.asarray(joints_raw, dtype=np.float32)
    l_sh, r_sh = pts[3], pts[4]
    dx = float(l_sh[0] - r_sh[0])
    dz = float(-(l_sh[2] - r_sh[2]))
    return round(math.degrees(math.atan2(dz, dx)), 1)
