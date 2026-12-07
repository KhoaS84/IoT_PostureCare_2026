from __future__ import annotations

import math
import numpy as np

UPPER_BODY_JOINTS: tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)

MEDIAPIPE_UPPER_INDICES: tuple[int, ...] = (0, 7, 8, 11, 12, 23, 24)
UPPER_CLASSES: tuple[str, ...] = ("TUP", "TLF", "TLB", "TLL", "TLR")
UPPER_CLASS_NAMES_VI: dict[str, str] = {
    "TUP": "Ngồi thẳng chuẩn",
    "TLF": "Cúi gập về trước",
    "TLB": "Ngả sâu ra sau",
    "TLL": "Nghiêng sang trái",
    "TLR": "Nghiêng sang phải",
}


def canonicalize_and_extract_features(joints_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(joints_raw, dtype=np.float32)
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]

    anat = np.stack([pts[:, :, 0], -pts[:, :, 1], -pts[:, :, 2]], axis=-1)
    m_hip = 0.5 * (anat[:, 5, :] + anat[:, 6, :])
    m_sh = 0.5 * (anat[:, 3, :] + anat[:, 4, :])

    centered = anat - m_hip[:, None, :]
    torso_len = np.maximum(np.linalg.norm(m_sh - m_hip, axis=-1, keepdims=True), 1e-4)
    normed = centered / torso_len[:, None, :]

    lat_horiz = (0.65 * (normed[:, 5, :] - normed[:, 6, :]) + 0.35 * (normed[:, 3, :] - normed[:, 4, :])).copy()
    lat_horiz[:, 1] = 0.0
    lat_norm = np.linalg.norm(lat_horiz, axis=-1, keepdims=True)
    lat_horiz[lat_norm[:, 0] < 1e-4] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e_left = lat_horiz / np.maximum(lat_norm, 1e-4)

    e_up = np.zeros_like(e_left)
    e_up[:, 1] = 1.0
    e_fwd = np.cross(e_left, e_up)

    canonical = np.stack([
        np.einsum("njc,nc->nj", normed, e_left),
        np.einsum("njc,nc->nj", normed, e_up),
        np.einsum("njc,nc->nj", normed, e_fwd),
    ], axis=-1)

    c_nose = canonical[:, 0, :]
    c_m_ear = 0.5 * (canonical[:, 1, :] + canonical[:, 2, :])
    c_l_sh, c_r_sh = canonical[:, 3, :], canonical[:, 4, :]
    c_m_sh = 0.5 * (c_l_sh + c_r_sh)
    neck_vec = c_m_ear - c_m_sh

    biomech = np.stack([
        np.rad2deg(np.arctan2(c_m_sh[:, 2], np.maximum(c_m_sh[:, 1], 1e-4))),
        np.rad2deg(np.arctan2(c_m_sh[:, 0], np.maximum(c_m_sh[:, 1], 1e-4))),
        np.rad2deg(np.arctan2(neck_vec[:, 2], np.maximum(neck_vec[:, 1], 1e-4))),
        np.rad2deg(np.arctan2(neck_vec[:, 0], np.maximum(neck_vec[:, 1], 1e-4))),
        np.rad2deg(np.arctan2(c_l_sh[:, 1] - c_r_sh[:, 1], np.maximum(np.abs(c_l_sh[:, 0] - c_r_sh[:, 0]), 1e-3))),
        c_nose[:, 2] - c_m_sh[:, 2],
    ], axis=-1).astype(np.float32)

    feats = np.concatenate([canonical.reshape(-1, 21), biomech], axis=-1).astype(np.float32)
    return (feats[0], biomech[0]) if single else (feats, biomech)


def biomech_dict(biomech_vec: np.ndarray) -> dict[str, float]:
    v = np.asarray(biomech_vec, dtype=float).ravel()
    return {
        "torso_pitch_deg": round(float(v[0]), 1),
        "torso_roll_deg": round(float(v[1]), 1),
        "neck_pitch_deg": round(float(v[2]), 1),
        "neck_roll_deg": round(float(v[3]), 1),
        "shoulder_slope_deg": round(float(v[4]), 1),
        "head_protrusion_ratio": round(float(v[5]), 3),
        "approx_cva_deg": round(float(90.0 - v[2]), 1),
    }


def compute_yaw_estimate_deg(joints_raw: np.ndarray) -> float:
    pts = np.asarray(joints_raw, dtype=np.float32)
    return round(math.degrees(math.atan2(float(-(pts[3][2] - pts[4][2])), float(pts[3][0] - pts[4][0]))), 1)
