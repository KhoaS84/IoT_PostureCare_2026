from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_key(model_path: Path, manifest_dir: Path) -> str:
    try:
        return model_path.resolve().relative_to(manifest_dir.resolve()).as_posix()
    except ValueError:
        return model_path.name


def verify_model_sha256(model_path: str | Path, manifest_path: str | Path | None = None) -> tuple[bool, str]:
    p = Path(model_path).resolve()
    if not p.exists():
        return False, f"Missing model file: {p.name}"
    m_path = Path(manifest_path).resolve() if manifest_path else (p.parent / "model_hashes.json")
    actual = compute_sha256(p)
    if not m_path.exists():
        return True, actual
    data = json.loads(m_path.read_text(encoding="utf-8"))
    rel_key = _manifest_key(p, m_path.parent)
    expected = data.get(rel_key) or data.get(p.name)
    if not expected:
        return True, actual
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 integrity mismatch for {rel_key}: expected {expected[:12]}..., got {actual[:12]}...")
    return True, actual


def refresh_model_manifest(models_dir: str | Path) -> dict[str, str]:
    d = Path(models_dir).resolve()
    manifest_file = d / "model_hashes.json"
    existing = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    for ext in ("*.npz", "*.task"):
        for f in sorted(d.glob(ext)):
            if f.stat().st_size > 100:
                existing[f.name] = compute_sha256(f)
    for sub in ("weight_multiview", "weight"):
        sub_dir = d / sub
        if sub_dir.exists():
            for f in sorted(sub_dir.glob("*.joblib")):
                if f.stat().st_size > 100:
                    existing[_manifest_key(f, d)] = compute_sha256(f)
    manifest_file.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    return existing


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _b_splines_np(x: np.ndarray, grid: np.ndarray, order: int) -> np.ndarray:
    x_exp = x[:, :, None]
    bases = ((x_exp >= grid[None, :, :-1]) & (x_exp < grid[None, :, 1:])).astype(np.float32)
    for k in range(1, order + 1):
        d1 = grid[None, :, k:-1] - grid[None, :, : -(k + 1)]
        d2 = grid[None, :, k + 1 :] - grid[None, :, 1:-k]
        t1 = ((x_exp - grid[None, :, : -(k + 1)]) / d1) * bases[:, :, :-1]
        t2 = ((grid[None, :, k + 1 :] - x_exp) / d2) * bases[:, :, 1:]
        bases = t1 + t2
    return bases


class PureNumpyPostureClassifier:
    def __init__(self, npz_path: str | Path, verify_hash: bool = True) -> None:
        self.path = Path(npz_path)
        if verify_hash:
            _, self.sha256 = verify_model_sha256(self.path)
        else:
            self.sha256 = compute_sha256(self.path)

        data = np.load(str(self.path), allow_pickle=False)
        self.model_type = str(data["model_type"].item())
        self.classes = [str(c) for c in data["classes"].tolist()]
        self.mean = data["scaler_mean"].astype(np.float32)
        self.scale = np.maximum(data["scaler_scale"].astype(np.float32), 1e-6)

        if self.model_type == "KAN":
            self.order = int(data["spline_order"].item())
            self.l1 = (data["l1_grid"].astype(np.float32), data["l1_base"].astype(np.float32), data["l1_spline"].astype(np.float32))
            self.l2 = (data["l2_grid"].astype(np.float32), data["l2_base"].astype(np.float32), data["l2_spline"].astype(np.float32))
        else:
            self.weights = [data[f"w{i}"].astype(np.float32) for i in range(4)]
            self.biases = [data[f"b{i}"].astype(np.float32) for i in range(4)]

    def _kan_layer(self, x: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        grid, base_w, spline_w = params
        bs = _b_splines_np(x, grid, self.order).reshape(x.shape[0], -1)
        return (_silu(x) @ base_w.T) + (bs @ spline_w.reshape(spline_w.shape[0], -1).T)

    def predict_proba(self, feat_27: np.ndarray) -> np.ndarray:
        x = np.asarray(feat_27, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        xs = (x - self.mean) / self.scale

        if self.model_type == "KAN":
            logits = self._kan_layer(self._kan_layer(xs, self.l1), self.l2)
        else:
            h = xs
            for i in range(3):
                h = _silu(h @ self.weights[i].T + self.biases[i])
            logits = h @ self.weights[3].T + self.biases[3]

        probs = _softmax(logits)
        return probs[0] if single else probs

    def predict(self, feat_27: np.ndarray) -> tuple[str, float, np.ndarray]:
        probs = self.predict_proba(feat_27)
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), probs
