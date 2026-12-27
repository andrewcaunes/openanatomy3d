"""Shared types for the asset pipeline."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / ".cache" / "sources"
OUT = ROOT / "public" / "models"


@dataclass
class Part:
    """One selectable anatomical structure (one mesh)."""

    id: str
    name: str
    system: str
    positions: np.ndarray  # (n, 3) float32, metres, +Y up
    normals: np.ndarray  # (n, 3) float32 unit
    indices: np.ndarray  # (m,) uint32
    color: tuple[float, float, float] | None = None
    info: dict = field(default_factory=dict)  # free metadata (concept id, summary, source...)
    # Filled by the hypertrophy step (bodybuilder morph). Zero / None for unaffected parts.
    delta: np.ndarray | None = None  # (n, 3) float32 displacement at muscularity 1
    delta_normals: np.ndarray | None = None  # (n, 3) normals of the displaced surface
    delta_neg: np.ndarray | None = None  # (n, 3) displacement at muscularity -1 (default: -delta)
    uv: np.ndarray | None = None  # (n, 2) texture coordinates (top-down), for textured parts
    texture: Path | None = None  # source image of the system texture


SIDE_RE = [
    (re.compile(r"^(left|right) ", re.I), lambda m: m.group(1).lower()),
    (re.compile(r" of (left|right) ", re.I), lambda m: m.group(1).lower()),
    (re.compile(r" (left|right) ", re.I), lambda m: m.group(1).lower()),
    (re.compile(r"[_ .](L|R)$"), lambda m: {"L": "left", "R": "right"}[m.group(1)]),
]


def side_of(name: str) -> str | None:
    for rx, f in SIDE_RE:
        m = rx.search(name)
        if m:
            return f(m)
    return None


def base_name(name: str) -> str:
    """Name with laterality removed: used to group left/right pairs in the UI."""
    n = re.sub(r"^(left|right) ", "", name, flags=re.I)
    n = re.sub(r" of (left|right) ", " of ", n, flags=re.I)
    n = re.sub(r" (left|right) ", " ", n, flags=re.I)
    n = re.sub(r" (left|right)$", "", n, flags=re.I)
    n = re.sub(r" \((left|right)\)$", "", n, flags=re.I)
    n = n.strip()
    return n[:1].upper() + n[1:]


def vertex_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    tri = idx.reshape(-1, 3)
    a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-20, n / np.maximum(ln, 1e-20), np.array([0.0, 1.0, 0.0]))
    return n.astype(np.float32)


def cached(name: str, deps: list[Path], fn):
    """Disk cache for slow, deterministic pipeline stages (skin fit, Z-Anatomy import...).
    Invalidated when any dependency file (code or data) changes."""
    import hashlib
    import pickle
    h = hashlib.sha1(name.encode())
    for d in deps:
        st = Path(d).stat()
        h.update(f"{d}:{st.st_mtime_ns}:{st.st_size}".encode())
    f = ROOT / ".cache" / "build" / f"{name}-{h.hexdigest()[:12]}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    for old in f.parent.glob(f"{name}-*.pkl"):
        old.unlink()
    with open(f, "wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def code_hash(*files) -> str:
    """Content hash of source files (a stage's code)."""
    import hashlib
    h = hashlib.sha1()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def parts_hash(parts, *info_keys) -> str:
    """Content hash of the geometry (and optionally some per-part info arrays) of a part list."""
    import hashlib
    h = hashlib.sha1()
    for q in parts:
        h.update(f"{q.id}|{q.name}|{q.system}|".encode())
        h.update(np.ascontiguousarray(q.positions).tobytes())
        h.update(np.ascontiguousarray(q.indices).tobytes())
        for k in info_keys:
            if k in q.info:
                h.update(np.ascontiguousarray(q.info[k]).tobytes())
    return h.hexdigest()[:16]
