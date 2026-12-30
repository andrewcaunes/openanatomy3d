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


def orient_outward(p: Part) -> int:
    """Makes every closed piece of a part wind outward (positive volume): some source meshes have
    pieces with inward-facing triangles, which invert their shading, make the muscularity morph
    shrink them and fool every inside/outside test. Returns the number of pieces flipped.
    Pieces are connected components of the welded mesh; normals of flipped pieces are negated."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    tri = p.indices.reshape(-1, 3).astype(np.int64)
    if len(tri) < 4:
        return 0
    key = np.round(p.positions.astype(np.float64) / 1e-5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    t = inv[tri]
    nt, nv = len(t), int(inv.max()) + 1
    A = sp.coo_matrix((np.ones(nt * 3), (np.repeat(np.arange(nt), 3), t.ravel())), shape=(nt, nv)).tocsr()
    nc, lab = connected_components(A @ A.T, directed=False)
    x = p.positions.astype(np.float64)
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    cen = np.stack([np.bincount(lab, (a + b + c)[:, k] / 3, nc) for k in range(3)], 1) / np.bincount(lab, minlength=nc)[:, None]
    o = cen[lab]
    vol = np.einsum("ij,ij->i", a - o, np.cross(b - o, c - o))
    cv = np.bincount(lab, vol, nc)
    # only clearly closed, clearly inverted pieces (an open sheet has no meaningful volume sign)
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1)
    eu, ecount = np.unique(e, axis=0, return_counts=True)
    open_e = np.zeros(nv, bool)
    open_e[eu[ecount == 1].ravel()] = True
    open_tri = open_e[t].any(1)
    open_c = np.bincount(lab, open_tri.astype(float), nc) / np.bincount(lab, minlength=nc) > 0.05
    flip = (cv < 0) & ~open_c
    if not flip.any():
        return 0
    ft = flip[lab]
    tri[ft] = tri[ft][:, [0, 2, 1]]
    p.indices = tri.reshape(-1).astype(p.indices.dtype)
    used = np.zeros(len(x), bool)
    used[tri[ft].ravel()] = True
    p.normals = p.normals.copy()
    p.normals[used] *= -1
    return int(flip.sum())


_ORGAN_SIDE = re.compile(r"ventric|coronary|aortic|pulmonary|conus|marginal|hepatic|portal|caudate|"
                         r"pharyngeal|atri|septal|cusp|lobe", re.I)


def fix_sides(parts: list[Part]) -> list[str]:
    """Some source meshes carry the other side's name (left flexor pollicis brevis on the right
    hand, right fibular vein in the left leg): when a part named left/right lies wholly on the
    other side of the midline (the model's left is +x), the side in its name is swapped. Organ
    parts whose left/right names the organ's own halves (heart, liver) are left alone."""
    fixed = []
    for p in parts:
        m = re.search(r"\b(left|right)\b", p.name, re.I)
        if not m or _ORGAN_SIDE.search(p.name):
            continue
        x = p.positions[:, 0]
        on = (x > 0).mean() if m.group(1).lower() == "left" else (x < 0).mean()
        # (the brachia of the colliculi lie 1 cm from the midline; they were named the other way)
        thr = 0.008 if re.search(r"colliculus", p.name, re.I) else 0.015
        if on == 0 and abs(float(x.mean())) > thr:
            other = {"left": "right", "right": "left", "Left": "Right", "Right": "Left",
                     "LEFT": "RIGHT", "RIGHT": "LEFT"}[m.group(1)]
            p.name = p.name[:m.start()] + other + p.name[m.end():]
            fixed.append(p.name)
    return fixed


_CHAMBER = re.compile(r"ventric|atri|coronary|hepatic|portal|caudate|lobe|cusp", re.I)


def fix_swapped_pairs(parts: list[Part]) -> list[str]:
    """Left/right pairs whose halves cross the midline (the pharyngeal constrictors wrap round to
    the raphe), so fix_sides does not see them, but with each half lying mostly on the other
    side: the two names were swapped in the source."""
    by: dict[tuple[str, str], dict[str, list[Part]]] = {}
    for p in parts:
        m = re.search(r"\b(left|right)\b", p.name, re.I)
        if m and not _CHAMBER.search(p.name):      # (heart chambers, liver lobes: not body sides)
            key = (p.system, (p.name[:m.start()] + p.name[m.end():]).lower())
            by.setdefault(key, {}).setdefault(m.group(1).lower(), []).append(p)
    fixed = []
    for d in by.values():
        if len(d.get("left", [])) != 1 or len(d.get("right", [])) != 1:
            continue
        L, R = d["left"][0], d["right"][0]
        if float(L.positions[:, 0].mean()) < -0.006 and float(R.positions[:, 0].mean()) > 0.006:
            L.name, R.name = R.name, L.name
            fixed.append(L.name.lower().replace("right ", ""))
    return fixed


def _pieces(p: Part) -> tuple[np.ndarray, np.ndarray]:
    """Connected pieces of a part (vertices welded by position): (label per vertex, per triangle)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    x = p.positions
    t = p.indices.reshape(-1, 3)
    _, w = np.unique(np.round(x / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    w = w.ravel()
    n = int(w.max()) + 1
    e = np.concatenate([w[t[:, [0, 1]]], w[t[:, [1, 2]]]])
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    return lab[w], lab[w[t[:, 0]]]


def _cover(a: np.ndarray, b_tree, tol: float) -> float:
    return float((b_tree.query(a[:: max(1, len(a) // 500)])[0] < tol).mean())


def drop_duplicates(parts: list[Part]) -> tuple[list[Part], list[str]]:
    """The sources hold some structures twice (hyoid bone, cricoid cartilage, celiac trunk as
    'celiac artery' too, the external anal sphincter also as 'superficial perineal muscle', a
    mirrored copy of the left iliococcygeus over the native one): two parts of one system that
    cover each other (each within 1.5 mm of the other for 90 % of it) are one structure. The
    copy kept carries the name most parts in the model share (else a native id)."""
    from scipy.spatial import cKDTree
    from collections import Counter
    freq = Counter(p.name.lower() for p in parts)
    info = []
    for p in parts:
        x = p.positions.astype(np.float64)
        info.append((x.mean(0), x.max(0) - x.min(0)))
    drop: set[int] = set()
    kept: dict[int, int] = {}
    trees: dict[int, object] = {}
    by_sys: dict[str, list[int]] = {}
    for i, p in enumerate(parts):
        if p.system != "sensory":            # eye layers share their surfaces (cornea / anterior chamber)
            by_sys.setdefault(p.system, []).append(i)
    for idx in by_sys.values():
        c = np.array([info[i][0] for i in idx])
        near = cKDTree(c).query_pairs(0.008)
        for a, b in sorted(near):
            i, j = idx[a], idx[b]
            same = parts[i].name.lower() == parts[j].name.lower()
            if i in drop or j in drop or (not same and np.abs(info[i][1] - info[j][1]).max() > 0.006):
                continue
            for k in (i, j):
                if k not in trees:
                    trees[k] = cKDTree(parts[k].positions)
            if same:
                # one name twice (the atlas's two left optic nerves): the smaller copy lying inside the larger goes
                small, big = sorted((i, j), key=lambda k: float(np.prod(info[k][1] + 1e-3)))
                if _cover(parts[small].positions, trees[big], 0.003) > 0.95:   # (true copies >= 0.98; distinct pieces <= 0.86)
                    drop.add(small)
                    kept[small] = big
                continue
            if _cover(parts[i].positions, trees[j], 0.0015) > 0.9 and _cover(parts[j].positions, trees[i], 0.0015) > 0.9:
                key = lambda k: (freq[parts[k].name.lower()], not parts[k].id.endswith("M"), -k)
                d_ = min((i, j), key=key)
                drop.add(d_)
                kept[d_] = (j if d_ == i else i)
    gone = [f"{parts[i].name} ({parts[i].id} = {parts[kept[i]].name})" for i in sorted(drop)]
    return [p for i, p in enumerate(parts) if i not in drop], gone


def drop_wrong_side_pieces(parts: list[Part]) -> list[str]:
    """Pieces of a left / right part lying on the other side, over the other side's own part (the
    right sternocleidomastoid and right iliococcygeus carried copies of the left ones), are cut."""
    from scipy.spatial import cKDTree
    by = {p.name.lower(): p for p in parts}
    cut = []
    for p in parts:
        m = re.search(r"\b(left|right)\b", p.name, re.I)
        if not m or _ORGAN_SIDE.search(p.name):
            continue
        sgn = 1.0 if m.group(1).lower() == "left" else -1.0
        x = p.positions[:, 0] * sgn
        if (x < -0.01).sum() < 3:
            continue
        other = by.get((p.name[:m.start()] + ("right" if sgn > 0 else "left") + p.name[m.end():]).lower())
        if other is None:
            continue
        vlab, tlab = _pieces(p)
        tree = None
        bad = []
        for c in np.unique(vlab):
            sel = vlab == c
            if float(np.median(x[sel])) > -0.01:
                continue
            if tree is None:
                tree = cKDTree(other.positions)
            if _cover(p.positions[sel], tree, 0.002) > 0.7:
                bad.append(c)
        if bad:
            keep = ~np.isin(tlab, bad)
            p.indices = p.indices.reshape(-1, 3)[keep].ravel().astype(p.indices.dtype)
            cut.append(f"{p.name} ({int((~keep).sum())} tris)")
    return cut
