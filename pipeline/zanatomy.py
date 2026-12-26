"""Head and neck muscles from Z-Anatomy (CC BY-SA 4.0), which the BodyParts3D-based atlas lacks
(masseter, temporalis, the facial expression muscles, epicranius...).

Z-Anatomy's meshes derive from BodyParts3D too, so they sit almost exactly on our skeleton: a
similarity transform fitted on the skull bones (ICP) brings them into place.

The meshes are exported once from the Z-Anatomy Blender template with
`blender -b Startup.blend --python pipeline/zanatomy_export.py -- .cache/dl/zanat/muscles.npz`
(see fetch_sources.sh).
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, Part, vertex_normals

NPZ = ROOT / ".cache" / "dl" / "zanat" / "muscles.npz"
SKULL = ["Frontal bone", "Mandible", "Occipital bone", "Left parietal bone", "Right parietal bone",
         "Left temporal bone", "Right temporal bone", "Left zygomatic bone", "Right zygomatic bone",
         "Left maxilla", "Right maxilla"]
SKIP = re.compile(r"bursa|sheath|septum|retinacul|tarsus|trochlea|^\(|layer of temporal|masseteric fascia|"
                  r"investing cervical|tendon of|intermediate tendon|trapezius|longus colli", re.I)
SOURCE = {
    "name": "Z-Anatomy (head and neck muscles), by Gauthier Kervyn and Marcin Zielinski",
    "url": "https://github.com/Z-Anatomy/Models-of-human-anatomy",
    "license": "CC BY-SA 4.0",
}


def _za_name(n: str) -> str:
    m = re.match(r"(.*)\.(l|r)$", n)
    if not m:
        return n
    base = m.group(1)
    base = re.sub(r"\s+muscle$", "", base)
    base = base.replace("Bucinator", "Buccinator")
    return ("Left " if m.group(2) == "l" else "Right ") + base[:1].lower() + base[1:]


def _to_y_up(v: np.ndarray) -> np.ndarray:
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).astype(np.float64)


def _similarity(a: np.ndarray, b: np.ndarray):
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = (U @ D @ Vt).T
    s = (S * np.diag(D)).sum() / (A ** 2).sum()
    return s, R, cb - s * R @ ca


def add_head_muscles(parts: list[Part]) -> tuple[list[Part], dict | None]:
    if not NPZ.exists():
        print("  (Z-Anatomy export not found: head muscles skipped)")
        return [], None
    z = np.load(NPZ)
    names = sorted({k[2:] for k in z.files if k.startswith("v|")})
    by = {p.name: p for p in parts}
    # skull alignment (ICP, similarity)
    src = [_to_y_up(z["v|" + n]) for n in SKULL if "v|" + n in z.files and n in by]
    dst = [by[n].positions.astype(np.float64) for n in SKULL if "v|" + n in z.files and n in by]
    if not src:
        return [], None
    S, D = np.vstack(src), np.vstack(dst)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(30):
        X = s * S @ R.T + t
        d, j = tree.query(X, workers=-1)
        keep = d < np.percentile(d, 90)
        s, R, t = _similarity(S[keep], D[j[keep]])
    d, _ = tree.query(s * S @ R.T + t, workers=-1)
    print(f"  Z-Anatomy skull fit: scale {s:.3f}, median residual {np.median(d)*1000:.1f} mm")
    # existing soft tissue, to skip what the atlas already has
    have = [p.positions for p in parts if p.system == "muscular"]
    htree = cKDTree(np.vstack(have))
    head_y = by["Mandible"].positions[:, 1].min() - 0.06 if "Mandible" in by else 1.4
    hb = [p for p in parts if p.system == "skeletal" and p.positions[:, 1].mean() > head_y - 0.1]
    bones = np.vstack([p.positions for p in hb]).astype(np.float64)
    bnrm = np.vstack([p.normals for p in hb]).astype(np.float64)
    btree = cKDTree(bones)
    out = []
    for n in names:
        if not str(z["s|" + n]).startswith("4") or SKIP.search(n):
            continue
        v = s * _to_y_up(z["v|" + n]) @ R.T + t
        if np.median(v[:, 1]) < head_y:
            continue
        dd, _ = htree.query(v, workers=-1)
        if (dd < 0.003).mean() > 0.4:
            continue  # already in the atlas
        tri = z["t|" + n].astype(np.int64).copy()
        if n.endswith(".r") or n.endswith(".l"):
            pass
        name = _za_name(n)
        if name in by:
            continue
        # orient every triangle away from the nearest bone (the source winding is inconsistent),
        # and lift the muscle 0.8 mm off the bone to avoid z-fighting
        a_, b_, c_ = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        fn = np.cross(b_ - a_, c_ - a_)
        cen = (a_ + b_ + c_) / 3
        _, j = btree.query(cen, workers=-1)
        # mirrored (left/right) objects come out with inverted winding: one decision per mesh,
        # by area-weighted majority vote, keeps the source's consistent topology
        if np.einsum("ij,ij->i", fn, cen - bones[j]).sum() < 0:
            tri = tri[:, [0, 2, 1]]
        nv = vertex_normals(v.astype(np.float32), tri.ravel()).astype(np.float64)
        v = v + 0.0004 * nv
        pos = v.astype(np.float32)
        p = Part(id="ZA_" + re.sub(r"\W+", "_", n), name=name, system="muscular", positions=pos,
                 normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                 info={"concepts": ["muscle of head"] if np.median(v[:, 1]) > head_y + 0.06 else ["muscle of neck"]})
        out.append(p)
    print(f"  Z-Anatomy: added {len(out)} head/neck muscles")
    return out, SOURCE

def lift_off_bone(parts: list[Part], muscles: list[Part], clearance: float = 0.0015) -> None:
    """No bone may show through a thin muscle sheet. For each muscle vertex, cast a ray from the
    centre of the skull through it and find the outermost bone surface on that ray; vertices less
    than `clearance` outside it (or inside it) are moved out radially. The lift is computed on the
    welded mesh and relaxed so the sheet stays smooth."""
    import trimesh
    from hypertrophy import smooth_field
    if not muscles:
        return
    skull_re = re.compile(r"frontal bone|parietal bone|temporal bone|occipital bone|zygomatic bone|maxilla|"
                          r"mandible|nasal bone|sphenoid|lacrimal|ethmoid|vomer|palatine", re.I)
    sk = [p for p in parts if p.system == "skeletal" and skull_re.search(p.name)]
    if not sk:
        return
    V = np.vstack([p.positions for p in sk]).astype(np.float64)
    off = np.cumsum([0] + [len(p.positions) for p in sk[:-1]])
    F = np.vstack([p.indices.reshape(-1, 3) + o for p, o in zip(sk, off)])
    mesh = trimesh.Trimesh(V, F, process=False)
    ray = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    lo, hi = V.min(0), V.max(0)
    c = np.array([(lo[0] + hi[0]) / 2, lo[1] + 0.62 * (hi[1] - lo[1]), lo[2] + 0.45 * (hi[2] - lo[2])])
    for m in muscles:
        v = m.positions.astype(np.float64)
        if np.median(v[:, 1]) < lo[1]:
            continue
        tri = m.indices.reshape(-1, 3).astype(np.int64)
        _, wid, inv = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        wv = v[wid]
        wtri = inv[tri].ravel().astype(np.uint32)
        d = wv - c
        r = np.linalg.norm(d, axis=1)
        dirs = d / np.maximum(r, 1e-9)[:, None]
        loc, ri, _ = ray.intersects_location(np.repeat(c[None], len(wv), 0), dirs, multiple_hits=True)
        tmax = np.zeros(len(wv))
        if len(ri):
            t = np.einsum("ij,ij->i", loc - c, dirs[ri])
            np.maximum.at(tmax, ri, t)
        need = tmax + clearance - r
        need = np.where((need > 0) & (need < 0.012), need, 0.0)
        if not need.any():
            continue
        disp = dirs * need[:, None]
        for _ in range(3):
            sm = smooth_field(disp.astype(np.float32), wtri, 6).astype(np.float64)
            keep = np.einsum("ij,ij->i", sm, dirs) < need
            disp = np.where(((need > 0) & keep)[:, None], dirs * need[:, None], sm)
        m.positions = (wv + disp)[inv].astype(np.float32)
        m.normals = vertex_normals(m.positions, m.indices)
