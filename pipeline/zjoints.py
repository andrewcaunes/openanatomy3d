"""Joint structures the BodyParts3D-based atlas lacks (ligaments, joint capsules, menisci, labra,
intervertebral discs, bursae), from Z-Anatomy (CC BY-SA 4.0), exported once with
`blender -b Startup.blend --python pipeline/zanatomy_joints_export.py -- .cache/dl/zanat/joints.npz`.

A ligament belongs to the bones it joins, so each one is carried by them: every Z-Anatomy bone is
fitted onto its BodyParts3D counterpart (global similarity, then a trimmed similarity ICP per
bone), and each vertex of a ligament moves with the transforms of the bones nearest to it,
weighted sharply by distance (within a few millimetres of the nearest). The femoral end of a
cruciate ligament follows the femur, its tibial end the tibia, the middle blends the two.
Finally the structures are kept just off the bone surface.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

import zanatomy
from common import ROOT, Part, vertex_normals

NPZ = ROOT / ".cache" / "dl" / "zanat" / "joints.npz"
SOURCE = {
    "name": "Z-Anatomy (ligaments, joint capsules, menisci, labra, intervertebral discs, bursae), "
            "by Gauthier Kervyn and Marcin Zielinski",
    "url": "https://github.com/Z-Anatomy/Models-of-human-anatomy",
    "license": "CC BY-SA 4.0",
}
# not taken: regions rather than structures, or duplicates of atlas parts under another name
SKIP = re.compile(r"^\(|frenula capsulae|cricopharyngeal", re.I)
# fibrocartilage and cartilage: a little bluer than the ligaments
CARTILAGE = re.compile(r"menisc|labrum|articular disc|intervertebral disc|interpubic disc|nucleus pulposus", re.I)
BURSA = re.compile(r"\bbursa\b", re.I)


def _name(n: str) -> str:
    """'Anterior meniscotibial ligament (Lateral meniscus).r' -> 'Right anterior meniscotibial
    ligament of lateral meniscus'."""
    m = re.match(r"(.*)\.(l|r)$", n)
    base, side = (m.group(1), m.group(2)) if m else (n, None)
    base = re.sub(r"\s*\(([^)]*)\)", lambda k: " of " + k.group(1)[:1].lower() + k.group(1)[1:], base).strip()
    base = base[:1].lower() + base[1:]
    if side is None:
        return base[:1].upper() + base[1:]
    return ("Left " if side == "l" else "Right ") + base


def _bone_transforms(parts: list[Part]):
    """(Z-Anatomy bone points in the body frame after the global similarity, per-bone similarity
    (s, R, t) onto its counterpart) for every bone both atlases share and that fits well."""
    pairs = [(v, p) for v, p, is_bone in zanatomy.anchor_pairs(parts) if is_bone]
    S = np.vstack([v[::5] for v, _ in pairs])
    D = np.vstack([p.positions for _, p in pairs]).astype(np.float64)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(40):
        d, j = tree.query(s * S @ R.T + t, workers=-1)
        keep = d < np.percentile(d, 80)
        s, R, t = zanatomy._similarity(S[keep], D[j[keep]])
    G = lambda v: s * v @ R.T + t
    out, bad = [], []
    for v, p in pairs:
        src = G(v)
        if len(src) > 5000:
            src = src[:: len(src) // 5000 + 1]
        x, res, ang = zanatomy._fit_onto(src, p.positions.astype(np.float64))
        if res > 0.004 or ang > 30:
            bad.append(p.name)
            continue
        out.append((src, zanatomy._similarity(src, x), p.name))
    return G, out, bad


def add_joints(parts: list[Part]) -> list[Part]:
    if not (NPZ.exists() and zanatomy.BONES.exists()):
        print("  (Z-Anatomy joint export not found: ligaments skipped)")
        return []
    z = np.load(NPZ)
    G, bones, bad = _bone_transforms(parts)
    print(f"  Z-Anatomy joints: {len(bones)} bones fitted ({len(bad)} left out)")
    trees = [cKDTree(src) for src, _, _ in bones]
    lo = np.array([src.min(0) for src, _, _ in bones])
    hi = np.array([src.max(0) for src, _, _ in bones])
    atlas_bones = [p for p in parts if p.system == "skeletal"]
    bx, bn = zanatomy.surface_samples(atlas_bones, spacing=0.0012)
    btree = cKDTree(bx)
    # "Interosseous membrane of right leg" is "Right interosseous membrane of leg"
    have = {zanatomy._key(p.name) for p in parts}
    out = []
    for n in sorted({k[2:] for k in z.files if k.startswith("v|")}):
        name = _name(n)
        if SKIP.search(n) or zanatomy._key(name) in have:
            continue
        v = G(zanatomy._to_y_up(z["v|" + n]))
        tri = z["t|" + n].astype(np.int64)
        # the bones near this structure, and each vertex's distance to each of them
        near = np.nonzero(np.all((hi > v.min(0) - 0.03) & (lo < v.max(0) + 0.03), 1))[0]
        if not len(near):
            near = np.array([int(np.argmin([tr.query(v.mean(0))[0] for tr in trees]))])
        dist = np.stack([trees[b].query(v, workers=-1)[0] for b in near], 1)
        w = np.exp(-(((dist - dist.min(1, keepdims=True)) / 0.004) ** 2))
        w /= w.sum(1, keepdims=True)
        x = np.zeros_like(v)
        for k, b in enumerate(near):
            s, R, t = bones[b][1]
            x += w[:, k : k + 1] * (s * v @ R.T + t)
        x = zanatomy._push_out_of_bone(x, tri.ravel(), btree, bx, bn, clearance=0.0004)
        pos = x.astype(np.float32)
        p = Part(id="ZJ_" + re.sub(r"\W+", "_", n), name=name, system="connective", positions=pos,
                 normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                 info={"concepts": ["bursa" if BURSA.search(n) else "joint"], "src": "zanat_joints"})
        if CARTILAGE.search(n):
            p.color = "#cfe0ea"
        elif BURSA.search(n):
            p.color = "#b9c9e6"
            p.info["alpha"] = 140
        out.append(p)
        have.add(zanatomy._key(name))
    print(f"  Z-Anatomy joints: {len(out)} structures placed")
    return out
