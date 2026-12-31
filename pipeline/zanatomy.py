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


# ------------------------------------------------------------------------------------------
# body muscles the BodyParts3D atlas lacks (latissimus dorsi, rectus abdominis, ...); not
# quadratus plantae: BodyParts3D has it as flexor accessorius
# ------------------------------------------------------------------------------------------
BODY_TARGET = re.compile(r"latissimus dorsi|rectus abdominis|internal abdominal oblique|transversus abdominis|"
                         r"quadratus lumborum|pyramidalis|multifidus (thoracis|lumborum)|rotatores|"
                         r"interossei muscles of foot|palpebral part of orbicularis oculi|extensor digitorum brevis|"
                         r"depressor anguli oris", re.I)
BODY_NAMES = {"Internal abdominal oblique": "internal oblique", "Transversus abdominis": "transversus abdominis",
              "Dorsal interossei muscles of foot": "dorsal interossei of foot",
              "Plantar interossei muscles of foot": "plantar interossei of foot"}


def _key(s: str) -> str:
    s = s.lower()
    side = ""
    m = re.search(r"\.(l|r)$", s)
    if m:
        side, s = ("L" if m.group(1) == "l" else "R"), s[:-2]
    m = re.search(r"\b(left|right)\b", s)
    if m:
        side = "L" if m.group(1) == "left" else "R"
    s = re.sub(r"\b(left|right)\b", "", s).replace(" muscle", "")
    s = re.sub(r"[()]", "", s)
    s = re.sub(r"(\w)s\b", r"\1", s)
    return side + ":" + re.sub(r"\s+", " ", s).strip()


def _body_name(n: str) -> str:
    m = re.match(r"(.*)\.(l|r)$", n)
    base, side = (m.group(1), m.group(2)) if m else (n, None)
    base = re.sub(r"\s+muscles?\b", "", base).strip()
    base = BODY_NAMES.get(base, base)
    base = base[:1].lower() + base[1:]
    return base if side is None else ("Left " if side == "l" else "Right ") + base


def add_body_muscles(parts: list[Part]) -> list[Part]:
    """Muscles missing from BodyParts3D, taken from Z-Anatomy. Each is placed by a local fit: a
    similarity ICP of the Z-Anatomy muscles around it onto their BodyParts3D counterparts, then the
    remaining offsets of those neighbours, smoothly interpolated (3 cm), carry it the last
    millimetres. Finally pushed out of the bones it lies on."""
    if not NPZ.exists():
        return []
    z = np.load(NPZ)
    names = sorted({k[2:] for k in z.files if k.startswith("v|")})
    bp = {_key(p.name): p for p in parts if p.system == "muscular"}
    pairs = [(n, bp[_key(n)]) for n in names if _key(n) in bp]
    zv = {n: _to_y_up(z["v|" + n]) for n, _ in pairs}
    # rough global placement (for choosing neighbours)
    S = np.vstack([zv[n][::5] for n, _ in pairs])
    D = np.vstack([p.positions for _, p in pairs]).astype(np.float64)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(40):
        d, j = tree.query(s * S @ R.T + t, workers=-1)
        keep = d < np.percentile(d, 80)
        s, R, t = _similarity(S[keep], D[j[keep]])
    G = lambda v: s * v @ R.T + t
    zg = {n: G(v) for n, v in zv.items()}
    bones = [p for p in parts if p.system == "skeletal"]
    bx = np.vstack([p.positions for p in bones]).astype(np.float64)
    bn = np.vstack([p.normals for p in bones]).astype(np.float64)
    btree = cKDTree(bx)
    have = {p.name for p in parts}
    out = []
    for n in names:
        if not BODY_TARGET.search(n) or _key(n) in bp:
            continue
        name = _body_name(n)
        if name in have:
            continue
        v0 = G(_to_y_up(z["v|" + n]))
        vt = cKDTree(v0)
        anc = [(a, p) for a, p in pairs if vt.query(zg[a][::7])[0].min() < 0.05]
        if len(anc) < 2:
            continue
        S_ = np.vstack([zg[a] for a, _ in anc])
        Ds = [p.positions.astype(np.float64) for _, p in anc]
        trees = [cKDTree(d_) for d_ in Ds]
        cuts = np.cumsum([0] + [len(zg[a]) for a, _ in anc])

        def match(X):
            J, dd = np.empty_like(X), np.empty(len(X))
            for i, tr in enumerate(trees):
                d_, j_ = tr.query(X[cuts[i]:cuts[i + 1]], workers=-1)
                J[cuts[i]:cuts[i + 1]], dd[cuts[i]:cuts[i + 1]] = Ds[i][j_], d_
            return J, dd
        ls, lR, lt = 1.0, np.eye(3), np.zeros(3)
        for _ in range(30):
            J, dd = match(ls * S_ @ lR.T + lt)
            keep = dd < np.percentile(dd, 85)
            ls, lR, lt = _similarity(S_[keep], J[keep])
        X = ls * S_ @ lR.T + lt
        J, dd = match(X)
        w = ls * v0 @ lR.T + lt
        dk, jk = cKDTree(X).query(w, k=64, workers=-1)
        g = np.exp(-(dk / 0.03) ** 2) + 1e-12
        v = w + ((J - X)[jk] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
        tri = z["t|" + n].astype(np.int64).copy()
        # winding away from the nearest bone (mirrored objects come out inverted)
        a_, b_, c_ = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        fn = np.cross(b_ - a_, c_ - a_)
        cen = (a_ + b_ + c_) / 3
        _, j = btree.query(cen, workers=-1)
        if np.einsum("ij,ij->i", fn, cen - bx[j]).sum() < 0:
            tri = tri[:, [0, 2, 1]]
        v = _push_out_of_bone(v, tri, btree, bx, bn)
        pos = v.astype(np.float32)
        out.append(Part(id="ZA_" + re.sub(r"\W+", "_", n), name=name, system="muscular", positions=pos,
                        normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                        info={"concepts": ["skeletal muscle"]}))
        print(f"  Z-Anatomy body muscle {name}: {len(anc)} neighbours, fit residual {np.median(dd)*1000:.1f} mm")
    return out


def _push_out_of_bone(v, tri, btree, bx, bn, clearance=0.0012):
    from hypertrophy import smooth_field
    _, wid, inv = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    wv = v[wid].copy()
    wtri = inv[tri].ravel().astype(np.uint32)
    for _ in range(4):
        d, j = btree.query(wv, workers=-1)
        dep = ((wv - bx[j]) * bn[j]).sum(1)
        need = np.where((dep < clearance) & (d < 0.02), clearance - dep, 0.0)
        if not need.any():
            break
        disp = bn[j] * need[:, None]
        sm = smooth_field(disp.astype(np.float32), wtri, 4).astype(np.float64)
        wv = wv + np.where(need[:, None] > 0, disp, sm)
    return wv[inv]


def surface_samples(parts: list[Part], spacing: float = 0.0015) -> tuple[np.ndarray, np.ndarray]:
    """Points spread over the triangles of `parts` (about `spacing` apart) with their face normals:
    the source bones are coarse (the fibula has 278 triangles, vertices centimetres apart along the
    shaft), so their vertices alone misjudge depth."""
    P, N = [], []
    rng = np.random.default_rng(0)
    for p in parts:
        x = p.positions.astype(np.float64)
        t = p.indices.reshape(-1, 3)
        a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
        fn = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(fn, axis=1)
        fn /= np.maximum(2 * area, 1e-20)[:, None]
        k = np.maximum(1, np.round(area / spacing ** 2 * 2).astype(int))
        tri = np.repeat(np.arange(len(t)), k)
        u, v = rng.random(len(tri)), rng.random(len(tri))
        f = u + v > 1
        u[f], v[f] = 1 - u[f], 1 - v[f]
        P.append(a[tri] + u[:, None] * (b - a)[tri] + v[:, None] * (c - a)[tri])
        N.append(fn[tri])
    return np.vstack(P), np.vstack(N)


def _line_out_of_bone(line, edges, clearance, btree, bx, bn, iters: int = 8):
    """The centre line of a nerve kept `clearance` (its radius and a margin) off bone, the push
    spread along the line: the tube keeps its round section and a smooth course (pushing the tube's
    own vertices folded it into steps where nerves hug the thin fibula)."""
    x = line.copy()
    for _ in range(iters):
        d, j = btree.query(x, workers=-1)
        dep = ((x - bx[j]) * bn[j]).sum(1)
        need = np.where((dep < clearance) & (d < 0.02), clearance - dep, 0.0)
        if not (need > 1e-4).any():
            break
        disp = bn[j] * need[:, None]
        x = x + 0.5 * disp + 0.5 * _smooth_along(disp, edges, 3)
    return x


NERVES = NPZ.parent / "nerves.npz"
NERVE_SOURCE = {
    "name": "Z-Anatomy (peripheral and cranial nerves), by Gauthier Kervyn and Marcin Zielinski",
    "url": "https://github.com/Z-Anatomy/Models-of-human-anatomy",
    "license": "CC BY-SA 4.0",
}


BONES = NPZ.parent / "bones.npz"       # zanatomy_bones_export.py
_ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
        "eleventh", "twelfth"]
_DIGIT = {"foot": dict(first="big toe", second="second toe", third="third toe", fourth="fourth toe", fifth="little toe"),
          "hand": dict(first="thumb", second="index finger", third="middle finger", fourth="ring finger",
                       fifth="little finger")}
_BONE_NAMES = {"atlas c1": "atlas", "axis c2": "axis", "manubrium of sternum": "manubrium",
               "triquetrum bone": "triquetral"}


def _bone_name(n: str) -> str:
    """Z-Anatomy bone object name -> BodyParts3D name (lower case)."""
    m = re.match(r"(.*)\.(l|r)$", n)
    base, side = (m.group(1), "left" if m.group(2) == "l" else "right") if m else (n, "")
    base = re.sub(r"[()]", "", base).lower().strip()
    m = re.match(r"(proximal|middle|distal) phalanx of (\w+) finger of (foot|hand)$", base)
    if m and side:
        return f"{m.group(1)} phalanx of {side} {_DIGIT[m.group(3)][m.group(2)]}"
    m = re.match(r"vertebra ([ctl])(\d+)$", base)
    if m:
        return f"{_ORD[int(m.group(2)) - 1]} {dict(c='cervical', t='thoracic', l='lumbar')[m.group(1)]} vertebra"
    if base == "navicular bone" and side:
        return f"navicular bone of {side} foot"
    base = _BONE_NAMES.get(base, base)
    if re.fullmatch(r"(scaphoid|lunate|pisiform|trapezium|trapezoid|capitate|hamate) bone", base):
        base = base[:-5]
    return f"{side} {base}".strip()


def _floating(x, ttree, tx, reach: float = 0.06, step: float = 0.002, hit: float = 0.0025):
    """Points of a nerve's centre line outside the body's tissue: a ray from each point, away from
    the nearest structure, meets nothing within `reach` (a deep nerve between two
    muscles meets the other one). Returns that mask and the distance to the nearest tissue."""
    d, j = ttree.query(x, workers=-1)
    u = (x - tx[j]) / np.maximum(d, 1e-9)[:, None]
    blocked = np.zeros(len(x), bool)
    for s in np.arange(step, reach, step):
        blocked |= ttree.query(x + u * s, workers=-1)[0] < hit
    return ~blocked, d, j


def _line_onto_tissue(line, edges, gap, ttree, tx, iters: int = 16):
    """Stretches of a nerve left floating in the air by the warp (the Z-Anatomy thigh is bulkier
    than the BodyParts3D one: the posterior femoral cutaneous nerve ended 3 cm off the hamstrings)
    laid back on the structure under them, `gap` off it, the move spread along the line."""
    x = line.copy()
    for _ in range(iters):
        fl, d, j = _floating(x, ttree, tx)
        need = np.where(fl & (d > gap + 1e-4), d - gap, 0.0)
        if not (need > 5e-4).any():
            break
        disp = (tx[j] - x) / np.maximum(d, 1e-9)[:, None] * need[:, None]
        x = x + 0.5 * disp + 0.5 * _smooth_along(disp, edges, 3)
    return x


def _smooth_along(disp: np.ndarray, edges: np.ndarray, iters: int = 12) -> np.ndarray:
    """Displacements averaged along a polyline graph: the curve keeps its own shape (no zigzag where
    neighbouring anchors disagree by a few millimetres)."""
    if len(edges) == 0:
        return disp
    e = np.asarray(edges, np.int64)
    deg = np.bincount(e.ravel(), minlength=len(disp)).astype(np.float64)[:, None]
    for _ in range(iters):
        acc = np.zeros_like(disp)
        np.add.at(acc, e[:, 0], disp[e[:, 1]])
        np.add.at(acc, e[:, 1], disp[e[:, 0]])
        disp = np.where(deg > 0, 0.5 * disp + 0.5 * acc / np.maximum(deg, 1), disp)
    return disp


def anchor_pairs(parts: list[Part]) -> list[tuple[np.ndarray, Part, bool]]:
    """(Z-Anatomy points y-up, BodyParts3D counterpart, is a bone): every muscle and bone both atlases
    share."""
    out = []
    z = np.load(NPZ)
    bp = {_key(p.name): p for p in parts if p.system == "muscular"}
    for n in sorted({k[2:] for k in z.files if k.startswith("v|")}):
        if _key(n) in bp:
            out.append((_to_y_up(z["v|" + n]), bp[_key(n)], False))
    if BONES.exists():
        b = np.load(BONES)
        bk = {p.name.lower(): p for p in parts if p.system == "skeletal"}
        bk.update({_key(p.name): p for p in parts if p.system == "skeletal"})
        for n in sorted({k[2:] for k in b.files if k.startswith("v|")}):
            q = bk.get(_bone_name(n)) or bk.get(_key(n))
            if q is not None and len(q.positions) >= 20:
                out.append((_to_y_up(b["v|" + n]), q, True))
    return out


def _fit_onto(src: np.ndarray, dst: np.ndarray, iters: int = 25):
    """Trimmed similarity ICP of src onto dst from a centroid start, matched both ways (no part of
    dst left uncovered). Returns the fitted src points, their distances to dst and the rotation angle."""
    dt = cKDTree(dst)
    ds = dst[:: max(1, len(dst) // 4000)]
    ls, lR, lt = 1.0, np.eye(3), dst.mean(0) - src.mean(0)
    for _ in range(iters):
        x = ls * src @ lR.T + lt
        d, j = dt.query(x, workers=-1)
        d2, j2 = cKDTree(x).query(ds, workers=-1)
        k1, k2 = d < np.percentile(d, 85), d2 < np.percentile(d2, 85)
        a, b = np.r_[src[k1], src[j2[k2]]], np.r_[dst[j[k1]], ds[k2]]
        ls_, lR, lt = _similarity(a, b)
        ls = float(np.clip(ls_, 0.8, 1.25))
        if ls != ls_:
            lt = b.mean(0) - ls * a.mean(0) @ lR.T
    x = ls * src @ lR.T + lt
    d, _ = dt.query(x, workers=-1)
    d2, _ = cKDTree(x).query(ds, workers=-1)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(lR) - 1) / 2, -1, 1))))
    return x, max(float(np.median(d)), float(np.median(d2))), ang


def anchor_warp(pairs: list[tuple[np.ndarray, Part, bool]]):
    """A warp from Z-Anatomy into this body, in two stages.
    1. Bones (rigid, segmented alike in both atlases): after a global similarity, each bone is fitted
       onto its own counterpart (trimmed similarity ICP from a centroid start, no reach limit: the
       two figures' proportions differ, the feet by 5-6 cm); the displacements of their points,
       interpolated (Gaussian of 3 cm relative to the nearest anchor: sparse places follow their
       nearest bone), carry any point.
    2. Muscles, in that frame: each point onto the nearest point of its own counterpart when within
       1.5 cm (whole-muscle fits are unreliable: the atlases split tendons differently), applied as a
       local correction that fades out away from muscles.
    Returns warp(points) and a short report."""
    S = np.vstack([v[::5] for v, _, _ in pairs])
    D = np.vstack([p.positions for _, p, _ in pairs]).astype(np.float64)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(40):
        d, j = tree.query(s * S @ R.T + t, workers=-1)
        keep = d < np.percentile(d, 80)
        s, R, t = _similarity(S[keep], D[j[keep]])
    G = lambda v: s * v @ R.T + t
    X, OFF, bad = [], [], []
    for v, p, is_bone in pairs:
        if not is_bone:
            continue
        src = G(v)
        if len(src) > 5000:
            src = src[:: len(src) // 5000 + 1]
        x, res, ang = _fit_onto(src, p.positions.astype(np.float64))
        if res > 0.004 or ang > 30:
            bad.append(p.name)
            continue
        X.append(src)
        OFF.append(x - src)
    nb = len(X)
    X, OFF = np.vstack(X), np.vstack(OFF)
    btree = cKDTree(X)

    def coarse(w: np.ndarray) -> np.ndarray:
        dk, jk = btree.query(w, k=48, workers=-1)
        g = np.exp(-((dk - dk[:, :1]) / 0.03) ** 2) + 1e-12
        return w + (OFF[jk] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
    MX, MOFF = [], []
    for v, p, is_bone in pairs:
        if is_bone:
            continue
        x = coarse(G(v[::3]))
        d, j = cKDTree(p.positions).query(x, workers=-1)
        ok = d < 0.015
        MX.append(x[ok])
        MOFF.append(p.positions[j[ok]] - x[ok])
    MX, MOFF = np.vstack(MX), np.vstack(MOFF)
    mtree = cKDTree(MX)

    def warp(v: np.ndarray) -> np.ndarray:
        w = coarse(G(v))
        dk, jk = mtree.query(w, k=32, workers=-1)
        g = np.exp(-(dk / 0.02) ** 2)
        return w + (MOFF[jk] * g[..., None]).sum(1) / (g.sum(1, keepdims=True) + 1.0)
    return warp, f"scale {s:.3f}, {nb} bones fitted ({len(bad)} left out), {len(MX)} muscle points"


# Z-Anatomy names for structures the atlas already has under another name
SAME_AS = {"central canal": "central canal of spinal cord"}


def add_nerves(parts: list[Part]) -> list[Part]:
    """Peripheral and cranial nerves, which BodyParts3D lacks, from Z-Anatomy (curves exported as
    tubes by zanatomy_nerves_export.py), carried by anchor_warp (the bones and muscles both atlases
    share, each fitted onto its own counterpart); finally kept out of bone."""
    if not (NPZ.exists() and NERVES.exists()):
        print("  (Z-Anatomy nerve export not found: peripheral nerves skipped)")
        return []
    warp, rep = anchor_warp(anchor_pairs(parts))
    print(f"  Z-Anatomy nerve warp: {rep}")
    bx, bn = surface_samples([p for p in parts if p.system == "skeletal"])
    btree = cKDTree(bx)
    # everything a nerve can lie on or between: organs and vessels too (the vagus on the oesophagus),
    # the brain and spinal cord (cranial nerves, cauda equina)
    tx, _ = surface_samples([p for p in parts if p.system != "integumentary"], spacing=0.002)
    ttree = cKDTree(tx)
    zn = np.load(NERVES)
    def key(name: str) -> str:
        """'Left optic nerve II' and 'Left optic nerve' are the same nerve; so are 'Central canal''
        and the atlas's 'Central canal of spinal cord'."""
        k = re.sub(r"\s+(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)$", "", name.lower().replace("'", "").strip())
        return SAME_AS.get(k, k)
    have = {key(p.name) for p in parts}
    out = []
    for n in sorted({k[2:] for k in zn.files if k.startswith("v|")}):
        name = _body_name(n.replace("(", "").replace(")", "")).replace(" ,", ",")
        if key(name) in have:
            continue
        src = _to_y_up(zn["v|" + n])
        line = src + _smooth_along(warp(src) - src, zn["e|" + n])
        line = _line_onto_tissue(line, zn["e|" + n], nerve_radius(n) + 0.0015, ttree, tx)
        line = _line_out_of_bone(line, zn["e|" + n], nerve_radius(n) + 0.0008, btree, bx, bn)
        v, tri = _tubes(line, zn["e|" + n], nerve_radius(n))
        if len(tri) == 0:
            continue
        pos = v.astype(np.float32)
        have.add(key(name))
        out.append(Part(id="ZN_" + re.sub(r"\W+", "_", n), name=name, system="nervous", positions=pos,
                        normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                        info={"concepts": ["nerve"], "src": "zanat_nerves"}))
    print(f"  Z-Anatomy nerves: {len(out)} placed")
    return out


# typical nerve radii (m), first match wins; side branches of a nerve get thinner (see _tubes)
NERVE_RADII = [
    (r"digital|cutaneous|articular|communicating|palmar branch|dorsal branch|muscular branch|"
     r"infrapatellar|genital branch|femoral branch|calcaneal", 0.0007),
    (r"sciatic", 0.0050), (r"lumbosacral trunk|sacral plexus", 0.0035),
    (r"tibial nerve|femoral nerve", 0.0030), (r"common fibular", 0.0025),
    (r"brachial plexus|trunk of brachial|cord of brachial|division of", 0.0030),
    (r"median nerve|radial nerve|ulnar nerve", 0.0022), (r"obturator|pudendal|superior gluteal|inferior gluteal", 0.0018),
    (r"musculocutaneous|axillary nerve|deep fibular|superficial fibular|plantar nerve", 0.0016),
    (r"vagus|spinal root|anterior root|posterior root|trigeminal|facial nerve|optic", 0.0015),
    (r"intercostal|subcostal|iliohypogastric|ilio-inguinal|genitofemoral|phrenic|thoracodorsal|subscapular|"
     r"suprascapular|long thoracic|dorsal scapular|accessory", 0.0011),
]


def nerve_radius(name: str) -> float:
    for rx, r in NERVE_RADII:
        if re.search(rx, name, re.I):
            return r
    return 0.0009


def _tubes(line: np.ndarray, edges: np.ndarray, radius: float, sides: int = 8):
    """Tubes around the chains of a polyline (parallel-transported frames, capped ends). The
    longest chain gets `radius`; shorter chains (branches) taper with their length."""
    import scipy.sparse as sp_
    from scipy.sparse.csgraph import connected_components
    n = len(line)
    A = sp_.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    nc, lab = connected_components(A, directed=False)
    chains = []
    for c in range(nc):
        idx = np.nonzero(lab == c)[0]
        deg = np.asarray(A[idx].sum(1)).ravel()
        start = idx[np.argmin(deg)]
        order, prev, cur = [start], -1, start
        while True:
            nb = [j for j in A[cur].indices if j != prev and j not in order[-3:]]
            if not nb:
                break
            prev, cur = cur, nb[0]
            if cur == start:
                break
            order.append(cur)
        if len(order) >= 2:
            chains.append(line[order])
    if not chains:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    lens = [np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in chains]
    Lmax = max(lens)
    V, T = [], []
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for c, L in zip(chains, lens):
        r = radius * max(0.45, min(1.0, (L / Lmax) ** 0.35))
        m = len(c)
        tan = np.gradient(c, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
        ref = np.array([0, 0, 1.0]) if abs(tan[0, 2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(tan[0], ref)
        u /= np.linalg.norm(u)
        rings = np.empty((m, sides, 3))
        for i in range(m):
            if i:
                u = u - tan[i] * (u @ tan[i])
                u /= max(np.linalg.norm(u), 1e-12)
            w_ = np.cross(tan[i], u)
            rings[i] = c[i] + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w_)
        base = sum(len(x) for x in V)
        V.append(rings.reshape(-1, 3))
        V.append(c[[0, -1]])
        k = np.arange(sides)
        for i in range(m - 1):
            a0, a1 = base + i * sides + k, base + (i + 1) * sides + k
            b0, b1 = base + i * sides + (k + 1) % sides, base + (i + 1) * sides + (k + 1) % sides
            T += [np.stack([a0, b0, a1], 1), np.stack([b0, b1, a1], 1)]
        e0, e1 = base + m * sides, base + m * sides + 1
        T.append(np.stack([np.full(sides, e0), base + (k + 1) % sides, base + k], 1))
        T.append(np.stack([np.full(sides, e1), base + (m - 1) * sides + k, base + (m - 1) * sides + (k + 1) % sides], 1))
    V = np.vstack(V)
    T = np.vstack(T)
    # outward winding check (first ring)
    a_, b_, c_ = V[T[0, 0]], V[T[0, 1]], V[T[0, 2]]
    if np.cross(b_ - a_, c_ - a_) @ ((a_ + b_ + c_) / 3 - chains[0][0]) < 0:
        T = T[:, [0, 2, 1]]
    return V, T
