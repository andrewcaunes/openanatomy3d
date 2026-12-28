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


NERVES = NPZ.parent / "nerves.npz"
NERVE_SOURCE = {
    "name": "Z-Anatomy (peripheral and cranial nerves), by Gauthier Kervyn and Marcin Zielinski",
    "url": "https://github.com/Z-Anatomy/Models-of-human-anatomy",
    "license": "CC BY-SA 4.0",
}


def add_nerves(parts: list[Part]) -> list[Part]:
    """Peripheral and cranial nerves, which BodyParts3D lacks, from Z-Anatomy (curves exported as
    tubes by zanatomy_nerves_export.py). Nerves are long, so instead of a per-object fit: a global
    similarity fit on all the muscles both atlases share, then the residual offsets of those
    muscles (each Z-Anatomy muscle matched onto its own counterpart), interpolated with a 2.5 cm
    Gaussian, carry every nerve point; finally kept out of bone."""
    if not (NPZ.exists() and NERVES.exists()):
        print("  (Z-Anatomy nerve export not found: peripheral nerves skipped)")
        return []
    z = np.load(NPZ)
    names = sorted({k[2:] for k in z.files if k.startswith("v|")})
    bp = {_key(p.name): p for p in parts if p.system == "muscular"}
    pairs = [(n, bp[_key(n)]) for n in names if _key(n) in bp]
    zv = {n: _to_y_up(z["v|" + n]) for n, _ in pairs}
    S = np.vstack([zv[n][::5] for n, _ in pairs])
    D = np.vstack([p.positions for _, p in pairs]).astype(np.float64)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(40):
        d, j = tree.query(s * S @ R.T + t, workers=-1)
        keep = d < np.percentile(d, 80)
        s, R, t = _similarity(S[keep], D[j[keep]])
    G = lambda v: s * v @ R.T + t
    # residual field samples: each muscle's points onto its own counterpart
    X, OFF = [], []
    for n, p in pairs:
        x = G(zv[n][::3])
        d_, j_ = cKDTree(p.positions).query(x, workers=-1)
        ok = d_ < 0.03
        X.append(x[ok])
        OFF.append(p.positions[j_[ok]] - x[ok])
    X, OFF = np.vstack(X), np.vstack(OFF)
    ftree = cKDTree(X)
    bones = [p for p in parts if p.system == "skeletal"]
    bx = np.vstack([p.positions for p in bones]).astype(np.float64)
    bn = np.vstack([p.normals for p in bones]).astype(np.float64)
    btree = cKDTree(bx)
    zn = np.load(NERVES)
    have = {p.name.lower() for p in parts}
    out, res = [], []
    for n in sorted({k[2:] for k in zn.files if k.startswith("v|")}):
        name = _body_name(n.replace("(", "").replace(")", "")).replace(" ,", ",")
        if name.lower() in have:
            continue
        w = G(_to_y_up(zn["v|" + n]))
        dk, jk = ftree.query(w, k=48, workers=-1)
        g = np.exp(-(dk / 0.025) ** 2) + 1e-12
        line = w + (OFF[jk] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
        res.append(float(np.median(dk[:, 0])))
        v, tri = _tubes(line, zn["e|" + n], nerve_radius(n))
        if len(tri) == 0:
            continue
        v = _push_out_of_bone(v, tri, btree, bx, bn, clearance=0.0008)
        pos = v.astype(np.float32)
        have.add(name.lower())
        out.append(Part(id="ZN_" + re.sub(r"\W+", "_", n), name=name, system="nervous", positions=pos,
                        normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                        info={"concepts": ["nerve"], "src": "zanat_nerves"}))
    print(f"  Z-Anatomy nerves: {len(out)} placed (median distance to a matched muscle {np.median(res)*1000:.0f} mm)")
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
