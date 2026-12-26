"""Procedural 'bodybuilder' morph: per-vertex displacement fields for muscle hypertrophy.

The result is stored per vertex (Part.delta, Part.delta_normals) and blended on the GPU with a
single uniform (muscularity), so the slider costs nothing at runtime.

Model (all lengths relative to the model height H so it works for a cat or a horse too):

1. Own growth of each muscle: outward along the vertex normal, with magnitude
     f_muscle * GAIN * T * profile(s) * facing
   - T: mean thickness of the muscle = 2 * volume / area (≈ radius for a fusiform muscle,
     thickness for a flat one).
   - profile(s): belly-shaped taper along the muscle's principal axis, 0 at the tendons.
   - facing: ~0 on the face that looks at the nearest bone (attachments stay put), 1 outside.
   - f_muscle: per-muscle factor (deltoids, arms, quads, traps grow most; eye, larynx,
     pelvic floor, heart muscles don't grow).
2. Layering: muscles are processed deep→superficial (by distance to bone). Each vertex is also
   carried by the total displacement of the nearby deeper tissue, then the carry is diffused
   over the whole muscle so a superficial muscle moves as a whole when the one below swells.
3. Skin, fascia, vessels and nerves near muscles follow the muscles (carry), and the skin is
   additionally pulled toward the muscles (less subcutaneous fat).
4. Displaced normals are recomputed, so the lighting of the morphed surface is correct.
"""
from __future__ import annotations

import re
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from common import Part, vertex_normals

GAIN = 1.15  # growth at muscularity 1, in units of mean muscle thickness
FAT_REDUCTION = 0.55  # fraction of the skin→muscle gap removed at muscularity 1

# (regex on lower-case name with '-'/'_' as spaces, factor). First match wins.
FACTORS: list[tuple[str, float]] = [
    # no growth: non-skeletal muscle or tiny/specialised muscles
    (r"papillary|cardiac|myocard|trabecul", 0.0),
    (r"(superior|inferior|medial|lateral) rectus$|rectus (superior|inferior|medialis|lateralis)", 0.0),
    (r"^(left |right )?(superior|inferior) oblique$|obliquus (superior|inferior) bulbi|levator palpebr|tarsal|ciliary|orbital", 0.0),
    (r"vocal|arytenoid|cricothyr|thyroarytenoid|laryn|pharyn|constrictor|palat|uvul|salpingo|stylopharyn", 0.0),
    (r"gloss|lingual|tongue|stapedius|tensor tympani|auricul", 0.0),
    (r"levator ani|coccygeus|iliococcyg|pubococcyg|puborectal|sphincter|perine|bulbospong|ischiocav|cremaster|urethr|detrusor", 0.0),
    (r"diaphragm", 0.0),
    (r"intercostal|subcostal|transversus thoracis|levatores costarum|levator costae", 0.1),
    (r"orbicularis|zygomatic|buccinat|mentalis|nasalis|risorius|depressor|levator labii|levator anguli|procerus|frontal|occipitofront|corrugator|platysma|epicranius", 0.1),
    (r"rotator|multifid|intertransvers|interspin|obliquus capitis|rectus capitis|longus colli|longus capitis", 0.2),
    (r"interosse|lumbrical|of (left |right )?(hand|foot)|hallucis brevis|pollicis brevis|digiti minimi|quadratus plantae|adductor pollicis|abductor hallucis|opponens|palmaris brevis|digitorum brevis", 0.15),
    (r"psoas|iliacus|iliopsoas|quadratus lumborum|transversus abdominis|internal oblique|obliquus internus", 0.05),
    (r"masseter|temporal|pterygoid|digastric|mylohyoid|geniohyoid|stylohyoid|omohyoid|sternohyoid|thyrohyoid|sternothyroid", 0.25),
    # the show muscles
    (r"delt", 1.35),
    (r"trapez", 1.3),
    (r"pectoralis major|pectoral", 1.1),
    (r"latissim", 1.25),
    (r"biceps brachii|biceps$|^biceps", 1.45),
    (r"brachialis|brachial", 1.3),
    (r"triceps|anconeus", 1.35),
    (r"brachioradialis", 1.1),
    (r"rectus femoris|vastus|quadriceps", 1.2),
    (r"gastrocnem", 1.15),
    (r"soleus", 0.9),
    (r"gluteus maximus|gluteobiceps|superficial gluteal|gluteus superficialis", 0.85),
    (r"glute", 0.6),
    (r"biceps femoris|semitend|semimembr|hamstring", 0.85),
    (r"teres major", 1.0),
    (r"infraspinat|supraspinat|teres minor|subscap", 0.6),
    (r"serratus", 0.7),
    (r"rectus abdominis", 0.3),
    (r"external oblique|obliquus externus", 0.12),
    (r"sternocleido|sternomastoid|cleidomastoid|brachiocephalic|splenius", 0.7),
    (r"iliocostal|longissim|spinalis|erector|epaxial|semispinalis", 0.6),
    (r"rhomboid|levator scapulae", 0.55),
    (r"extensor carpi|flexor carpi|extensor digitorum|flexor digitorum|pronator|supinator|palmaris|extensor pollicis|abductor pollicis longus|flexor pollicis", 0.85),
    (r"tibialis|peroneus|fibularis|extensor hallucis|flexor hallucis|plantaris|popliteus", 0.55),
    (r"adductor|gracilis|pectineus|sartorius|tensor fasciae|obturator|gemellus|piriformis|quadratus femoris", 0.5),
    (r"pectoralis minor|subclavius|coracobrachialis", 0.5),
]
DEFAULT_FACTOR = 0.45
DEBUG: dict = {}  # last skin_follow internals (dev inspection)
_FACTORS = [(re.compile(rx), f) for rx, f in FACTORS]

# systems whose structures follow the muscles (carry); others (organs, bones) stay put
FOLLOW_SYSTEMS = {"integumentary", "connective", "arterial", "venous", "nervous", "lymphatic", "fascia"}
SKIN_SYSTEMS = {"integumentary"}


def muscle_factor(name: str) -> float:
    n = re.sub(r"[-_]", " ", name.lower())
    for rx, f in _FACTORS:
        if rx.search(n):
            return f
    return DEFAULT_FACTOR


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def adjacency(n: int, idx: np.ndarray):
    tri = idx.reshape(-1, 3)
    i = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
    j = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
    a = coo_matrix((np.ones(len(i), dtype=np.float32), (i, j)), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(1)).ravel()
    return a, np.maximum(deg, 1)


def smooth_field(field: np.ndarray, idx: np.ndarray, iters: int, lam: float = 0.5) -> np.ndarray:
    if iters <= 0 or len(field) == 0:
        return field
    a, deg = adjacency(len(field), idx)
    f = field.astype(np.float64)
    for _ in range(iters):
        f = (1 - lam) * f + lam * (a @ f) / deg[:, None]
    return f.astype(np.float32)


def mesh_volume_area(pos: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    tri = idx.reshape(-1, 3)
    a, b, c = pos[tri[:, 0]].astype(np.float64), pos[tri[:, 1]].astype(np.float64), pos[tri[:, 2]].astype(np.float64)
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1).sum()
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    return vol, area


def principal_profile(pos: np.ndarray) -> np.ndarray:
    """0 at both ends of the main axis, 1 in the belly."""
    c = pos - pos.mean(0)
    if len(pos) < 8:
        return np.ones(len(pos), dtype=np.float32)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 4000)], full_matrices=False)
    s = c @ vt[0]
    lo, hi = np.percentile(s, 1), np.percentile(s, 99)
    t = np.clip((s - lo) / max(hi - lo, 1e-9), 0, 1)
    return (np.clip(np.sin(np.pi * t), 0, 1) ** 0.55).astype(np.float32)


class Segments:
    """Body segments = bones. Two points may interact (carry, collision) only if their nearest
    bones are the same or touch: stops a hanging forearm from pushing the thigh skin, etc."""

    def __init__(self, bones: list[Part], H: float):
        pts, lab = [], []
        for k, b in enumerate(bones):
            q = b.positions[::2]
            pts.append(q)
            lab.append(np.full(len(q), k, np.int32))
        self.pts = np.concatenate(pts)
        self.lab = np.concatenate(lab)
        self.tree = cKDTree(self.pts)
        n = len(bones)
        sub = self.pts[::4]
        sl = self.lab[::4]
        d, i = cKDTree(sub).query(sub, k=24, distance_upper_bound=0.012 * H, workers=-1)
        ok = np.isfinite(d)
        a = np.repeat(sl[:, None], 24, 1)[ok]
        b = sl[np.where(ok, i, 0)][ok]
        self.adj = np.zeros((n, n), bool)
        self.adj[a, b] = True
        self.adj[b, a] = True
        np.fill_diagonal(self.adj, True)

    def label(self, pts: np.ndarray) -> np.ndarray:
        return self.lab[self.tree.query(pts, workers=-1)[1]]


def nearest_compatible(tree: cKDTree, pts, qlab, vlab, adj, k: int = 8):
    """Nearest tree point whose segment is compatible with the query's. (dist, idx); inf/0 if none."""
    k = min(k, tree.n)
    d, i = tree.query(pts, k=k, workers=-1)
    if k == 1:
        d, i = d[:, None], i[:, None]
    ok = adj[qlab[:, None], vlab[i]]
    first = np.argmax(ok, axis=1)
    rows = np.arange(len(pts))
    dist = np.where(ok.any(1), d[rows, first], np.inf)
    return dist, np.where(ok.any(1), i[rows, first], 0)


def knn_carry(tree: cKDTree, values: np.ndarray, query: np.ndarray, radius: float, k: int = 8, compat=None):
    """Distance-weighted mean of `values` at tree points within radius. Returns (mean, weight).
    compat = (query_labels, tree_labels, adjacency) restricts neighbours to compatible segments."""
    if tree is None or len(query) == 0:
        return np.zeros((len(query), 3), np.float32), np.zeros(len(query), np.float32)
    k = min(k, tree.n)
    d, i = tree.query(query, k=k, distance_upper_bound=radius, workers=-1)
    if k == 1:
        d, i = d[:, None], i[:, None]
    valid = np.isfinite(d)
    i = np.where(valid, i, 0)
    if compat is not None:
        ql, tl, adj = compat
        valid &= adj[ql[:, None], tl[i]]
    w = np.where(valid, (1.0 - np.minimum(d, radius) / radius) ** 2, 0.0)
    ws = w.sum(1)
    mean = (values[i] * w[..., None]).sum(1) / np.maximum(ws, 1e-12)[:, None]
    return mean.astype(np.float32), ws.astype(np.float32)


def skin_follow(p, carry, m_tree, m_pts, m_val, rest_nrm, disp_tree, disp_pts, disp_nrm, m_grow, H, bone_tree, bone_pts, seg, m_lab):
    """Skin displacement as a smoothed scalar height along the skin normal.

    Moving a surface along its own normal by a slowly varying height cannot fold it (per-vertex
    pushes in arbitrary directions do), so the skin stays clean even at extreme muscularity.

    BodyParts3D's skin is a thick shell: an outer surface (normals out) and an inner surface
    (normals in) joined at the openings. Each vertex therefore moves along its *outward*
    direction: the normal, flipped when it points toward the nearest bone.
    """
    _, bi = bone_tree.query(p.positions, workers=-1)
    sgn = np.sign(np.einsum("ij,ij->i", p.normals, p.positions - bone_pts[bi]))
    sgn[sgn == 0] = 1
    # majority vote over mesh neighbours: the two layers only meet at the openings, so this
    # fixes outer vertices in concave spots whose normal happens to face a bone
    sgn = np.sign(smooth_field(sgn[:, None].astype(np.float32), p.indices, 12, lam=0.8)[:, 0])
    sgn[sgn == 0] = 1
    n_s = p.normals * sgn[:, None]
    s_lab = seg.label(p.positions)
    gap, gi = nearest_compatible(m_tree, p.positions, s_lab, m_lab, seg.adj)
    gap = np.minimum(gap, H)  # no compatible muscle nearby: treat as far away
    near = 1 - smoothstep(0.012 * H, 0.03 * H, gap)
    # outward motion of the muscles underneath, at least that of the nearest muscle point
    h = np.einsum("ij,ij->i", carry, n_s)
    h = np.maximum(h, np.einsum("ij,ij->i", m_val[gi], n_s) * near)
    # less subcutaneous fat: pull the skin toward the muscle surface (fat is a smooth layer)
    minimum_gap = 0.0015 * H
    pull = FAT_REDUCTION * np.clip(gap - minimum_gap, 0, None) * near
    h -= smooth_field(pull[:, None], p.indices, 25)[:, 0]
    h = smooth_field(h[:, None], p.indices, 8)[:, 0]
    # collision: keep a (reduced) fraction of the rest height above the grown muscle surface
    depth0 = np.einsum("ij,ij->i", p.positions - m_pts[gi], rest_nrm[gi])
    target = np.where(depth0 > 0, np.maximum(depth0 * (1 - FAT_REDUCTION * near), 0.2 * depth0), -1.0)
    # margin (skin triangles are coarse); also fixes spots where the source skin already lies
    # inside a muscle at rest
    target = np.where((target > 0) | (gap < 0.01 * H), np.maximum(target, 0.003 * H), target)
    h_req = np.full(len(h), -np.inf)
    for _ in range(4):
        s1 = p.positions + n_s * h[:, None]
        dist, j = nearest_compatible(disp_tree, s1, s_lab, m_lab, seg.adj)
        dist = np.minimum(dist, H)
        depth = np.einsum("ij,ij->i", s1 - disp_pts[j], disp_nrm[j])
        need = np.where((dist < 0.03 * H) & (target > 0), target - depth, 0.0) * m_grow[j]
        cos_raw = np.einsum("ij,ij->i", n_s, disp_nrm[j])
        cos = np.clip(cos_raw, 0.5, 1.0)
        req = np.where((need > 0) & (cos_raw > 0.3), h + np.clip(need / cos, 0.0, 0.01 * H), -np.inf)
        # the skin never needs to move further out than the muscle below it moved (+ the gap)
        req = np.minimum(req, np.linalg.norm(m_val[j], axis=1) + np.maximum(target, 0))
        h_req = np.minimum(np.maximum(h_req, req), 0.03 * H)
        h = np.maximum(h, h_req)
    DEBUG[p.name] = dict(h_req=h_req.copy(), target=target, gap=gap, gi=gi, s_lab=s_lab, n_s=n_s, h_pre=h.copy())
    # obstacle-style smoothing: as smooth as possible while staying above the requirement
    for _ in range(40):
        h = smooth_field(h[:, None], p.indices, 1)[:, 0]
        h = np.maximum(h, h_req)
    # push along a smoothed normal field: offsetting along raw normals folds concave areas
    direction = smooth_field(n_s, p.indices, 15)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    d = untangle(p.positions, p.indices, (direction * h[:, None]).astype(np.float32))
    # the inner surface follows the outer one: interpolated outer displacement, kept slightly
    # deeper, so the two layers move in parallel and the inner one never shows through
    outer, inner = sgn > 0, sgn < 0
    if outer.any() and inner.any():
        dist, oi = cKDTree(p.positions[outer]).query(p.positions[inner], k=4, workers=-1)
        w = 1.0 / np.maximum(dist, 1e-5) ** 2
        d_out = d[outer]
        d_in = (d_out[oi] * w[..., None]).sum(1) / w.sum(1)[:, None]
        d[inner] = d_in - direction[inner] * np.minimum(0.0006 * H, 0.4 * dist[:, 0])[:, None]
    return d


def untangle(pos: np.ndarray, idx: np.ndarray, d: np.ndarray, scales=(0.5, 1.0, 1.5), iters: int = 150) -> np.ndarray:
    """Locally relax the displacement where triangles flip (checked at several morph amounts)."""
    tri = idx.reshape(-1, 3)
    a, deg = adjacency(len(pos), idx)
    f0 = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for _ in range(iters):
        bad = np.zeros(len(tri), bool)
        for sc in scales:
            q = pos + sc * d
            f1 = np.cross(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]])
            bad |= np.einsum("ij,ij->i", f0, f1) <= 0
        if not bad.any():
            break
        v = np.zeros(len(pos), bool)
        v[tri[bad].ravel()] = True
        # grow the region by one ring so the fix blends in
        v = v | (a @ v.astype(np.float32) > 0)
        avg = (a @ d) / deg[:, None]
        d[v] = avg[v]
    return d


def compute(parts: list[Part], muscle_system: str = "muscular", verbose: bool = True) -> None:
    t0 = time.time()
    allpos = np.concatenate([p.positions for p in parts])
    H = float(np.max(allpos.max(0) - allpos.min(0)))
    bones = [p for p in parts if p.system == "skeletal"]
    muscles = [p for p in parts if p.system == muscle_system and muscle_factor(p.name) > 0]
    if not bones or not muscles:
        return
    seg = Segments(bones, H)
    bone_pts, bone_tree = seg.pts, seg.tree

    # --- 1. own growth -------------------------------------------------------------------
    T_MIN, T_MAX = 0.0012 * H, 0.024 * H
    info = []
    for p in muscles:
        f = muscle_factor(p.name)
        vol, area = mesh_volume_area(p.positions, p.indices)
        T = float(np.clip(2 * vol / max(area, 1e-12), T_MIN, T_MAX))
        dist, bi = bone_tree.query(p.positions, workers=-1)
        to_out = p.positions - bone_pts[bi]
        to_out /= np.maximum(np.linalg.norm(to_out, axis=1, keepdims=True), 1e-9)
        facing = np.einsum("ij,ij->i", p.normals, to_out)
        w_face = smoothstep(-0.25, 0.55, facing)
        g = (f * GAIN * T) * principal_profile(p.positions) * w_face
        p.delta = (p.normals * g[:, None]).astype(np.float32)
        p.info["_seg"] = seg.lab[bi]
        info.append((float(np.median(dist)), p))

    # --- 2. layering: deep → superficial -------------------------------------------------
    info.sort(key=lambda x: x[0])
    n_layers = 7
    layers = np.array_split(np.arange(len(info)), n_layers)
    R = 0.010 * H
    done_pts: list[np.ndarray] = []
    done_val: list[np.ndarray] = []
    done_lab: list[np.ndarray] = []
    for layer in layers:
        tree = cKDTree(np.concatenate(done_pts)) if done_pts else None
        vals = np.concatenate(done_val) if done_val else None
        labs = np.concatenate(done_lab) if done_lab else None
        for li in layer:
            p = info[li][1]
            carry, w = knn_carry(tree, vals, p.positions, R, compat=(p.info["_seg"], labs, seg.adj) if labs is not None else None)
            have = w > 0.05
            if have.any() and not have.all():
                # diffuse the carry over the rest of the muscle (nearest carried vertices)
                t2 = cKDTree(p.positions[have])
                kk = min(8, int(have.sum()))
                d, i = t2.query(p.positions[~have], k=kk, workers=-1)
                if kk == 1:
                    d, i = d[:, None], i[:, None]
                ww = 1.0 / np.maximum(d, 1e-5) ** 2
                c_have = carry[have]
                filled = (c_have[i] * ww[..., None]).sum(1) / ww.sum(1)[:, None]
                # fade with distance from the carried region (very long muscles)
                fade = np.exp(-(d.min(1) / (0.05 * H)) ** 2)[:, None]
                carry[~have] = filled * fade
            p.delta = smooth_field(p.delta + carry, p.indices, 6)
        for li in layer:
            p = info[li][1]
            done_pts.append(p.positions)
            done_val.append(p.delta)
            done_lab.append(p.info["_seg"])

    m_pts = np.concatenate([p.positions for _, p in info])
    m_val = np.concatenate([p.delta for _, p in info])
    m_lab = np.concatenate([p.info.pop("_seg") for _, p in info])
    m_tree = cKDTree(m_pts)

    # --- 3. followers: skin, vessels, nerves, fascia -------------------------------------
    # The main skin is the largest integumentary part; the other integumentary parts (hair,
    # breast tissue, nipples, claws, eyes...) ride on it instead of being "skin" themselves.
    integ = [p for p in parts if p.system in SKIN_SYSTEMS]
    named = [q for q in integ if re.search(r"(^|[^a-z])skin([^a-z]|$)", f"{q.name} {q.id}".lower())]
    main_skin = max(named or integ, key=lambda q: len(q.positions)) if integ else None
    riders = [p for p in integ if p is not main_skin]
    disp_tree = None
    for p in parts:
        if p.system not in FOLLOW_SYSTEMS or p in riders:
            continue
        skin = p is main_skin
        radius = (0.03 if skin else 0.012) * H
        carry, w = knn_carry(m_tree, m_val, p.positions, radius, k=12 if skin else 8, compat=(seg.label(p.positions), m_lab, seg.adj))
        conf = np.clip(w / 0.5, 0, 1)[:, None]
        d = carry * conf
        if skin:
            if disp_tree is None:
                disp_pts = m_pts + m_val
                disp_nrm = np.concatenate([vertex_normals(q.positions + q.delta, q.indices) for _, q in info])
                rest_nrm = np.concatenate([q.normals for _, q in info])
                # skin collides with every muscle except facial / tiny ones (factor <= 0.1)
                m_grow = np.concatenate([np.full(len(q.positions), float(muscle_factor(q.name) > 0.1)) for _, q in info])
                disp_tree = cKDTree(disp_pts)
            d = skin_follow(p, d, m_tree, m_pts, m_val, rest_nrm, disp_tree, disp_pts, disp_nrm, m_grow, H, bone_tree, bone_pts, seg, m_lab)
        elif not np.any(np.abs(d) > 1e-7):
            continue
        p.delta = d.astype(np.float32)

    if main_skin is not None and main_skin.delta is not None and riders:
        st = cKDTree(main_skin.positions)
        for p in riders:
            dist, i = st.query(p.positions, k=6, workers=-1)
            w = 1.0 / np.maximum(dist, 1e-5) ** 2
            d = (main_skin.delta[i] * w[..., None]).sum(1) / w.sum(1)[:, None]
            p.delta = smooth_field(d.astype(np.float32), p.indices, 3)

    # --- 4. displaced normals ------------------------------------------------------------
    n_aff = 0
    for p in parts:
        if p.delta is None:
            continue
        if not np.any(np.abs(p.delta) > 1e-7):
            p.delta = None
            continue
        n_aff += 1
        n0 = vertex_normals(p.positions, p.indices)
        n1 = vertex_normals(p.positions + p.delta, p.indices)
        nn = p.normals + (n1 - n0)
        p.delta_normals = (nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    if verbose:
        mx = max(float(np.abs(p.delta).max()) for p in parts if p.delta is not None)
        print(f"  hypertrophy: {len(muscles)} muscles, {n_aff} parts morphed, max |delta| {mx*100:.1f} cm, {time.time()-t0:.1f}s")
