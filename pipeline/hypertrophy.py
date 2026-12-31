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
# thin sheets (lats, abs, serratus, obliques) grow at least as if they were this thick (x body
# height), at most 3x their own thickness: growth in proportion to thickness alone left them flat
GROW_FLOOR = 0.006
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
    (r"interosse|lumbrical|of (left |right )?(hand|foot)|hallucis brevis|pollicis brevis|digiti minimi|quadratus plantae|flexor accessorius|adductor pollicis|abductor hallucis|opponens|palmaris brevis|digitorum brevis", 0.15),
    # deep trunk muscles grow too, a little: organs do not move out of their way
    (r"psoas|iliacus|iliopsoas|transversus abdominis", 0.15),
    (r"internal oblique|obliquus internus", 0.25),
    (r"quadratus lumborum", 0.3),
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
    (r"rectus femoris|vastus|quadriceps", 1.1),
    (r"gastrocnem", 1.15),
    (r"soleus", 0.9),
    (r"gluteus maximus|gluteobiceps|superficial gluteal|gluteus superficialis", 0.85),
    (r"glute", 0.6),
    (r"biceps femoris|semitend|semimembr|hamstring", 0.85),
    (r"teres major", 1.0),
    (r"infraspinat|supraspinat|teres minor|subscap", 0.6),
    (r"serratus", 0.8),
    # abs thicken with training (bodybuilders' blocks stand out), less than the limbs
    (r"rectus abdominis|pyramidalis", 0.6),
    (r"external oblique|obliquus externus", 0.4),
    (r"sternocleido|sternomastoid|cleidomastoid|brachiocephalic|splenius", 0.8),
    (r"iliocostal|longissim|spinalis|erector|epaxial|semispinalis", 0.8),
    (r"rhomboid|levator scapulae", 0.55),
    (r"extensor carpi|flexor carpi|extensor digitorum|flexor digitorum|pronator|supinator|palmaris|extensor pollicis|abductor pollicis longus|flexor pollicis", 0.85),
    (r"tibialis|peroneus|fibularis|extensor hallucis|flexor hallucis|plantaris|popliteus", 0.7),
    (r"adductor|gracilis|pectineus|sartorius|tensor fasciae|obturator|gemellus|piriformis|quadratus femoris", 0.5),
    (r"pectoralis minor|subclavius|coracobrachialis", 0.5),
]
DEFAULT_FACTOR = 0.55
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


def weld_groups(p: Part) -> tuple[np.ndarray, np.ndarray]:
    """Vertices of `p` at the same position (meshes are stored with a copy of a vertex per shading
    normal): group index per vertex and group sizes."""
    _, inv, cnt = np.unique(np.round(p.positions.astype(np.float64), 6), axis=0, return_inverse=True, return_counts=True)
    return inv.ravel(), cnt


def weld_avg(field: np.ndarray, inv: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """`field` averaged over each group of coincident vertices: copies of one point move together
    (each copy pushed along its own normal opened cracks in the muscles, up to 17 mm in the pecs)."""
    acc = np.zeros((len(cnt), field.shape[1]))
    np.add.at(acc, inv, field)
    return (acc / cnt[:, None])[inv].astype(field.dtype)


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


# body regions shared by bones (by name) and the MakeHuman skin (by skinning weights)
CATS = ("torso", "head", "arm.L", "arm.R", "leg.L", "leg.R")
_ARM = re.compile(r"humerus|radius|ulna|scaphoid|lunate|triquetr|pisiform|trapezium|trapezoid|capitate|hamate|"
                  r"metacarpal|finger|thumb|sesamoid of (left|right) hand", re.I)
_LEG = re.compile(r"femur|patella|tibia|fibula|talus|calcaneus|navicular|cuboid|cuneiform|metatarsal|toe", re.I)
_HEAD = re.compile(r"frontal bone|parietal|occipital|temporal bone|sphenoid|ethmoid|maxilla|mandible|zygomatic|"
                   r"nasal bone|lacrimal|palatine|vomer|concha|tooth|teeth|incisor|canine|molar|malleus|incus|"
                   r"stapes|alar cartilage|skull|gingiva|hyoid", re.I)


def bone_category(name: str) -> int:
    side = "L" if re.search(r"\bleft\b", name, re.I) else "R"
    if _ARM.search(name):
        return CATS.index(f"arm.{side}")
    if _LEG.search(name):
        return CATS.index(f"leg.{side}")
    if _HEAD.search(name):
        return 1
    return 0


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
        self.cat = np.array([bone_category(b.name) for b in bones], np.int32)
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


SHEET_SYSTEMS = {"connective", "fascia"}


def stay_outside(p, d, m_tree, m_pts, rest_nrm, disp_tree, disp_pts, disp_nrm, m_grow, seg, m_lab, H, iters=4):
    """Connective tissue lying on a muscle (iliotibial tract, fasciae, aponeuroses, retinacula)
    stays on its surface as the muscle grows: the carried displacement is raised, along the
    grown muscle's normal, wherever the sheet would sink below the rest gap (a little less, as
    the sheet tightens), then smoothed over the sheet so it moves as one."""
    lab = seg.label(p.positions)
    dist0, j0 = nearest_compatible(m_tree, p.positions, lab, m_lab, seg.adj)
    depth0 = np.einsum("ij,ij->i", p.positions - m_pts[j0], rest_nrm[j0])
    on = (dist0 < 0.015 * H) & (depth0 > -0.001 * H)       # on (not inside) a muscle at rest
    if not on.any():
        return d
    target = np.clip(depth0, 0.0004 * H, 0.004 * H)
    d = d.astype(np.float64)
    for _ in range(iters):
        x1 = p.positions + d
        dist, j = nearest_compatible(disp_tree, x1, lab, m_lab, seg.adj)
        depth = np.einsum("ij,ij->i", x1 - disp_pts[j], disp_nrm[j])
        need = np.where(on & (dist < 0.02 * H), np.clip(target - depth, 0, 0.02 * H), 0.0) * m_grow[j]
        if not (need > 1e-6).any():
            break
        d = d + disp_nrm[j] * need[:, None]
        d = smooth_field(d, p.indices, 4).astype(np.float64)
    return d.astype(np.float32)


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


def _welded_smooth_max(req: np.ndarray, weld: np.ndarray, idx: np.ndarray, iters: int) -> np.ndarray:
    """Obstacle smoothing on the welded mesh: smooth h, keep h >= req (so no folds, no pokes)."""
    nw = int(weld.max()) + 1
    r = np.zeros(nw)
    np.maximum.at(r, weld, req)
    tw = weld[idx.reshape(-1, 3)]
    A, deg = adjacency(nw, tw.ravel())
    h = r.copy()
    for _ in range(iters):
        h = 0.5 * h + 0.5 * (A @ h) / deg
        h = np.maximum(h, r)
    return h[weld]


def collide_surface(x, nrm, weld, idx, q_pts, q_lab, x_lab, adj, gap, max_push, iters=40, interior=None, nocollide=None,
                    catw=None, q_cat=None):
    """Outward push of a skin surface x so that the internal points q stay >= gap inside it."""
    ext = np.nonzero(~interior)[0] if interior is not None else np.arange(len(x))
    tree = cKDTree(x[ext])
    d, s = tree.query(q_pts, k=1, distance_upper_bound=0.06, workers=-1)
    ok = np.isfinite(d)
    s = ext[np.where(ok, s, 0)]
    sd = np.einsum("ij,ij->i", q_pts - x[s], nrm[s])
    ok &= sd > -gap
    # genuine pokes sit along the skin normal; points beside a hole's rim (eye, mouth) do not
    dd = np.where(np.isfinite(d), d, 1.0)
    lat = np.sqrt(np.maximum(dd ** 2 - sd ** 2, 0))
    ok &= (sd >= 0.7 * dd) | (lat < 0.012) | (d < 2 * gap)
    if catw is not None:
        ok &= catw[s, q_cat] > 0.15
    elif adj is not None:
        ok &= adj[x_lab[s], q_lab]
    mp = max_push if np.isscalar(max_push) else max_push[s]
    ok &= sd < mp                  # deeper "pokes" are neighbouring body parts, not penetrations
    if nocollide is not None:
        ok &= ~nocollide[s]
    req = np.zeros(len(x))
    np.maximum.at(req, s[ok], sd[ok] + gap)
    return _welded_smooth_max(req, weld, idx, iters)


FACIAL = re.compile(r"orbicularis|frontalis|occipitalis|procerus|corrugator|nasalis|depressor|levator labii|"
                    r"levator anguli|levator nasolabialis|zygomaticus|risorius|mentalis|buccinator|temporoparietalis|"
                    r"auricular|epicranial", re.I)


def tuck(skin: Part, inner: list[Part], interior, region, gap: float, max_tuck: float = 0.02, catw=None, seg=None) -> None:
    """Where the skin is not pushed out (head, neck), pull superficial structures that poke through
    it back under the surface instead (ear and nose cartilage, facial muscles...)."""
    ext = np.nonzero(~interior)[0] if interior is not None else np.arange(len(skin.positions))
    x = skin.positions.astype(np.float64)
    n = skin.normals.astype(np.float64)
    tree = cKDTree(x[ext])
    moved = 0
    for q in inner:
        pts = q.positions.astype(np.float64)
        d, s = tree.query(pts, distance_upper_bound=0.03, workers=-1)
        ok = np.isfinite(d)
        if not ok.any():
            continue
        s = ext[np.where(ok, s, 0)]
        sd = np.einsum("ij,ij->i", pts - x[s], n[s])
        ok &= region[s] & (sd > -gap) & (sd < max_tuck) & ((sd >= 0.7 * np.where(ok, d, 1)) | (d < 2 * gap))
        if catw is not None and seg is not None:
            ok &= catw[s, seg.cat[seg.label(pts)]] > 0.1
        if not ok.any():
            continue
        disp = np.zeros_like(pts)
        disp[ok] = -n[s[ok]] * (sd[ok] + gap)[:, None]
        need = disp.copy()
        disp = smooth_field(disp.astype(np.float32), q.indices, 8)
        # keep the full correction where it was needed, then blend it in smoothly
        disp[ok] = need[ok]
        disp = smooth_field(disp.astype(np.float32), q.indices, 3)
        disp[ok] = np.where((np.einsum("ij,ij->i", disp[ok], need[ok]) < np.einsum("ij,ij->i", need[ok], need[ok]))[:, None], need[ok], disp[ok])
        q.positions = (q.positions + disp).astype(np.float32)
        q.normals = vertex_normals(q.positions, q.indices)
        moved += 1
    DEBUG["tucked"] = moved


def fixed_skin(p: Part, parts: list[Part], info, m_val, seg, H: float) -> None:
    """A skin with its own artist-made morphs (MakeHuman): only resolve collisions with the
    anatomy at rest, at muscularity +1 (grown muscles) and at -1 (shrunk muscles)."""
    weld = p.info.pop("_weld", np.arange(len(p.positions)))
    interior = p.info.pop("_interior", None)
    nocollide = p.info.pop("_nocollide", None)
    catw = p.info.pop("_catw", None)
    neckw = p.info.pop("_pushmax", np.zeros(len(p.positions)))
    gen = re.compile(r"penis|testis|scrot|clitoris|labium|eyeball|lens|cornea|sclera|iris|choroid|retina|"
                     r"tongue|tooth|teeth|gingiva|spermatic|pampiniform|vagin|vulva", re.I)
    inner_sys = {"skeletal", "arterial", "venous", "nervous", "lymphatic", "connective", "sensory", "respiratory"}
    inner = [q for _, q in info] + [q for q in parts if q.system in inner_sys and not gen.search(q.name)]
    teeth = [q for q in parts if re.search(r"tooth|teeth|incisor|canine|molar|gingiva", q.name, re.I)]
    inner += [q for q in parts if re.search(r"mammary|areola|nipple", q.name, re.I)]
    seen, inner_u = set(), []
    for q in inner:
        if id(q) not in seen:
            seen.add(id(q)), inner_u.append(q)
    q_rest = np.concatenate([q.positions for q in inner_u]).astype(np.float64)
    q_d = np.concatenate([q.delta if q.delta is not None else np.zeros_like(q.positions) for q in inner_u])
    q_lab = seg.label(q_rest)
    q_cat = seg.cat[q_lab]
    gap = 0.0015 * H
    idx = p.indices
    for state in (0, 1, -1):
        if state == 0:
            x = p.positions.astype(np.float64)
        else:
            x = p.positions + (p.delta if state > 0 else p.delta_neg)
        nrm = vertex_normals(x.astype(np.float32), idx).astype(np.float64)
        mp = (0.012 if state == 0 else 0.022) * H
        if nocollide is not None:
            # the face keeps its sculpted shape: only thin layers (facial muscles) may lift it a little
            mp = np.where(nocollide, 0.025 * neckw, mp)
        h = collide_surface(x, nrm, weld, idx, q_rest + state * q_d, q_lab, seg.label(x), seg.adj, gap, mp, interior=interior, nocollide=None, catw=catw, q_cat=q_cat)
        push = (nrm * h[:, None]).astype(np.float32)
        if state == 0:
            p.positions = (p.positions + push).astype(np.float32)
            p.normals = vertex_normals(p.positions, idx)

        elif state > 0:
            p.delta = p.delta + push
        else:
            p.delta_neg = p.delta_neg + push
        DEBUG[f"push{state}"] = h


def surface_depth(muscles: list[Part], parts: list[Part]) -> np.ndarray:
    """Median distance of each muscle to the body surface (skin, else the convex hull)."""
    from scipy.spatial import ConvexHull
    skin = [p for p in parts if p.system == "integumentary"]
    if skin:
        t = cKDTree(np.vstack([p.positions for p in skin]))
        dist = lambda x: t.query(x, workers=-1)[0]
    else:
        allp = np.vstack([p.positions for p in parts])
        eq = ConvexHull(allp[:: max(1, len(allp) // 200000)]).equations
        dist = lambda x: np.maximum(-(x @ eq[:, :3].T + eq[:, 3]).max(1), 0)
    return np.array([float(np.median(dist(p.positions[:: max(1, len(p.positions) // 400)]))) for p in muscles])


def keep_outside(muscles: list[Part], depth: np.ndarray, reach: float = 0.012, iters: int = 3,
                 cap: float = 0.006) -> None:
    """A muscle lying over another at rest stays over it after the growth: the layer order by
    bone distance misses cases (the rectus abdominis lies far from bone, yet under the external
    oblique's aponeurosis, and grew through it). Only the shallower muscle of a touching pair
    (depth: median distance to the body surface) moves: its vertices outside the deeper one's
    surface keep half their rest clearance (at most 3 mm) above the grown surface, pushed along
    the deeper surface's normal (at most `cap` in all)."""
    if not muscles:
        return
    P = np.concatenate([p.positions for p in muscles]).astype(np.float64)
    N = np.concatenate([p.normals for p in muscles]).astype(np.float64)
    lab = np.concatenate([np.full(len(p.positions), k) for k, p in enumerate(muscles)])
    off = np.cumsum([0] + [len(p.positions) for p in muscles])
    tree = cKDTree(P)
    total = [np.zeros(len(p.positions)) for p in muscles]
    for _ in range(iters):
        D = np.concatenate([p.delta for p in muscles]).astype(np.float64)
        moved = 0
        for k, p in enumerate(muscles):
            x = P[off[k]:off[k + 1]]
            d, j = tree.query(x, k=8, distance_upper_bound=reach, workers=-1)
            ok = np.isfinite(d)
            jj = np.where(ok, j, 0)
            ok &= (lab[jj] != k) & (depth[lab[jj]] > depth[k] + 0.001)     # under me
            if not ok.any():
                continue
            rel0 = x[:, None, :] - P[jj]
            s0 = (rel0 * N[jj]).sum(2)
            s1 = ((rel0 + p.delta[:, None, :] - D[jj]) * N[jj]).sum(2)
            need = np.where(ok & (s0 > 0), 0.5 * np.minimum(s0, 0.003) - s1, -1.0)
            b = need.argmax(1)
            nd = np.maximum(need[np.arange(len(x)), b], 0)
            nd = np.minimum(nd, cap - total[k])
            if not (nd > 1e-4).any():
                continue
            push = N[jj[np.arange(len(x)), b]] * nd[:, None]
            sm = smooth_field(push.astype(np.float32), p.indices, 4)
            push = np.where((nd > 1e-4)[:, None], push, sm)                  # rims follow softly
            total[k] += np.linalg.norm(push, axis=1)
            p.delta = (p.delta + push).astype(np.float32)
            moved += int((nd > 1e-4).sum())
        if not moved:
            break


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
        T = min(max(T, GROW_FLOOR * H), 3 * T)
        dist, bi = bone_tree.query(p.positions, workers=-1)
        to_out = p.positions - bone_pts[bi]
        to_out /= np.maximum(np.linalg.norm(to_out, axis=1, keepdims=True), 1e-9)
        # one push direction per point: the average of its copies' normals
        nw = weld_avg(p.normals.astype(np.float64), *weld_groups(p))
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9)
        facing = np.einsum("ij,ij->i", nw, to_out)
        w_face = smoothstep(-0.25, 0.55, facing)
        g = (f * GAIN * T) * principal_profile(p.positions) * w_face
        p.delta = (nw * g[:, None]).astype(np.float32)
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

    keep_outside([p for _, p in info], surface_depth([p for _, p in info], parts))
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
    disp_pts = m_pts + m_val
    disp_nrm = np.concatenate([vertex_normals(q.positions + q.delta, q.indices) for _, q in info])
    rest_nrm = np.concatenate([q.normals for _, q in info])
    # skin collides with every muscle except facial / tiny ones (factor <= 0.1)
    m_grow = np.concatenate([np.full(len(q.positions), float(muscle_factor(q.name) > 0.1)) for _, q in info])
    disp_tree = cKDTree(disp_pts)
    for p in parts:
        if p.system not in FOLLOW_SYSTEMS or p in riders:
            continue
        if p.info.get("fixed_morph"):
            fixed_skin(p, parts, info, m_val, seg, H)
            continue
        skin = p is main_skin
        radius = (0.03 if skin else 0.012) * H
        carry, w = knn_carry(m_tree, m_val, p.positions, radius, k=12 if skin else 8, compat=(seg.label(p.positions), m_lab, seg.adj))
        conf = np.clip(w / 0.5, 0, 1)[:, None]
        d = carry * conf
        if p.system in SHEET_SYSTEMS:
            d = stay_outside(p, d, m_tree, m_pts, rest_nrm, disp_tree, disp_pts, disp_nrm, m_grow, seg, m_lab, H)
        if skin:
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

    # copies of one vertex get one displacement (no cracks at the shading seams)
    for p in parts:
        if p.delta is not None:
            w = weld_groups(p)
            p.delta = weld_avg(p.delta, *w)
            if p.delta_neg is not None:
                p.delta_neg = weld_avg(p.delta_neg, *w)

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
