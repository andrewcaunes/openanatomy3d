"""Articulation rig for the human models.

Every vertex gets (up to) two body segments and a blend weight; the viewer poses the model with
dual-quaternion skinning on the GPU from per-segment rigid transforms. Bones are rigid (weight 1
to their own segment). Soft tissue blends between the segments whose bones are nearest (muscles
stretch between their attachments). The MakeHuman skin layer uses MakeHuman's artist-painted
skinning weights, mapped onto the same segments.

Joint centres and axes are measured on the anatomy itself: sphere fits of the humeral and
femoral heads, the elbow and knee flexion axes from the distal humeral / femoral condyles, the
ankle axis through the malleoli tips, the wrist from the carpus. Ranges of motion are the usual
clinical (AAOS) values. The shoulder girdle follows the arm (scapulohumeral rhythm): the clavicle
turns about the sternoclavicular joint, and the scapula, hanging from it at the acromioclavicular
joint, glides on the thorax (see shoulder.py).
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

from common import Part
import shoulder

# "girdle" is the scapula; the clavicle is its own segment (they move relative to each other)
SEGMENTS = ["trunk",
            "clavicle.L", "girdle.L", "humerus.L", "forearm.L", "hand.L", "femur.L", "leg.L", "foot.L",
            "clavicle.R", "girdle.R", "humerus.R", "forearm.R", "hand.R", "femur.R", "leg.R", "foot.R"]
SEG = {s: i for i, s in enumerate(SEGMENTS)}
PARENT = {"trunk": None}
for _s in "LR":
    PARENT.update({f"clavicle.{_s}": "trunk", f"girdle.{_s}": f"clavicle.{_s}", f"humerus.{_s}": f"girdle.{_s}", f"forearm.{_s}": f"humerus.{_s}",
                   f"hand.{_s}": f"forearm.{_s}", f"femur.{_s}": "trunk", f"leg.{_s}": f"femur.{_s}",
                   f"foot.{_s}": f"leg.{_s}"})

PATELLA_RE = re.compile(r"\bpatella$", re.I)
PATELLA_FOLLOW = 0.5       # share of the leg's rotation the patella takes


def fixed_centres(parts, desc: dict) -> dict:
    """Centres of rotation (offsets c - x) forced for some parts, {part index: (n,3)}: the patella
    is weighted between femur and leg, and its centre is chosen so that it stays on the femoral
    trochlea and condyles through knee flexion (searched in the sagittal plane around the knee
    pivot; the gap is then 1-4 mm, the missing cartilage)."""
    from collide import _signed_distance, STEP
    from scipy.ndimage import map_coordinates
    import skinning
    from skinweights import _topk
    out = {}
    for k, p in enumerate(parts):
        s = bone_segment(p)
        if s is None or not PATELLA_RE.search(p.name):
            continue
        f = desc["segments"][s]["parent"]
        fem = [q for q in parts if bone_segment(q) == f and re.search(r"\bfemur$", q.name, re.I)]
        piv = np.asarray(desc["segments"][s]["pivot"], np.float64)
        best_c = piv
        if fem:
            fx = fem[0].positions.astype(np.float64)
            lo = np.round(fx.min(0) - 0.01, 5)
            dims = np.ceil((fx.max(0) + 0.01 - lo) / STEP).astype(int) + 1
            G = _signed_distance([(fx, fem[0].indices.reshape(-1, 3).astype(np.int64))], lo, dims)
            x = p.positions.astype(np.float64)[::2]
            W = np.zeros((len(x), len(desc["segments"])))
            W[:, s], W[:, f] = PATELLA_FOLLOW, 1 - PATELLA_FOLLOW
            sk = _topk(W)
            j = next(jj for jj in desc["joints"] if jj["seg"] == s) if all("seg" in jj for jj in desc["joints"]) else None
            jid = j["id"] if j else ("knee." + SEGMENTS[s].split(".")[1])
            poses = [skinning.segment_transforms(desc, {f"{jid}/flex": float(a)}) for a in (20, 45, 70, 95, 120, 140)]
            best = np.inf
            for dy in np.arange(-0.03, 0.0401, 0.005):
                for dz in np.arange(-0.02, 0.0601, 0.005):
                    c = piv + np.array([0, dy, dz])
                    gaps = []
                    for Rm, T in poses:
                        Rv, tv = skinning.vertex_transforms(sk, Rm, T, c[None] - x, x)
                        loc = (skinning.apply(Rv, tv, x) - T[f]) @ Rm[f]
                        gaps.append(map_coordinates(G, ((loc - lo) / STEP).T, order=1, mode="nearest").min())
                    g = np.asarray(gaps)
                    v = ((g - 0.001) ** 2).sum() + 10 * (np.minimum(g, 0) ** 2).sum()
                    if v < best:
                        best, best_c = v, c
        out[k] = (best_c[None, :] - p.positions).astype(np.float32)
    return out


FINGER = r"(thumb|index finger|middle finger|ring finger|little finger)"
BONE_RE = {
    "clavicle": r"\bclavicle$",
    "girdle": r"\bscapula$",
    "humerus": r"\bhumerus$",
    "forearm": r"\b(radius|ulna)$",
    "hand": rf"\b(scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate)$|metacarpal bone|phalanx of (left|right) {FINGER}",
    "femur": r"\bfemur$",
    "leg": r"\b(tibia|fibula|patella)$",
    "foot": r"\b(talus|calcaneus|cuboid bone)$|navicular bone of|cuneiform bone|metatarsal bone|toe$|sesamoid bone of (left|right) foot",
}
NOT_BONE = re.compile(r"cartilage|levator|subscapularis|muscle|ligament", re.I)

# MakeHuman default rig bone -> segment (bones not listed, and their descendants, are trunk)
MH_ROOTS = {"clavicle": "clavicle", "shoulder01": "girdle", "upperarm01": "humerus", "lowerarm01": "forearm", "wrist": "hand",
            "upperleg01": "femur", "lowerleg01": "leg", "foot": "foot"}

CAGE_RE = re.compile(r"\brib\b|sternum|manubrium|xiphoid|thoracic vertebra|costal cartilage", re.I)
TRUNK_ONLY = {"respiratory", "cardiac", "digestive", "urinary", "endocrine"}

SIGMA = 0.012   # m: width of the soft-tissue blend between segments


def _side(name: str) -> str | None:
    m = re.search(r"\b(left|right)\b", name, re.I)
    return None if m is None else ("L" if m.group(1).lower() == "left" else "R")


def bone_segment(p: Part) -> int | None:
    """Segment of a rigid bone part, or None if the part is not a bone."""
    if p.system != "skeletal" or NOT_BONE.search(p.name):
        return None
    s = _side(p.name)
    for seg, rx in BONE_RE.items():
        if s and re.search(rx, p.name, re.I):
            return SEG[f"{seg}.{s}"]
    return SEG["trunk"]


def mh_group_matrix(groups: list[str]) -> np.ndarray:
    """(n_groups, n_segments) 0/1 matrix mapping MakeHuman bone groups (makehuman.mh_groups)
    onto the segments; a group not named in MH_ROOTS belongs to the segment of its parent
    group (upperarm02 -> humerus...)."""
    import makehuman
    skel, _ = makehuman._skeleton()
    bones = skel["bones"]
    M = np.zeros((len(groups), len(SEGMENTS)), np.float32)
    for i, g in enumerate(groups):
        seg, x = "trunk", (g if g in bones else None)
        while x:
            base, _, side = x.partition(".")
            if base in MH_ROOTS and side in ("L", "R"):
                seg = f"{MH_ROOTS[base]}.{side}"
                break
            x = bones[x]["parent"]
        M[i, SEG[seg]] = 1.0
    return M


def mh_segment_matrix(bone_names: list[str], bones: dict) -> np.ndarray:
    """(n_bones, n_segments) 0/1 matrix mapping MakeHuman skinning bones onto the segments."""
    M = np.zeros((len(bone_names), len(SEGMENTS)), np.float32)
    for i, b in enumerate(bone_names):
        seg, x = "trunk", b
        while x:
            base, _, side = x.partition(".")
            if base in MH_ROOTS and side in ("L", "R"):
                seg = f"{MH_ROOTS[base]}.{side}"
                break
            x = bones[x]["parent"]
        M[i, SEG[seg]] = 1.0
    return M


# ------------------------------------------------------------------------------------------
# joint geometry
# ------------------------------------------------------------------------------------------
def _sphere(p: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    return c, float(np.sqrt(max(x[3] + c @ c, 0)))


def _unit(v):
    return v / np.linalg.norm(v)


def _signed(axis: np.ndarray, d: np.ndarray, t: np.ndarray) -> np.ndarray:
    """axis oriented so a positive rotation moves direction d toward t."""
    axis = _unit(axis)
    return axis if np.dot(np.cross(axis, d), t) > 0 else -axis


def _ml_axis(pts: np.ndarray) -> np.ndarray:
    """Widest horizontal direction of a bone's distal end (transcondylar axis)."""
    q = pts[:, [0, 2]] - pts[:, [0, 2]].mean(0)
    w, v = np.linalg.eigh(q.T @ q)
    a = v[:, -1]
    return _unit(np.array([a[0], 0.0, a[1]]))


# segments adjacent in the hierarchy (self, parent, children)
ADJ = np.eye(len(SEGMENTS), dtype=bool)
for _c, _p in PARENT.items():
    if _p is not None:
        ADJ[SEG[_c], SEG[_p]] = ADJ[SEG[_p], SEG[_c]] = True


def region_mask(Wskin: np.ndarray, D: np.ndarray, near: float = 0.008) -> np.ndarray:
    """Segments a tissue point may follow: those painted on its nearest skin (MakeHuman weights)
    and their parent/children, plus the segments of bones within `near`. Keeps the arm's tissue
    off the chest wall it hangs against (and thigh off thigh) while every attachment still
    follows its own bone."""
    return ((Wskin > 0.02) @ ADJ) | (D < near)


def _path(a: int, b: int) -> set[int]:
    def up(i):
        out = [i]
        while PARENT[SEGMENTS[out[-1]]] is not None:
            out.append(SEG[PARENT[SEGMENTS[out[-1]]]])
        return out
    pa, pb = up(a), up(b)
    common = next(i for i in pa if i in pb)
    return set(pa[:pa.index(common) + 1]) | set(pb[:pb.index(common) + 1])


# textbook attachments where bone proximity is ambiguous (muscles pressed between scapula and
# ribs, intercostals under the clavicle)
TEXTBOOK = [
    (r"intercostal|subcostal|transversus thoracis|levatores costarum|iliocostalis|longissimus|spinalis|multifidus|rotator|semispinalis|serratus posterior|quadratus lumborum|(external|internal) (abdominal )?oblique|obliquus capitis|rectus abdominis|transversus abdominis", ("trunk",)),
    (r"deltoid", ("clavicle", "girdle", "humerus")),
    (r"supraspinatus|infraspinatus|teres minor|subscapularis|teres major|coracobrachialis", ("girdle", "humerus")),
    (r"trapezius", ("trunk", "clavicle", "girdle")),
    (r"subclavius|sternocleidomastoid|sternohyoid", ("trunk", "clavicle")),
    (r"pectoralis minor|serratus anterior|rhomboid|levator scapulae|omohyoid", ("trunk", "girdle")),
    (r"pectoralis major", ("trunk", "clavicle", "humerus")),
    (r"latissimus", ("trunk", "girdle", "humerus")),
]


def textbook_segments(name: str) -> np.ndarray | None:
    side = _side(name)
    for rx, segs in TEXTBOOK:
        if re.search(rx, name, re.I):
            m = np.zeros(len(SEGMENTS), bool)
            for sg in segs:
                if sg == "trunk":
                    m[SEG["trunk"]] = True
                elif side is not None:
                    m[SEG[f"{sg}.{side}"]] = True
            return m
    return None


def attached_segments(D: np.ndarray, touch: float = 0.005, x: np.ndarray | None = None,
                      end_reach: float = 0.025) -> np.ndarray | None:
    """A muscle follows the segments whose bones it touches (its attachments) and those in
    between in the hierarchy (the joints it crosses): the serratus anterior lies against the
    arm's tissue but only ever moves with the ribs and scapula. The two ends of the muscle along
    its long axis also count, nearest bone within `end_reach`: a thin tendon (sartorius,
    gracilis on the tibia) can miss the touch test."""
    cnt = (D < touch).sum(0)
    att = set(np.nonzero(cnt >= 3)[0].tolist())
    if x is not None and len(x) >= 20:
        c = x - x.mean(0)
        ax = np.linalg.svd(c, full_matrices=False)[2][0]
        t = c @ ax
        for cap in (t <= np.quantile(t, 0.02), t >= np.quantile(t, 0.98)):
            dm = D[cap].min(0)
            k = int(np.argmin(dm))
            if dm[k] < end_reach:
                att.add(k)
    att = np.array(sorted(att), int)
    if len(att) == 0:
        return None
    allow = set()
    for a in att:
        for b in att:
            allow |= _path(int(a), int(b))
    m = np.zeros(len(SEGMENTS), bool)
    m[list(allow)] = True
    return m


def compute(parts: list[Part]) -> dict | None:
    """Assigns p.info['_skin'] (n,4 uint8: seg0, seg1, w0*255, 0) to every part and returns the
    manifest's rig description, or None when the model has no limbs to articulate."""
    P = {p.name.lower(): p.positions.astype(np.float64) for p in parts}
    get = lambda n: P.get(n.lower())
    if get("left humerus") is None or get("left femur") is None:
        return None
    pivots = {"trunk": np.zeros(3)}
    joints = []
    ribp = [p for p in parts if p.system == "skeletal" and shoulder.RIB_RE.search(p.name) and not NOT_BONE.search(p.name)]
    ribs = np.vstack([p.positions for p in ribp]).astype(np.float64)
    ribn = np.vstack([p.normals for p in ribp]).astype(np.float64)
    for s, side, sx in (("L", "left", 1.0), ("R", "right", -1.0)):
        lat = np.array([sx, 0, 0])
        down, up, fwd = np.array([0, -1.0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        # ---- shoulder girdle: sternoclavicular joint = medial end of the clavicle,
        # acromioclavicular joint = its lateral end; the scapulothoracic rhythm table
        cla = get(f"{side} clavicle")
        pivots[f"clavicle.{s}"] = cla[np.argmin(np.abs(cla[:, 0]))]
        pivots[f"girdle.{s}"] = cla[np.argmax(np.abs(cla[:, 0]))]
        tab = shoulder.table_for(get(f"{side} scapula"), cla, ribs, sx, rib_normals=ribn)
        # ---- glenohumeral: sphere fit of the humeral head (medial half of the top cap)
        hum = get(f"{side} humerus")
        top = hum[:, 1].max()
        cap = hum[hum[:, 1] > top - 0.035]
        head = cap[np.abs(cap[:, 0]) < np.median(np.abs(cap[:, 0]))]
        c, r = _sphere(head)
        gh = c if 0.015 < r < 0.035 else head.mean(0)
        pivots[f"humerus.{s}"] = gh
        # ---- elbow: transcondylar axis of the distal humerus
        bot = hum[:, 1].min()
        dist = hum[hum[:, 1] < bot + 0.02]
        el = dist.mean(0)
        el[1] = bot + 0.011
        pivots[f"forearm.{s}"] = el
        el_axis = _signed(_ml_axis(dist), down, fwd)
        # ---- wrist: between the distal radius/ulna and the capitate
        rad, uln = get(f"{side} radius"), get(f"{side} ulna")
        rb, ub = rad[np.argmin(rad[:, 1])], uln[np.argmin(uln[:, 1])]
        cap_b = get(f"{side} capitate")
        wr = 0.5 * (0.5 * (rb + ub) + cap_b.mean(0)) if cap_b is not None else 0.5 * (rb + ub)
        pivots[f"hand.{s}"] = wr
        mc2, mc5 = get(f"{side} second metacarpal bone"), get(f"{side} fifth metacarpal bone")
        mc3 = get(f"{side} third metacarpal bone")
        hand_dir = _unit(mc3.mean(0) - wr) if mc3 is not None else down
        radial = _unit(mc2.mean(0) - mc5.mean(0)) if mc2 is not None and mc5 is not None else lat
        palm = _unit(-sx * np.cross(radial, hand_dir))
        wr_flex = _signed(np.cross(hand_dir, palm), hand_dir, palm)
        wr_dev = _signed(np.cross(hand_dir, radial), hand_dir, radial)
        # ---- hip: sphere fit of the femoral head
        fem = get(f"{side} femur")
        ftop = fem[:, 1].max()
        hreg = fem[fem[:, 1] > ftop - 0.06]
        fhead = hreg[np.abs(hreg[:, 0]) < np.median(np.abs(hreg[:, 0]))]
        c, r = _sphere(fhead)
        hip = c if 0.015 < r < 0.035 else fhead.mean(0)
        pivots[f"femur.{s}"] = hip
        # ---- knee: transcondylar axis of the distal femur
        fbot = fem[:, 1].min()
        cond = fem[fem[:, 1] < fbot + 0.03]
        kn = cond.mean(0)
        kn[1] = fbot + 0.02
        pivots[f"leg.{s}"] = kn
        kn_axis = _signed(_ml_axis(cond), down, -fwd)
        # ---- ankle: through the malleoli tips
        tib, fib = get(f"{side} tibia"), get(f"{side} fibula")
        mm, lm = tib[np.argmin(tib[:, 1])], fib[np.argmin(fib[:, 1])]
        an = 0.5 * (mm + lm)
        pivots[f"foot.{s}"] = an
        an_axis = _signed(lm - mm, fwd, up)
        # ---- inversion / eversion: the whole foot turns about an oblique axis, the foot's
        # long axis tilted up and in like the subtalar axis (gentler: inversion with a little
        # adduction, the way an ankle rolls in a sprain)
        cal, met = get(f"{side} calcaneus"), get(f"{side} second metatarsal bone")
        foot_fwd = fwd
        if cal is not None and met is not None:
            foot_fwd = met[np.argmax(met[:, 2])] - cal[np.argmin(cal[:, 2])]
            foot_fwd[1] = 0
            foot_fwd = _unit(foot_fwd)
        inv_axis = _signed(_unit(foot_fwd + 0.45 * up - 0.2 * lat), down, -lat)   # the sole turns inward

        hum_axis = _unit(el - gh)
        fem_axis = _unit(kn - hip)
        side_label = "Left" if s == "L" else "Right"
        ext_axis = _signed(-hum_axis, fwd, lat)        # external rotation: front turns lateral
        hip_ext = _signed(-fem_axis, fwd, lat)
        joints += [
            {"id": f"shoulder.{s}", "label": f"{side_label} shoulder", "seg": SEG[f"humerus.{s}"],
             "rhythm": {"clav": SEG[f"clavicle.{s}"], "scap": SEG[f"girdle.{s}"], "sx": sx,
                        "theta": shoulder.THETA.tolist(), "phi": shoulder.PHI.tolist(),
                        "qc": np.round(tab["qc"], 5).ravel().tolist(),
                        "qs": np.round(tab["qs"], 5).ravel().tolist()},
             "dofs": [
                 {"id": "abd", "label": "Adduction / Abduction", "axis": _signed(fwd, down, lat), "min": -30, "max": 180},
                 {"id": "flex", "label": "Extension / Flexion", "axis": _signed(lat, down, fwd), "min": -60, "max": 180},
                 {"id": "rot", "label": "Internal / External rotation", "axis": ext_axis, "min": -70, "max": 90},
             ]},
            {"id": f"elbow.{s}", "label": f"{side_label} elbow", "seg": SEG[f"forearm.{s}"],
             "dofs": [{"id": "flex", "label": "Flexion", "axis": el_axis, "min": 0, "max": 145}]},
            {"id": f"wrist.{s}", "label": f"{side_label} wrist", "seg": SEG[f"hand.{s}"],
             "dofs": [
                 {"id": "dev", "label": "Ulnar / Radial deviation", "axis": wr_dev, "min": -30, "max": 20},
                 {"id": "flex", "label": "Extension / Flexion", "axis": wr_flex, "min": -70, "max": 80},
             ]},
            {"id": f"hip.{s}", "label": f"{side_label} hip", "seg": SEG[f"femur.{s}"],
             "dofs": [
                 # ranges of a highly flexible person (gymnast: side and front splits); typical
                 # adults reach about 45 deg abduction and 120 deg flexion
                 {"id": "abd", "label": "Adduction / Abduction", "axis": _signed(fwd, down, lat), "min": -30, "max": 90},
                 {"id": "flex", "label": "Extension / Flexion", "axis": _signed(lat, down, fwd), "min": -30, "max": 150},
                 {"id": "rot", "label": "Internal / External rotation", "axis": hip_ext, "min": -40, "max": 45},
             ]},
            {"id": f"knee.{s}", "label": f"{side_label} knee", "seg": SEG[f"leg.{s}"],
             "dofs": [{"id": "flex", "label": "Flexion", "axis": kn_axis, "min": 0, "max": 140}]},
            {"id": f"ankle.{s}", "label": f"{side_label} ankle", "seg": SEG[f"foot.{s}"],
             "dofs": [{"id": "flex", "label": "Plantarflexion / Dorsiflexion", "axis": an_axis, "min": -50, "max": 20},
                      {"id": "inv", "label": "Eversion / Inversion", "axis": inv_axis, "min": -20, "max": 35}]},
        ]
    for j in joints:
        for d in j["dofs"]:
            d["axis"] = [round(float(v), 5) for v in d["axis"]]

    # ---- per-vertex segment weights
    skin = next((p for p in parts if p.id == "MH_skin" and "_segw" in p.info), None)
    skin_tree = cKDTree(skin.positions.astype(np.float64)) if skin is not None else None
    import makehuman
    G = mh_group_matrix(makehuman.mh_groups())
    skin_W = None if skin is None else np.asarray(skin.info["_segw"], np.float64) @ G
    bones = {i: [] for i in range(len(SEGMENTS))}
    cage = []
    for p in parts:
        s = bone_segment(p)
        if s is not None:
            bones[s].append(p.positions)
        if p.system == "skeletal" and CAGE_RE.search(p.name):
            cage.append(p.positions[::4])
    from scipy.spatial import Delaunay
    cage_hull = Delaunay(np.vstack(cage).astype(np.float64)) if cage else None
    trees = {}
    for s, lst in bones.items():
        x = np.vstack(lst).astype(np.float64)
        trees[s] = cKDTree(x[:: max(1, len(x) // 40000)])
    # raw weights: bones one-hot; MakeHuman skin its own painted weights; other tissue a softmax
    # of bone distances whose width grows with depth (tissue on a bone follows that bone)
    raw, is_bone, is_mh = [], [], []
    for p in parts:
        n = len(p.positions)
        s = bone_segment(p)
        if s is not None:
            W = np.zeros((n, len(SEGMENTS)), np.float32)
            W[:, s] = 1
            if PATELLA_RE.search(p.name):
                # the patella rides on the femoral condyles: it turns about the knee by part of
                # the knee angle (with its centre of rotation on the knee pivot, see fixed_centres)
                W[:, s] = PATELLA_FOLLOW
                W[:, SEG[PARENT[SEGMENTS[s]]]] = 1 - PATELLA_FOLLOW
        elif "_segw" in p.info:
            W = np.asarray(p.info.pop("_segw"), np.float32) @ G
            W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        else:
            x = p.positions.astype(np.float64)
            D = np.stack([trees[k].query(x, workers=-1)[0] for k in range(len(SEGMENTS))], 1)
            dmin = D.min(1, keepdims=True)
            sig = np.clip(0.5 * dmin, 0.003, SIGMA)
            W = np.exp(-(D - dmin) / sig)
            if skin_tree is not None:
                W *= region_mask(skin_W[skin_tree.query(x, workers=-1)[1]], D)
            if p.system in TRUNK_ONLY:
                W[:] = 0
                W[:, SEG["trunk"]] = 1
            elif p.system != "muscular" and cage_hull is not None:
                inside = cage_hull.find_simplex(x) >= 0      # inside the ribcage: thoracic contents
                W[inside] = 0
                W[inside, SEG["trunk"]] = 1
                if inside.any():
                    p.info["_incage"] = inside
            if p.system == "muscular":
                allow = textbook_segments(p.name)
                if allow is None:
                    allow = attached_segments(D, x=x)
                if allow is not None:
                    p.info["_segallow"] = allow
                    Wa = W * allow
                    ok = Wa.sum(1) > 1e-30
                    W[ok] = Wa[ok]
            W = (W / np.maximum(W.sum(1, keepdims=True), 1e-30)).astype(np.float32)
            p.info["_allow"] = W > 0
        raw.append(W)
        is_bone.append(s is not None)
        is_mh.append(p.system == "integumentary" and p.id == "MH_skin")
    # spatial smoothing across all tissue (bones as fixed sources): neighbouring structures get
    # consistent weights, no vertex-to-vertex flips between the two bones of a joint
    allx = np.vstack([p.positions for p in parts]).astype(np.float64)
    allW = np.vstack(raw)
    tree = cKDTree(allx)
    off = 0
    for k, p in enumerate(parts):
        n = len(p.positions)
        out = np.zeros((n, 4), np.uint8)
        W = raw[k].astype(np.float64)
        if not is_bone[k] and not is_mh[k]:
            d, jj = tree.query(p.positions.astype(np.float64), k=24, workers=-1)
            g = np.exp(-(d / 0.004) ** 2)
            W = (allW[jj] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
            if p.system in TRUNK_ONLY:
                W[:] = 0
                W[:, SEG["trunk"]] = 1
            incage = p.info.pop("_incage", None)
            if incage is not None:
                W[incage] = 0
                W[incage, SEG["trunk"]] = 1
            allow = p.info.pop("_allow", None)
            if "_segallow" in p.info:
                allow = p.info["_segallow"][None, :] if allow is None else allow & p.info["_segallow"][None, :]
            if allow is not None:
                Wm = W * allow
                ok = Wm.sum(1) > 1e-6
                W[ok] = Wm[ok] / Wm[ok].sum(1, keepdims=True)
        from skinweights import _topk
        p.info["_skin"] = _topk(W)
        off += n
    return {
        "segments": [{"name": s, "parent": None if PARENT[s] is None else SEG[PARENT[s]],
                      "pivot": [round(float(v), 5) for v in pivots[s]]} for s in SEGMENTS],
        "joints": joints,
    }
