"""Articulation rig for the human models.

Every vertex gets (up to) two body segments and a blend weight; the viewer poses the model with
dual-quaternion skinning on the GPU from per-segment rigid transforms. Bones are rigid (weight 1
to their own segment). Soft tissue blends between the segments whose bones are nearest (muscles
stretch between their attachments). The MakeHuman skin layer uses MakeHuman's artist-painted
skinning weights, mapped onto the same segments.

Joint centres and axes are measured on the anatomy itself: sphere fits of the humeral and
femoral heads, the elbow and knee flexion axes from the distal humeral / femoral condyles, the
ankle axis through the malleoli tips, the wrist from the carpus. Ranges of motion are the usual
clinical (AAOS) values. The shoulder follows a scapulohumeral rhythm: part of the arm's
elevation is taken by the shoulder girdle (clavicle + scapula) about the sternoclavicular joint.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

from common import Part

SEGMENTS = ["trunk",
            "girdle.L", "humerus.L", "forearm.L", "hand.L", "femur.L", "leg.L", "foot.L",
            "girdle.R", "humerus.R", "forearm.R", "hand.R", "femur.R", "leg.R", "foot.R"]
SEG = {s: i for i, s in enumerate(SEGMENTS)}
PARENT = {"trunk": None}
for _s in "LR":
    PARENT.update({f"girdle.{_s}": "trunk", f"humerus.{_s}": f"girdle.{_s}", f"forearm.{_s}": f"humerus.{_s}",
                   f"hand.{_s}": f"forearm.{_s}", f"femur.{_s}": "trunk", f"leg.{_s}": f"femur.{_s}",
                   f"foot.{_s}": f"leg.{_s}"})

FINGER = r"(thumb|index finger|middle finger|ring finger|little finger)"
BONE_RE = {
    "girdle": r"\b(clavicle|scapula)$",
    "humerus": r"\bhumerus$",
    "forearm": r"\b(radius|ulna)$",
    "hand": rf"\b(scaphoid|lunate|triquetral|pisiform|trapezium|trapezoid|capitate|hamate)$|metacarpal bone|phalanx of (left|right) {FINGER}",
    "femur": r"\bfemur$",
    "leg": r"\b(tibia|fibula|patella)$",
    "foot": r"\b(talus|calcaneus|cuboid bone)$|navicular bone of|cuneiform bone|metatarsal bone|toe$|sesamoid bone of (left|right) foot",
}
NOT_BONE = re.compile(r"cartilage|levator|subscapularis|muscle|ligament", re.I)

# MakeHuman default rig bone -> segment (bones not listed, and their descendants, are trunk)
MH_ROOTS = {"clavicle": "girdle", "upperarm01": "humerus", "lowerarm01": "forearm", "wrist": "hand",
            "upperleg01": "femur", "lowerleg01": "leg", "foot": "foot"}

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


def compute(parts: list[Part]) -> dict | None:
    """Assigns p.info['_skin'] (n,4 uint8: seg0, seg1, w0*255, 0) to every part and returns the
    manifest's rig description, or None when the model has no limbs to articulate."""
    P = {p.name.lower(): p.positions.astype(np.float64) for p in parts}
    get = lambda n: P.get(n.lower())
    if get("left humerus") is None or get("left femur") is None:
        return None
    pivots = {"trunk": np.zeros(3)}
    joints = []
    for s, side, sx in (("L", "left", 1.0), ("R", "right", -1.0)):
        lat = np.array([sx, 0, 0])
        down, up, fwd = np.array([0, -1.0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        # ---- shoulder girdle: sternoclavicular joint = medial end of the clavicle
        cla = get(f"{side} clavicle")
        pivots[f"girdle.{s}"] = cla[np.argmin(np.abs(cla[:, 0]))]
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

        hum_axis = _unit(el - gh)
        fem_axis = _unit(kn - hip)
        side_label = "Left" if s == "L" else "Right"
        ext_axis = _signed(-hum_axis, fwd, lat)        # external rotation: front turns lateral
        hip_ext = _signed(-fem_axis, fwd, lat)
        joints += [
            {"id": f"shoulder.{s}", "label": f"{side_label} shoulder", "seg": SEG[f"humerus.{s}"],
             "rhythm": {"seg": SEG[f"girdle.{s}"], "k": 0.25},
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
                 {"id": "abd", "label": "Adduction / Abduction", "axis": _signed(fwd, down, lat), "min": -30, "max": 45},
                 {"id": "flex", "label": "Extension / Flexion", "axis": _signed(lat, down, fwd), "min": -20, "max": 120},
                 {"id": "rot", "label": "Internal / External rotation", "axis": hip_ext, "min": -40, "max": 45},
             ]},
            {"id": f"knee.{s}", "label": f"{side_label} knee", "seg": SEG[f"leg.{s}"],
             "dofs": [{"id": "flex", "label": "Flexion", "axis": kn_axis, "min": 0, "max": 140}]},
            {"id": f"ankle.{s}", "label": f"{side_label} ankle", "seg": SEG[f"foot.{s}"],
             "dofs": [{"id": "flex", "label": "Plantarflexion / Dorsiflexion", "axis": an_axis, "min": -50, "max": 20}]},
        ]
    for j in joints:
        for d in j["dofs"]:
            d["axis"] = [round(float(v), 5) for v in d["axis"]]

    # ---- per-vertex segment weights
    bones = {i: [] for i in range(len(SEGMENTS))}
    for p in parts:
        s = bone_segment(p)
        if s is not None:
            bones[s].append(p.positions)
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
        elif "_segw" in p.info:
            W = np.asarray(p.info.pop("_segw"), np.float32)
            W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        else:
            x = p.positions.astype(np.float64)
            D = np.stack([trees[k].query(x, workers=-1)[0] for k in range(len(SEGMENTS))], 1)
            dmin = D.min(1, keepdims=True)
            sig = np.clip(0.5 * dmin, 0.003, SIGMA)
            W = np.exp(-(D - dmin) / sig).astype(np.float32)
            W /= W.sum(1, keepdims=True)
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
        o = np.argsort(-W, 1)[:, :2]
        w = np.take_along_axis(W, o, 1)
        w0 = w[:, 0] / np.maximum(w.sum(1), 1e-9)
        out[:, 0], out[:, 1] = o[:, 0], o[:, 1]
        out[:, 2] = np.round(w0 * 255)
        p.info["_skin"] = out
        off += n
    return {
        "segments": [{"name": s, "parent": None if PARENT[s] is None else SEG[PARENT[s]],
                      "pivot": [round(float(v), 5) for v in pivots[s]]} for s in SEGMENTS],
        "joints": joints,
    }
