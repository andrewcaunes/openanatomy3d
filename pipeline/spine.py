"""Spine and neck movement for the human models, added to a BUILT model (no rebuild).

The trunk segment of the rig bends at each of the 25 joints of the spine: the 23 intervertebral
discs from L5-S1 to C2-C3 plus the atlanto-axial (C1-C2) and atlanto-occipital (C0-C1) joints.
Every vertex gets a level s along the spine (0 = pelvis and sacrum, 1 = L5, ... 17 = T1,
18 = C7, ... 23 = C2, 24 = C1, 25 = head): a vertebra's own number for its bone, the number of
the vertebra a rib belongs to, the head's for the skull and jaw, and for soft tissue a blend of
the nearby bones' levels (as the rig blends segments). The viewer moves a trunk vertex with the
cumulative rotation of the joints below its level (interpolated between two levels), so the
vertebrae stay rigid and the discs and soft tissue take the bend. The arms follow the trunk at
the level of the sternum (their clavicles hang from the manubrium); the legs stay with the
pelvis. Each movement of the trunk or neck is shared between the joints in the usual clinical
proportions (most lumbar flexion at L4-L5 and L5-S1, half the neck's rotation at C1-C2...).

Writes public/models/<id>/spine.bin.gz (one byte per vertex: round(8 s), the rigged systems in
the manifest's order) and the rig's "spine" description and trunk / neck / pelvis joints into
its manifest.json.

Usage: python spine.py male [female ...]   (also run at the end of build.py for humans)
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, Model, part_slices  # noqa: E402

SCALE = 8          # stored level = round(SCALE * s)
ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}

# joints from the bottom up: (name, group)
JOINTS = ([(f"L{k}-{'S1' if k == 5 else f'L{k + 1}'}", "trunk") for k in (5, 4, 3, 2, 1)]
          + [("T12-L1", "trunk")] + [(f"T{k}-T{k + 1}", "trunk") for k in range(11, 0, -1)]
          + [("C7-T1", "neck")] + [(f"C{k}-C{k + 1}", "neck") for k in range(6, 1, -1)]
          + [("C1-C2", "neck"), ("C0-C1", "neck")])
N = len(JOINTS)              # 25 joints, levels 0..25
HEAD = N
# share of each movement per joint (flexion, extension, side bending, rotation), normalised per
# group; after White & Panjabi's per-level ranges
TRUNK_W = {
    "L5-S1": (9, 12, 3, 1), "L4-L5": (13, 14, 6, 2), "L3-L4": (12, 12, 8, 2), "L2-L3": (10, 10, 7, 2), "L1-L2": (8, 8, 6, 2),
    "T12-L1": (6, 6, 8, 3),
}
TRUNK_THORACIC = (3.8, 3.5, 6, 7)        # T1-T2 .. T11-T12 each (rotation larger above)
NECK_W = {
    "C7-T1": (6, 5, 10, 4), "C6-C7": (12, 10, 15, 6), "C5-C6": (18, 15, 17, 8), "C4-C5": (16, 14, 17, 9),
    "C3-C4": (13, 12, 17, 9), "C2-C3": (10, 9, 16, 9), "C1-C2": (10, 10, 2, 50), "C0-C1": (15, 25, 6, 5),
}
VERT = {**{f"{w} lumbar vertebra": 6 - k for w, k in ORD.items() if k <= 5},
        **{f"{w} thoracic vertebra": 18 - k for w, k in ORD.items()},
        **{f"{w} cervical vertebra": 25 - k for w, k in ORD.items() if 3 <= k <= 7},
        "axis": 23, "atlas": 24}
HEAD_RE = re.compile(r"frontal bone|parietal|occipital bone|temporal bone|sphenoid|ethmoid|maxilla|mandible|zygomatic|nasal bone|"
                     r"lacrimal|palatine|vomer|nasal concha|alar cartilage|gingiva|tooth|teeth|incisor|canine|molar|ossicle|malleus|incus|stapes", re.I)
PELVIS_RE = re.compile(r"sacrum|coccyx|hip bone|femur|patella|tibia|fibula|talus|calcaneus|cuboid|navicular bone of|cuneiform bone|metatarsal|toe\b|sesamoid bone of (left|right) foot", re.I)
ARM_RE = re.compile(r"clavicle|scapula|humerus|radius|ulna|scaphoid|lunate|triquetral|pisiform|trapezi|capitate|hamate|metacarpal|finger|thumb", re.I)
STERNUM_RE = re.compile(r"manubrium|body of sternum|xiphoid", re.I)
RIB_RE = re.compile(r"\b(\w+) rib$", re.I)
HYOID_RE = re.compile(r"hyoid", re.I)


def _unit(v):
    return v / np.linalg.norm(v)


def bone_level(name: str) -> float | None:
    """Level of a rigid bone, None for the rest (cartilage, soft tissue: blended)."""
    n = name.lower()
    if n in VERT:
        return float(VERT[n])
    m = RIB_RE.search(n)
    if m and m.group(1) in ORD:
        return float(18 - ORD[m.group(1)])
    if HEAD_RE.search(n):
        return float(HEAD)
    if PELVIS_RE.search(n):
        return 0.0
    if STERNUM_RE.search(n):
        return None      # set to the arm level below
    if ARM_RE.search(n):
        return None
    if HYOID_RE.search(n):
        return 21.5       # in front of C3-C4
    return None


def compute(mid: str):
    m = Model(mid)
    rig = m.rig
    sl = part_slices(m)
    X = {}
    for k, (sid, v, _t) in sl.items():
        X.setdefault(m.parts[k]["name"], []).append(m.sys[sid]["x"][v].astype(np.float64))
    X = {k: np.vstack(v) for k, v in X.items()}

    # ---- joint centres: disc centroids; C1-C2 on the dens at the bottom of the atlas, C0-C1
    # between the occipital condyles
    cen = []
    for name, _g in JOINTS[:-2]:
        d = X.get(f"Intervertebral disc {name}")
        if d is None:
            raise SystemExit(f"{mid}: no disc {name}")
        cen.append(d.mean(0))
    atlas, axis, occ = X["Atlas"], X["Axis"], X["Occipital bone"]
    dens = axis[np.argmax(axis[:, 1])]
    cen.append(np.array([dens[0], atlas[:, 1].min() + 0.002, dens[2]]))
    lm = {(l["name"], l["side"]): np.array(l["p"]) for l in json.loads((ROOT / mid / "landmarks.json").read_text())}
    cond = 0.5 * (lm[("Occipital condyle", "left")] + lm[("Occipital condyle", "right")])
    cen.append(cond - np.array([0, 0.002, 0]))
    cen = np.array(cen)
    # axes: along the (smoothed) column, lateral, and forward
    tan = np.gradient(cen, axis=0)
    tan = np.array([_unit(t) for t in tan])
    for _ in range(2):
        tan[1:-1] = 0.25 * tan[:-2] + 0.5 * tan[1:-1] + 0.25 * tan[2:]
        tan = np.array([_unit(t) for t in tan])
    joints = []
    wt = {"trunk": [], "neck": []}
    for i, (name, g) in enumerate(JOINTS):
        up = tan[i]
        lat = _unit(np.array([1.0, 0, 0]) - up[0] * up)
        fwd = _unit(np.cross(lat, up))
        w = TRUNK_W.get(name) or NECK_W.get(name) or TRUNK_THORACIC
        if g == "trunk" and name not in TRUNK_W:
            k = int(name.split("-")[0][1:])          # T1..T11: rotation larger in the upper thorax
            w = (w[0], w[1], w[2], w[3] * (1.3 - 0.05 * k))
        wt[g].append(np.array(w, float))
        joints.append({"name": name, "group": g, "c": cen[i], "up": up, "lat": lat, "fwd": fwd})
    for g in wt:
        tot = np.sum(wt[g], 0)
        it = iter(wt[g])
        for j in joints:
            if j["group"] == g:
                j["w"] = next(it) / tot

    # ---- levels of the bones: the arms and sternum hang at the level of the manubrium's
    # vertebra (the sternoclavicular joints), T2-T3
    arm = 15.5
    src_pts, src_lvl = [], []
    for name, x in X.items():
        p = next(pp for pp in m.parts if pp["name"] == name)
        if p["sys"] != "skeletal" or name.startswith("Intervertebral"):
            continue
        lv = bone_level(name)
        if lv is None and (STERNUM_RE.search(name) or ARM_RE.search(name)):
            lv = arm
        if lv is None:
            continue
        sub = x[:: max(1, len(x) // 3000)]
        src_pts.append(sub)
        src_lvl.append(np.full(len(sub), lv))
    src_pts = np.vstack(src_pts)
    src_lvl = np.concatenate(src_lvl)
    levels = np.unique(src_lvl)
    trees = {lv: cKDTree(src_pts[src_lvl == lv]) for lv in levels}

    # ---- per vertex, per rigged system (manifest order)
    bone_of = {}
    for k, (sid, v, _t) in sl.items():
        name = m.parts[k]["name"]
        lv = bone_level(name) if sid == "skeletal" and not name.startswith("Intervertebral") else None
        if lv is None and sid == "skeletal" and (STERNUM_RE.search(name) or ARM_RE.search(name)):
            lv = arm
        if lv is not None:
            bone_of[(sid, k)] = (v, lv)
    raw, fixed, xs, sids = [], [], [], []
    for s in m.man["systems"]:
        sid = s["id"]
        if "skn" not in s["streams"]:
            continue
        x = m.sys[sid]["x"].astype(np.float64)
        D = np.stack([trees[lv].query(x, workers=4)[0] for lv in levels], 1)
        dmin = D.min(1, keepdims=True)
        sig = np.clip(0.5 * dmin, 0.004, 0.03)
        W = np.exp(-(D - dmin) / sig)
        lvl = (W * levels[None]).sum(1) / W.sum(1)
        fx = np.zeros(len(x), bool)
        for (ssid, _k), (v, lv) in bone_of.items():
            if ssid == sid:
                lvl[v] = lv
                fx[v] = True
        raw.append(lvl)
        fixed.append(fx)
        xs.append(x)
        sids.append(sid)
    # spatial smoothing across all tissue (bones fixed): structures lying against each other
    # (a vein under a muscle) get the same level and move together
    allx = np.vstack(xs)
    lvl = np.concatenate(raw)
    fx = np.concatenate(fixed)
    tree = cKDTree(allx[::2])
    soft = np.nonzero(~fx)[0]
    d, jj = tree.query(allx[soft], k=24, workers=4)
    g = np.exp(-(d / 0.006) ** 2)
    for _ in range(2):
        src = lvl[::2]
        lvl[soft] = (src[jj] * g).sum(1) / g.sum(1)
    out, offsets, off = [], {}, 0
    for sid, x in zip(sids, xs):
        q = np.clip(np.round(lvl[off:off + len(x)] * SCALE), 0, 255).astype(np.uint8)
        offsets[sid] = off
        off += len(q)
        out.append(q)
    print(f"  {off} vertices")
    blob = np.concatenate(out).tobytes()
    r = lambda v: [round(float(a), 5) for a in v]
    hips = [np.array(sg["pivot"]) for sg in rig["segments"] if sg["name"].startswith("femur.")]
    desc = {
        "file": "spine.bin.gz", "scale": SCALE, "offsets": offsets, "arm": arm,
        "joints": [{"name": j["name"], "group": j["group"], "c": r(j["c"]), "up": r(j["up"]), "lat": r(j["lat"]), "fwd": r(j["fwd"]),
                    "w": r(j["w"])} for j in joints],
        "hips": [r(h) for h in hips],
    }
    return m, desc, blob


RIG_JOINTS = [
    {"id": "trunk", "label": "Trunk", "seg": 0, "spine": True, "dofs": [
        {"id": "flex", "label": "Extension / Flexion", "axis": [1, 0, 0], "min": -30, "max": 85},
        {"id": "lat", "label": "Left / Right side bending", "axis": [0, 0, 1], "min": -35, "max": 35},
        {"id": "rot", "label": "Left / Right rotation", "axis": [0, -1, 0], "min": -40, "max": 40}]},
    {"id": "neck", "label": "Neck", "seg": 0, "spine": True, "dofs": [
        {"id": "flex", "label": "Extension / Flexion", "axis": [1, 0, 0], "min": -70, "max": 50},
        {"id": "lat", "label": "Left / Right side bending", "axis": [0, 0, 1], "min": -45, "max": 45},
        {"id": "rot", "label": "Left / Right rotation", "axis": [0, -1, 0], "min": -80, "max": 80}]},
    {"id": "pelvis", "label": "Pelvis", "seg": 0, "spine": True, "dofs": [
        {"id": "tilt", "label": "Backward / Forward (at the hips)", "axis": [1, 0, 0], "min": -15, "max": 90}]},
]


def write(mid: str) -> int:
    m, desc, blob = compute(mid)
    d = ROOT / mid
    (d / desc["file"]).write_bytes(gzip.compress(blob, 9))
    man = json.loads((d / "manifest.json").read_text())
    rig = man["rig"]
    rig["spine"] = desc
    rig["joints"] = [j for j in rig["joints"] if not j.get("spine")] + RIG_JOINTS
    (d / "manifest.json").write_text(json.dumps(man, separators=(",", ":")))
    return len(desc["joints"])


if __name__ == "__main__":
    for mid in sys.argv[1:] or ["male"]:
        print(mid, write(mid), "spine joints")
