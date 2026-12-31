"""Bone landmarks for the bone-landmark quiz: points on the BUILT model's bones (rest pose),
found as the extreme of the bone's surface in a direction within a band of the bone (the
greater trochanter is the most lateral and superior point of the top of the femur).

Writes public/models/<id>/landmarks.json: [{name, bone, side, p: [x, y, z], r}] with r the
radius of the circled area (m). Model axes: +x the body's left, +y up, +z front.

Usage: python landmarks.py male [female ...]   (also run at the end of build.py for humans)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, Model, part_slices  # noqa: E402

# (landmark, bone group, band (lo, hi) along the band axis as fractions of the bone's extent,
#  direction (lateral, up, front): lateral > 0 = away from the midline, band axis y|lat|front,
#  circle radius in cm)
L = [
    # femur
    ("Head of femur", "Femur", (0.86, 1), (-1, 0.7, 0.1), "y", 2.2),
    ("Greater trochanter", "Femur", (0.82, 1), (1, 0.5, -0.2), "y", 2.2),
    ("Lesser trochanter", "Femur", (0.72, 0.86), (-0.6, 0, -0.8), "y", 1.4),
    ("Neck of femur", "Femur", None, ("mid", "Head of femur", "Greater trochanter"), "y", 1.4),
    ("Adductor tubercle", "Femur", (0.1, 0.2), (-1, 0.6, -0.3), "y", 1.0),
    ("Linea aspera", "Femur", (0.35, 0.62), (0, 0, -1), "y", 2.5),
    ("Medial epicondyle of femur", "Femur", (0.03, 0.14), (-1, 0.2, 0), "y", 1.4),
    ("Lateral epicondyle of femur", "Femur", (0.03, 0.14), (1, 0.2, 0), "y", 1.4),
    ("Medial condyle of femur", "Femur", (0, 0.1), (-0.5, -0.8, -0.6), "y", 1.6),
    ("Lateral condyle of femur", "Femur", (0, 0.1), (0.5, -0.8, -0.6), "y", 1.6),
    ("Patellar surface of femur", "Femur", (0.02, 0.12), (0, 0, 1), "y", 1.5),
    # tibia, fibula, patella
    ("Medial malleolus", "Tibia", (0, 0.1), (-1, -0.6, 0), "y", 1.3),
    ("Tibial tuberosity", "Tibia", (0.78, 0.92), (0, 0, 1), "y", 1.4),
    ("Medial condyle of tibia", "Tibia", (0.9, 1), (-1, 0.3, 0), "y", 1.8),
    ("Lateral condyle of tibia", "Tibia", (0.9, 1), (1, 0.3, 0.4), "y", 1.8),
    ("Intercondylar eminence", "Tibia", (0.95, 1), (0, 1, 0), "y", 1.0),
    ("Anterior border of tibia", "Tibia", (0.35, 0.65), (0, 0, 1), "y", 2.5),
    ("Head of fibula", "Fibula", (0.9, 1), (0.3, 1, 0), "y", 1.3),
    ("Neck of fibula", "Fibula", (0.84, 0.9), (1, 0, 0.3), "y", 1.0),
    ("Lateral malleolus", "Fibula", (0, 0.1), (1, -0.6, 0), "y", 1.3),
    ("Apex of patella", "Patella", (0, 0.3), (0, -1, 0.3), "y", 1.0),
    # foot
    ("Calcaneal tuberosity", "Calcaneus", (0, 1), (0, -0.3, -1), "y", 1.5),
    ("Sustentaculum tali", "Calcaneus", (0.45, 1), (-1, 0.3, 0.3), "y", 1.0),
    ("Head of first metatarsal", "First metatarsal bone", (0.8, 1), (-1, 0, 0.2), "front", 1.1),
    ("Base of second metatarsal", "Second metatarsal bone", (0, 0.2), (0, 1, 0), "front", 0.9),
    ("Tuberosity of fifth metatarsal", "Fifth metatarsal bone", (0, 0.25), (1, 0, -0.5), "front", 1.0),
    ("Head of talus", "Talus", (0, 1), (-0.3, 0, 1), "y", 1.2),
    ("Tuberosity of navicular", "Navicular bone of foot", (0, 1), (-1, -0.3, -0.2), "y", 1.0),
    # humerus
    ("Head of humerus", "Humerus", (0.88, 1), (-0.8, 0.6, -0.3), "y", 2.0),
    ("Greater tubercle", "Humerus", (0.85, 1), (1, 0.3, 0.2), "y", 1.6),
    ("Lesser tubercle", "Humerus", (0.82, 0.95), (-0.3, 0, 1), "y", 1.2),
    ("Intertubercular groove", "Humerus", None, ("mid", "Greater tubercle", "Lesser tubercle"), "y", 1.0),
    ("Deltoid tuberosity", "Humerus", (0.5, 0.68), (1, 0, 0.3), "y", 1.8),
    ("Medial epicondyle of humerus", "Humerus", (0, 0.15), (-1, 0, 0), "y", 1.2),
    ("Lateral epicondyle of humerus", "Humerus", (0, 0.15), (1, 0, 0), "y", 1.2),
    ("Capitulum of humerus", "Humerus", (0, 0.08), (0.6, -1, 0.6), "y", 1.0),
    ("Trochlea of humerus", "Humerus", (0, 0.06), (-0.4, -1, 0), "y", 1.0),
    # forearm
    ("Head of radius", "Radius", (0.93, 1), (0, 1, 0), "y", 1.0),
    ("Radial tuberosity", "Radius", (0.76, 0.9), (-0.6, 0, 0.5), "y", 1.0),
    ("Styloid process of radius", "Radius", (0, 0.1), (1, -1, 0), "y", 1.0),
    ("Dorsal tubercle of radius", "Radius", (0.02, 0.08), (0.2, 0, -1), "y", 0.8),
    # wrist
    ("Scaphoid tubercle", "Scaphoid", (0, 1), (0.4, -0.4, 1), "y", 0.7),
    ("Anatomical snuffbox", "Scaphoid", (0, 1), (1, 0, -0.4), "y", 0.8),
    ("Pisiform", "Pisiform", (0, 1), (0, 0, 1), "y", 0.7),
    ("Hook of hamate", "Hamate", (0, 1), (0, 0, 1), "y", 0.7),
    ("Olecranon", "Ulna", (0.9, 1), (0, 0.6, -1), "y", 1.3),
    ("Coronoid process of ulna", "Ulna", (0.82, 0.95), (0, 0, 1), "y", 1.0),
    ("Styloid process of ulna", "Ulna", (0, 0.1), (-0.5, -1, -0.5), "y", 0.9),
    # shoulder girdle
    ("Acromion", "Scapula", (0.8, 1), (1, 0.5, 0), "y", 1.8),
    ("Coracoid process", "Scapula", (0.6, 1), (0.3, 0, 1), "y", 1.4),
    ("Inferior angle of scapula", "Scapula", (0, 1), (0, -1, 0), "y", 1.5),
    ("Superior angle of scapula", "Scapula", (0, 1), (-0.7, 1, 0), "y", 1.5),
    ("Spine of scapula", "Scapula", (0.6, 0.88), "plane", "y", 2.0),
    ("Medial border of scapula", "Scapula", (0.25, 0.6), (-1, 0, 0), "y", 2.2),
    ("Sternal end of clavicle", "Clavicle", (0, 0.12), (-1, 0, 0), "lat", 1.4),
    ("Acromial end of clavicle", "Clavicle", (0.88, 1), (1, 0, 0), "lat", 1.4),
    # pelvis
    ("Iliac crest", "Hip bone", (0.92, 1), (0, 1, 0), "y", 2.5),
    ("Anterior superior iliac spine", "Hip bone", (0.6, 0.95), (0.3, 0.2, 1), "y", 1.4),
    ("Posterior superior iliac spine", "Hip bone", (0.55, 0.95), (-0.3, 0.2, -1), "y", 1.4),
    ("Ischial tuberosity", "Hip bone", (0, 0.3), (0, -1, -0.6), "y", 1.8),
    ("Ischial spine", "Hip bone", (0.2, 0.5), (-1, 0, -0.6), "y", 1.2),
    ("Anterior inferior iliac spine", "Hip bone", (0.45, 0.62), (0.15, 0, 1), "y", 1.2),
    ("Pubic tubercle", "Hip bone", (0.1, 0.35), (-0.3, 0.5, 1), "y", 1.0),
    ("Symphyseal surface of pubis (pubic symphysis)", "Hip bone", (0.05, 0.4), (-1, 0, 0.3), "y", 1.5),
    ("Acetabulum", "Hip bone", None, "Head of femur", "y", 2.2),
    ("Sacral promontory", "Sacrum", (0.6, 1), (0, 0.2, 1), "y", 1.5),
    ("Median sacral crest", "Sacrum", (0.3, 0.8), (0, 0, -1), "y", 2.0),
    # spine
    ("Spinous process of L3", "Third lumbar vertebra", (0, 1), (0, -0.2, -1), "y", 1.3),
    ("Transverse process of L3", "Third lumbar vertebra", (0, 1), (1, 0, 0), "y", 1.2),
    ("Body of L3", "Third lumbar vertebra", (0, 1), (0, 0, 1), "y", 1.6),
    ("Spinous process of L4", "Fourth lumbar vertebra", (0, 1), (0, -0.2, -1), "y", 1.3),
    ("Spinous process of L5", "Fifth lumbar vertebra", (0, 1), (0, -0.2, -1), "y", 1.3),
    ("Spinous process of L1", "First lumbar vertebra", (0, 1), (0, -0.2, -1), "y", 1.3),
    ("Body of L1", "First lumbar vertebra", (0, 1), (0, 0, 1), "y", 1.6),
    ("Spinous process of T12", "Twelfth thoracic vertebra", (0, 1), (0, -0.2, -1), "y", 1.3),
    ("Body of T12", "Twelfth thoracic vertebra", (0, 1), (0, 0, 1), "y", 1.6),
    ("Spinous process of axis", "Axis", (0, 0.7), (0, -0.2, -1), "y", 1.0),
    ("Vertebra prominens (spinous process of C7)", "Seventh cervical vertebra", (0, 1), (0, -0.3, -1), "y", 1.2),
    ("Dens of axis", "Axis", (0, 1), (0, 1, 0.2), "y", 0.8),
    # sternum
    ("Jugular notch", "Manubrium", (0.85, 1), (0, 1, 0.3), "y", 1.2),
    ("Sternal angle", "Manubrium", (0, 0.15), (0, -0.3, 1), "y", 1.2),
    ("Xiphoid process", "Xiphoid process", (0, 0.5), (0, -0.5, 1), "y", 1.0),
    # skull
    ("Mastoid process", "Temporal bone", (0, 0.45), (0.3, -1, -0.5), "y", 1.2),
    ("External occipital protuberance", "Occipital bone", (0.25, 0.75), (0, 0, -1), "y", 1.3),
    ("Occipital condyle", "Occipital bone", (0, 0.2), (0.3, -1, 0.2), "y", 1.0),
    ("Condylar process of mandible", "Mandible", (0.85, 1), (0.7, 1, -0.8), "y", 1.0),
    ("Coronoid process of mandible", "Mandible", (0.8, 1), (0.4, 1, 0.8), "y", 1.0),
    ("Angle of mandible", "Mandible", (0, 1), (0.6, -0.6, -1), "y", 1.2),
    ("Mental protuberance", "Mandible", (0, 1), (0, -0.4, 1), "y", 1.2),
    ("Glabella", "Frontal bone", (0.05, 0.4), (0, 0, 1), "y", 1.3),
]
SIDE_X = {"left": 1.0, "right": -1.0}


def compute(mid: str) -> list[dict]:
    m = Model(mid)
    sl = part_slices(m)
    bones: dict[tuple[str, str], np.ndarray] = {}
    for k, (sid, v, _t) in sl.items():
        p = m.parts[k]
        if sid == "skeletal":
            bones[(p["group"].lower(), p.get("side") or "")] = m.sys[sid]["x"][v].astype(np.float64)
    out: list[dict] = []
    found: dict[tuple[str, str], np.ndarray] = {}
    for name, bone, band, d, axis, rad in L:
        for side in ("left", "right"):
            x = bones.get((bone.lower(), side))
            mid_bone = x is None
            if mid_bone:
                x = bones.get((bone.lower(), ""))
                if x is None:
                    print(f"  ! no bone {bone}")
                    break
                # midline bone: that side's half (a landmark of each side), or the whole for midline
                # landmarks (lateral component 0), once
                if isinstance(d, tuple) and d[0] == 0:
                    if side == "right":
                        continue
                else:
                    cx = np.median(x[:, 0])
                    x = x[(x[:, 0] - cx) * SIDE_X[side] > 0]
            sx = SIDE_X[side]
            if d == "plane" and band is not None:
                # out of the bone's plane, backwards (the spine of the scapula stands off its blade)
                ctr = x.mean(0)
                nrm = np.linalg.svd(x - ctr, full_matrices=False)[2][2]
                if nrm[2] > 0:
                    nrm = -nrm
                f = (x[:, 1] - x[:, 1].min()) / max(np.ptp(x[:, 1]), 1e-9)
                # and the middle of its length (its lateral end runs into the acromion)
                lx = x[:, 0] * sx
                fl = (lx - lx.min()) / max(np.ptp(lx), 1e-9)
                xs = x[(f >= band[0]) & (f <= band[1]) & (fl >= 0.3) & (fl <= 0.7)]
                s = (xs - ctr) @ nrm
                c = xs[np.argsort(s)[-max(12, int(len(xs) * 0.01)):]].mean(0)
                p = xs[np.argmin(np.linalg.norm(xs - c, axis=1))]
            elif isinstance(d, tuple) and d[0] == "mid":   # between two landmarks (the neck of the femur)
                a, b = found.get((d[1], side)), found.get((d[2], side))
                if a is None or b is None:
                    continue
                q = (a + b) / 2
                p = x[np.argmin(np.linalg.norm(x - q, axis=1))]
            elif isinstance(d, str):          # nearest point of this bone to another landmark
                q = found.get((d, side))
                if q is None:
                    continue
                p = x[np.argmin(np.linalg.norm(x - q, axis=1))]
            else:
                ax = {"y": 1, "lat": 0, "front": 2}[axis]
                coord = x[:, ax] * (sx if ax == 0 else 1)
                lo, hi = coord.min(), coord.max()
                f = (coord - lo) / max(hi - lo, 1e-9)
                sel = (f >= band[0]) & (f <= band[1])
                xs = x[sel]
                dv = np.array([d[0] * sx, d[1], d[2]], float)
                dv /= np.linalg.norm(dv)
                s = xs @ dv
                # the few most extreme points (fewer where the mesh is coarse: an average of 12 drifts off
                # a small bump such as the tibial tuberosity)
                k = max(4, min(12, len(xs) // 8), int(len(xs) * 0.004))
                top = np.argsort(s)[-k:]
                c = xs[top].mean(0)
                if mid_bone and d[0] == 0:
                    c[0] = np.median(x[:, 0])      # midline landmark: on the midline
                # back onto the surface
                p = xs[np.argmin(np.linalg.norm(xs - c, axis=1))]
            found[(name, side)] = p
            lateral = not (mid_bone and isinstance(d, tuple) and d[0] == 0)
            out.append({"name": name, "bone": bone, "side": side if lateral else None, "p": [round(float(v), 4) for v in p], "r": rad / 100})
    return out


def write(mid: str) -> int:
    lm = compute(mid)
    (ROOT / mid / "landmarks.json").write_text(json.dumps(lm, separators=(",", ":")))
    return len(lm)


if __name__ == "__main__":
    for mid in sys.argv[1:] or ["male"]:
        print(mid, write(mid), "landmarks")
