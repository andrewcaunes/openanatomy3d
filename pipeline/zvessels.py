"""Arteries and veins BodyParts3D lacks, from Z-Anatomy (Blender curves, exported by
zanatomy_vessels_export.py): the external carotid and its tree, the upper common carotid (the
atlas stops it 6 cm short of the bifurcation), the gluteal, pudendal, obturator and iliolumbar
arteries, the deep femoral and fibular arteries, the superficial palmar arch; the jugular, facial and
retromandibular veins and the dural venous sinuses...

Each curve is carried into this body by the warp the nerves use (zanatomy.anchor_warp: the bones
and muscles both atlases share), then its proximal end is joined onto its parent artery (the
nearest arterial wall within 2 cm, the correction fading out along the vessel), it is kept out of
bone, and it is built as a tube of the vessel's typical calibre."""
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import zanatomy
from common import Part, vertex_normals

NPZ = zanatomy.NPZ.parent / "vessels.npz"
SOURCE = {"name": "Z-Anatomy (external carotid tree, pelvic and limb arteries, head and neck veins, dural sinuses), by Gauthier Kervyn and Marcin Zielinski",
          "url": "https://www.z-anatomy.com/", "license": "CC BY-SA 4.0"}

# (Z-Anatomy name without side, radius m); in order: parents before their branches
VESSELS = [
    ("Common carotid artery", 0.0034),       # only its missing upper part (see BRIDGES)
    ("External carotid artery", 0.0026),
    ("Superficial temporal artery", 0.0012), ("Frontal branch of superficial temporal artery", 0.0007),
    ("Transverse facial artery", 0.0006),
    ("Facial artery", 0.0013), ("Submental artery", 0.0007), ("Inferior labial artery", 0.0006),
    ("Superior labial artery", 0.0006), ("Angular artery", 0.0006),
    ("Occipital artery", 0.0013), ("Ascending pharyngeal artery", 0.0007),
    ("Maxillary artery", 0.0015), ("Middle meningeal artery", 0.0009),
    ("Accessory branch of middle meningeal artery", 0.0005), ("Inferior alveolar artery", 0.0007),
    ("Mental branch of inferior alveolar artery", 0.0005), ("Mylohyoid branch of inferior alveolar artery", 0.0004),
    ("Buccal artery", 0.0005), ("Anterior deep temporal artery", 0.0006), ("Posterior deep temporal artery", 0.0006),
    ("Posterior superior alveolar artery", 0.0005), ("Infra-orbital artery", 0.0006),
    ("Descending palatine artery", 0.0006), ("Greater palatine artery", 0.0005),
    ("Supra-orbital artery", 0.0005), ("Supratrochlear artery", 0.0005),
    ("Iliolumbar artery", 0.0013), ("Iliacus branch of iliolumbar artery", 0.0008), ("Lumbar branch of iliolumbar artery", 0.0008),
    ("Superior gluteal artery", 0.0022), ("Inferior gluteal artery", 0.0018), ("Internal pudendal artery", 0.0015),
    ("Obturator artery", 0.0013), ("Median sacral artery", 0.0008),
    ("Superficial external pudendal artery", 0.0007), ("Deep external pudendal artery", 0.0007),
    ("Deep femoral artery", 0.0030), ("Medial circumflex femoral artery", 0.0017),
    ("Fibular artery", 0.0017), ("Calcaneal branches of fibular artery", 0.0005),
    ("Superficial palmar arch", 0.0011), ("Posterior interosseous artery", 0.0010),
    ("Palmar carpal branch of radial artery", 0.0005),
]
# veins (Z-Anatomy name, radius m), joined onto veins
VEINS = [
    # dural venous sinuses, then the internal jugular up to the sigmoid sinus, then its tributaries
    ("Sigmoid sinus", 0.0040), ("Transverse sinus", 0.0040), ("Superior sagittal sinus", 0.0035),
    ("Straight sinus", 0.0025), ("Inferior sagittal sinus", 0.0012), ("Occipital sinus", 0.0012),
    ("Superior petrosal sinus", 0.0010), ("Inferior petrosal sinus", 0.0012),
    ("Anterior intercavernous sinus", 0.0010), ("Posterior intercavernous sinus", 0.0010),
    ("Internal jugular vein", 0.0045),
    ("External jugular vein", 0.0022), ("Anterior jugular vein", 0.0013),
    ("Retromandibular vein", 0.0019), ("Anterior division of retromandibular vein", 0.0012),
    ("Posterior division of retromandibular vein", 0.0012), ("Common facial vein", 0.0019), ("Facial vein", 0.0014),
    ("Superficial temporal veins", 0.0009), ("Occipital vein", 0.0009), ("Lingual vein", 0.0009),
    ("Superior thyroid vein", 0.0009), ("Vertebral vein", 0.0014),
]
MALE_ONLY = {"Deep artery of penis"}
# vessels the atlas cuts short: only the stretch between (the top of) one vessel and (the bottom
# of) another is added, under the vessel's own name
BRIDGES = {
    "Common carotid artery": ("{side} common carotid artery", "{side} internal carotid artery"),
    "Internal jugular vein": ("{side} internal jugular vein", "{side} sigmoid sinus"),
}


def _chains_end(line: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Indices of the curve's end points (degree 1)."""
    deg = np.bincount(edges.ravel(), minlength=len(line))
    return np.nonzero(deg == 1)[0]


def _pull(line: np.ndarray, at: int, target: np.ndarray, reach: float) -> np.ndarray:
    """Moves point `at` onto target; the correction fades out over `reach` (smoothstep in distance)."""
    d = np.linalg.norm(line - line[at], axis=1) / max(reach, 1e-6)
    w = 1 - np.clip(d, 0, 1) ** 2 * (3 - 2 * np.clip(d, 0, 1))
    return line + w[:, None] * (target - line[at])


def _length(line, edges) -> float:
    return float(np.linalg.norm(line[edges[:, 0]] - line[edges[:, 1]], axis=1).sum())


def _top(x: np.ndarray) -> np.ndarray:
    return x[x[:, 1] > x[:, 1].max() - 0.003].mean(0)


def _bottom(x: np.ndarray) -> np.ndarray:
    return x[x[:, 1] < x[:, 1].min() + 0.003].mean(0)


def _bridge(line, edges, a: np.ndarray, b: np.ndarray):
    """The stretch of a Z-Anatomy vessel between heights a and b (a below b), joined to both:
    the missing part of a vessel the atlas cut short (the common carotid up to the bifurcation,
    the internal jugular up to the jugular foramen)."""
    keep = (line[:, 1] > a[1] - 0.004) & (line[:, 1] < b[1] + 0.004)
    if keep.sum() < 3:
        return None
    idx = np.nonzero(keep)[0]
    remap = np.full(len(line), -1)
    remap[idx] = np.arange(len(idx))
    e = remap[edges]
    e = e[(e >= 0).all(1)]
    seg = line[idx]
    lo, hi = int(np.argmin(seg[:, 1])), int(np.argmax(seg[:, 1]))
    L = _length(seg, e)
    seg = _pull(seg, lo, a, L * 0.9)
    seg = _pull(seg, hi, b, L * 0.9)
    return seg, e


def add_vessels(parts: list[Part], sex: str = "male") -> list[Part]:
    if not (zanatomy.NPZ.exists() and NPZ.exists()):
        print("  (Z-Anatomy vessel export not found: missing arteries skipped)")
        return []
    warp, rep = zanatomy.anchor_warp(zanatomy.anchor_pairs(parts))
    print(f"  Z-Anatomy vessel warp: {rep}")
    bx, bn = zanatomy.surface_samples([p for p in parts if p.system == "skeletal"])
    btree = cKDTree(bx)
    z = np.load(NPZ)
    have = {p.name.lower() for p in parts}
    by_name = {p.name.lower(): p for p in parts}
    # joints for the proximal ends: the atlas's vessel walls, then each vessel added
    def walls(system):
        return [np.vstack([p.positions[:: max(1, len(p.positions) // 400)] for p in parts if p.system == system]).astype(np.float64)]
    targets_of = {"arterial": walls("arterial"), "venous": walls("venous")}
    out = []
    for base, radius, system in [(b, r, "arterial") for b, r in VESSELS] + [(b, r, "venous") for b, r in VEINS]:
        targets = targets_of[system]
        low = base[:1].lower() + base[1:]
        for side, suf in (("Left", ".l"), ("Right", ".r"), (None, "")):
            # "Facial artery.l", or "Left common carotid artery"
            n = next((c for c in ([base + suf, f"{side} {low}"] if side else [base]) if "v|" + c in z.files), None)
            if n is None:
                continue
            name = f"{side} {base[:1].lower() + base[1:]}" if side else base
            if base in MALE_ONLY and sex != "male":
                continue
            src = zanatomy._to_y_up(z["v|" + n])
            edges = z["e|" + n]
            line = src + zanatomy._smooth_along(warp(src) - src, edges)
            if base in BRIDGES:
                lo_name, hi_name = (x.format(side=side).lower() for x in BRIDGES[base])
                lo = by_name.get(lo_name) or next((q for q in out if q.name.lower() == lo_name), None)
                hi = by_name.get(hi_name) or next((q for q in out if q.name.lower() == hi_name), None)
                if lo is None or hi is None:
                    continue
                a, b = _top(lo.positions), _bottom(hi.positions)
                if b[1] - a[1] < 0.01:      # nothing missing
                    continue
                r = _bridge(line, edges, a, b)
                if r is None:
                    continue
                line, edges = r
            else:
                if name.lower() in have:
                    continue
                # proximal end: the end nearest an artery already there
                ends = _chains_end(line, edges)
                if len(ends):
                    T = np.vstack(targets)
                    tt = cKDTree(T)
                    d, j = tt.query(line[ends])
                    k = int(np.argmin(d))
                    if d[k] < 0.02:
                        line = _pull(line, int(ends[k]), T[j[k]], min(0.05, 0.6 * _length(line, edges)))
            line = zanatomy._line_out_of_bone(line, edges, radius + 0.0008, btree, bx, bn)
            v, tri = zanatomy._tubes(line, edges, radius)
            if len(tri) == 0:
                continue
            pos = v.astype(np.float32)
            have.add(name.lower())
            targets.append(line.astype(np.float64))
            out.append(Part(id="ZAV_" + re.sub(r"\W+", "_", n), name=name, system=system, positions=pos,
                            normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                            info={"concepts": ["artery" if system == "arterial" else "vein"], "src": "zanat_vessels"}))
    na = sum(p.system == "arterial" for p in out)
    print(f"  Z-Anatomy vessels: {na} arteries, {len(out) - na} veins added")
    return out
