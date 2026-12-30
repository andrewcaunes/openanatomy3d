"""Visceral organs the BodyParts3D-based atlas lacks (lungs, thyroid gland), from
Z-Anatomy (CC BY-SA 4.0), exported once with
`blender -b Startup.blend --python pipeline/zanatomy_viscera_export.py -- .cache/dl/zanat/viscera.npz`.

Z-Anatomy derives from BodyParts3D, so a similarity transform plus a small smooth residual
field brings each organ into place: per organ group, the Z-Anatomy bones, cartilages, organs and
muscles around it (ribs, vertebrae, sternum, trachea, laryngeal cartilages, neck muscles...)
are matched onto their atlas counterparts (similarity ICP), the leftover offsets of those
anchors are interpolated (3 cm Gaussian) to carry the organ the last millimetres, and finally
the organ is pushed out of the bones it touches.

Not taken: Z-Anatomy's nasopharynx / oropharynx / laryngopharynx are coarse region volumes (the
oropharynx reaches into the mouth, the laryngopharynx runs through the thyroid cartilage); the
pharynx is shown by its muscular wall (constrictors...), which BodyParts3D has.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

import zanatomy
from common import ROOT, Part, orient_outward, vertex_normals

NPZ = ROOT / ".cache" / "dl" / "zanat" / "viscera.npz"
SOURCE = {
    "name": "Z-Anatomy (lungs, thyroid gland), by Gauthier Kervyn and Marcin Zielinski",
    "url": "https://github.com/Z-Anatomy/Models-of-human-anatomy",
    "license": "CC BY-SA 4.0",
}
# Z-Anatomy object -> (name, system, group). Organs of one group share one fit, so that they
# keep fitting each other (the five lung lobes).
TARGETS = {
    "Superior lobe of left lung": ("Superior lobe of left lung", "respiratory", "lungs"),
    "Inferior lobe of left lung": ("Inferior lobe of left lung", "respiratory", "lungs"),
    "Superior lobe of right lung": ("Superior lobe of right lung", "respiratory", "lungs"),
    "Middle lobe of right lung": ("Middle lobe of right lung", "respiratory", "lungs"),
    "Inferior lobe of right lung": ("Inferior lobe of right lung", "respiratory", "lungs"),
    "Thyroid gland": ("Thyroid gland", "endocrine", "thyroid"),
}
CONCEPTS = {"lungs": ["lung", "respiratory system"], "thyroid": ["endocrine gland", "neck"]}
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
       "eleventh", "twelfth"]
VERT = {"C": "cervical", "T": "thoracic", "L": "lumbar"}


def _atlas_name(n: str) -> str:
    """Z-Anatomy object name -> BodyParts3D (atlas) name, for the anchors."""
    m = re.match(r"^Vertebra ([CTL])(\d+)$", n)
    if m:
        return f"{ORD[int(m.group(2)) - 1]} {VERT[m.group(1)]} vertebra"
    side = ""
    m = re.match(r"(.*)\.(l|r)$", n)
    if m:
        n, side = m.group(1), ("left " if m.group(2) == "l" else "right ")
    m = re.match(r"^Costal cartilage of (\w+) rib$", n)
    if m:
        return f"{side}{m.group(1)} costal cartilage"
    n = {"Manubrium of sternum": "Manubrium"}.get(n, n)
    return side + n.lower()


def _liver(parts: list[Part]) -> Part | None:
    seg = [p for p in parts if re.search(r"hepatovenous segment|caudate lobe of liver", p.name, re.I)]
    if not seg:
        return None
    return Part(id="liver", name="liver", system="digestive",
                positions=np.vstack([p.positions for p in seg]), normals=np.vstack([p.normals for p in seg]),
                indices=np.zeros(0, np.uint32))


def _out_of_bone(v: np.ndarray, tri: np.ndarray, bones: list[Part], clearance: float = 0.0015) -> np.ndarray:
    """Moves the organ surface out of the bones it overlaps (lungs into the ribs): vertices
    inside a bone (ray-parity test on the bone mesh) go inward along the organ's own normal by
    their distance to the bone surface plus `clearance`, and the displacement is relaxed over the
    surface so it stays smooth. (Pushing along the nearest bone normal, as for the muscles,
    leaves spikes on a large smooth organ.)"""
    import trimesh
    from hypertrophy import smooth_field
    _, wid, inv = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    wv = v[wid].astype(np.float64)
    wtri = inv[tri].ravel().astype(np.uint32)
    lo, hi = wv.min(0) - 0.01, wv.max(0) + 0.01
    near = [b for b in bones if np.all(b.positions.max(0) > lo) and np.all(b.positions.min(0) < hi)]
    if not near:
        return v
    meshes = [(trimesh.Trimesh(b.positions.astype(np.float64), b.indices.reshape(-1, 3), process=False),
               b.positions.min(0), b.positions.max(0)) for b in near]
    btree = cKDTree(np.vstack([b.positions for b in near]))
    for _ in range(4):
        ins = np.zeros(len(wv), bool)
        for m, blo, bhi in meshes:
            sel = np.nonzero(np.all((wv > blo) & (wv < bhi), 1))[0]
            if len(sel):
                ins[sel[m.contains(wv[sel])]] = True
        if not ins.any():
            break
        nrm = vertex_normals(wv.astype(np.float32), wtri).astype(np.float64)
        d, _ = btree.query(wv[ins], workers=-1)
        disp = np.zeros_like(wv)
        disp[ins] = -nrm[ins] * (d + clearance)[:, None]
        for _ in range(4):
            sm = smooth_field(disp.astype(np.float32), wtri, 10).astype(np.float64)
            disp = np.where(ins[:, None], disp, sm)
        disp = smooth_field(disp.astype(np.float32), wtri, 4).astype(np.float64)   # no kink at the rim
        wv = wv + disp
    return wv[inv]


def _lower_thyroid(out: list[Part], by: dict[str, Part]) -> None:
    """Z-Anatomy's thyroid gland wraps the thyroid cartilage, its isthmus at the cricoid: about 2 cm
    too high. The isthmus lies over tracheal rings 2-4, the lobes from the thyroid cartilage's
    oblique line to the 6th ring: the gland's middle goes 6 mm above the cricoid's lower border
    (checked: then clear of the trachea and oesophagus, upper poles halfway up the thyroid cartilage)."""
    cric = by.get("cricoid cartilage")
    for p in out:
        if p.name != "Thyroid gland" or cric is None:
            continue
        y = p.positions[:, 1]
        dy = float(cric.positions[:, 1].min()) + 0.006 - float(y.min() + y.max()) / 2
        if dy < -0.004:
            p.positions = (p.positions + np.array([0.0, max(dy, -0.03), 0.0], np.float32)).astype(np.float32)
            print(f"  thyroid gland lowered {-dy*1000:.0f} mm onto the trachea")


def add_viscera(parts: list[Part]) -> list[Part]:
    if not NPZ.exists():
        print("  (Z-Anatomy viscera export not found: lungs, thyroid gland skipped)")
        return []
    z = np.load(NPZ)
    zm = np.load(zanatomy.NPZ) if zanatomy.NPZ.exists() else None
    have = {p.name.lower() for p in parts}
    by = {p.name.lower(): p for p in parts}
    liver = _liver(parts)
    # anchor pairs (Z-Anatomy points, atlas part): bones, cartilages, organs, then muscles
    pairs: list[tuple[str, np.ndarray, Part]] = []
    for n in sorted({k[2:] for k in z.files if k.startswith("v|")}):
        if n in TARGETS:
            continue
        an = _atlas_name(n)
        q = liver if an == "liver" else by.get(an)
        if q is not None and len(q.positions) >= 20:
            pairs.append((n, zanatomy._to_y_up(z["v|" + n]), q))
    if zm is not None:
        bp = {zanatomy._key(p.name): p for p in parts if p.system in ("muscular", "respiratory")}
        for n in sorted({k[2:] for k in zm.files if k.startswith("v|")}):
            q = bp.get(zanatomy._key(n))
            if q is not None and not str(zm["s|" + n]).startswith("1"):
                pairs.append((n, zanatomy._to_y_up(zm["v|" + n]), q))
    if len(pairs) < 3:
        return []
    # global similarity (only to choose the neighbours of each organ)
    S = np.vstack([v[::5] for _, v, _ in pairs])
    D = np.vstack([q.positions for _, _, q in pairs]).astype(np.float64)
    tree = cKDTree(D)
    s, R, t = 1.0, np.eye(3), D.mean(0) - S.mean(0)
    for _ in range(40):
        d, j = tree.query(s * S @ R.T + t, workers=-1)
        keep = d < np.percentile(d, 80)
        s, R, t = zanatomy._similarity(S[keep], D[j[keep]])
    G = lambda v: s * v @ R.T + t
    zg = [G(v) for _, v, _ in pairs]
    bones = [p for p in parts if p.system == "skeletal"]
    out = []
    groups = sorted({g for _, _, g in TARGETS.values()})
    for grp in groups:
        names = [n for n, (nm, _, g) in TARGETS.items() if g == grp and "v|" + n in z.files and nm.lower() not in have]
        if not names:
            continue
        V0 = [G(zanatomy._to_y_up(z["v|" + n])) for n in names]
        vt = cKDTree(np.vstack(V0))
        reach = 0.04 if grp == "lungs" else 0.03
        anc = [i for i, v in enumerate(zg) if vt.query(v[::7])[0].min() < reach]
        if len(anc) < 3:
            print(f"  Z-Anatomy viscera {grp}: only {len(anc)} anchors, skipped")
            continue
        S_ = [zg[i][::2] for i in anc]
        trees = [cKDTree(pairs[i][2].positions.astype(np.float64)) for i in anc]
        Ds = [pairs[i][2].positions.astype(np.float64) for i in anc]

        def match(Xs):
            J, dd = [], []
            for x, tr, d_ in zip(Xs, trees, Ds):
                dist, jj = tr.query(x, workers=-1)
                J.append(d_[jj])
                dd.append(dist)
            return np.vstack(J), np.concatenate(dd)
        Sall = np.vstack(S_)
        ls, lR, lt = 1.0, np.eye(3), np.zeros(3)
        for _ in range(30):
            Xs = [ls * x @ lR.T + lt for x in S_]
            J, dd = match(Xs)
            keep = dd < np.percentile(dd, 85)
            ls, lR, lt = zanatomy._similarity(Sall[keep], J[keep])
        Xs = [ls * x @ lR.T + lt for x in S_]
        J, dd = match(Xs)
        X = np.vstack(Xs)
        ok = dd < 0.02          # residuals of matched points only (no wild nearest-point jumps)
        X, OFF = X[ok], (J - X)[ok]
        ftree = cKDTree(X)
        print(f"  Z-Anatomy viscera {grp}: {len(anc)} anchors "
              f"({', '.join(sorted({pairs[i][2].name for i in anc})[:6])}...), "
              f"scale {s*ls:.3f}, residual {np.median(dd)*1000:.1f} mm")
        for n, v0 in zip(names, V0):
            nm, system, _ = TARGETS[n]
            w = ls * v0 @ lR.T + lt
            dk, jk = ftree.query(w, k=64, workers=-1)
            g = np.exp(-(dk / 0.03) ** 2) + 1e-12
            v = w + (OFF[jk] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
            tri = z["t|" + n].astype(np.int64).copy()
            v = _out_of_bone(v, tri, bones)
            pos = v.astype(np.float32)
            p = Part(id="ZV_" + re.sub(r"\W+", "_", n), name=nm, system=system, positions=pos,
                     normals=vertex_normals(pos, tri.ravel()), indices=tri.ravel().astype(np.uint32),
                     info={"concepts": CONCEPTS.get(grp, [])})
            # the source winding is inconsistent between objects: closed pieces wind outward,
            # open sheets face away from the organ's centre
            if orient_outward(p) == 0:
                a_, b_, c_ = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
                fn = np.cross(b_ - a_, c_ - a_)
                if np.einsum("ij,ij->i", fn, (a_ + b_ + c_) / 3 - pos.mean(0)).sum() < 0:
                    p.indices = tri[:, [0, 2, 1]].ravel().astype(np.uint32)
                    p.normals = vertex_normals(pos, p.indices)
            out.append(p)
            have.add(nm.lower())
    _lower_thyroid(out, by)
    print(f"  Z-Anatomy viscera: added {len(out)} organs")
    return out
