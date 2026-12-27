"""MakeHuman (CC0) body surface, fitted onto the BodyParts3D anatomy.

BodyParts3D's own skin is a coarse 23k-vertex scan with crumples; MakeHuman's base mesh is an
artist-made, animation-grade body with UVs, CC0 skin textures and CC0 shape targets (muscle /
weight), which give us a natural bodybuilder shape. Steps:

1. load base.obj (body group only) and apply macro targets (sex, young, average build);
2. pose it with the MakeHuman skeleton + weights (linear blend skinning) so that its limbs follow
   the BodyParts3D bones (anatomical position, palms forward);
3. non-rigid ICP: Laplacian-regularised fit onto the BodyParts3D outer skin, so the body encloses
   the anatomy (keeps MakeHuman's surface detail, ignores the scan's crumples);
4. muscularity morph = MakeHuman maxmuscle-minweight target, carried through the same skinning;
5. one Catmull-Clark subdivision (a linear operator, applied to positions and morphs alike).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import ROOT, SOURCES, Part, vertex_normals

MH = SOURCES / "mh" / "makehuman" / "data"
ASSETS = ROOT / ".cache" / "dl" / "mh_assets"


# ------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------
@dataclass
class Obj:
    v: np.ndarray                       # (N,3) float64
    vt: np.ndarray                      # (M,2)
    faces: list[list[int]]              # vertex indices per face (quads mostly)
    faces_uv: list[list[int]]
    groups: list[str]                   # group of each face


def load_obj(path: Path) -> Obj:
    v, vt, faces, fuv, groups = [], [], [], [], []
    g = ""
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("g "):
            g = line.split()[1]
        elif line.startswith("f "):
            idx = [t.split("/") for t in line.split()[1:]]
            faces.append([int(t[0]) - 1 for t in idx])
            fuv.append([int(t[1]) - 1 if len(t) > 1 and t[1] else -1 for t in idx])
            groups.append(g)
    return Obj(np.array(v), np.array(vt), faces, fuv, groups)


def load_target(name: str, n: int) -> np.ndarray:
    path = MH / "targets" / "macrodetails" / f"{name}.target"
    d = np.zeros((n, 3))
    for line in path.read_text().splitlines():
        if not line or line[0] == "#":
            continue
        a = line.split()
        d[int(a[0])] = [float(a[1]), float(a[2]), float(a[3])]
    return d


@dataclass
class Body:
    pos: np.ndarray                       # (n,3) metres, posed + fitted, base resolution
    faces: list[list[int]]                # body faces (indices into pos)
    faces_uv: list[list[int]]
    uv: np.ndarray
    morph: np.ndarray                     # muscularity (+1) displacement
    morph_neg: np.ndarray                 # skinny (-1) displacement
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------
# skeleton & skinning
# ------------------------------------------------------------------------------------------
@lru_cache(None)
def _skeleton():
    skel = json.loads((MH / "rigs" / "default.mhskel").read_text())
    weights = json.loads((MH / "rigs" / "default_weights.mhw").read_text())["weights"]
    return skel, weights


def joint_positions(v: np.ndarray) -> dict[str, np.ndarray]:
    skel, _ = _skeleton()
    return {k: v[np.asarray(ix)].mean(0) for k, ix in skel["joints"].items()}


def bone_order() -> list[str]:
    skel, _ = _skeleton()
    bones = skel["bones"]
    order, seen = [], set()

    def visit(b):
        if b in seen:
            return
        p = bones[b]["parent"]
        if p:
            visit(p)
        seen.add(b)
        order.append(b)

    for b in bones:
        visit(b)
    return order


def weight_matrix(n: int) -> tuple[list[str], sp.csr_matrix]:
    _, weights = _skeleton()
    names = bone_order()
    col = {b: i for i, b in enumerate(names)}
    r, c, w = [], [], []
    for b, lst in weights.items():
        for vi, wt in lst:
            if vi < n:
                r.append(vi), c.append(col[b]), w.append(wt)
    W = sp.csr_matrix((w, (r, c)), shape=(n, len(names)))
    s = np.asarray(W.sum(1)).ravel()
    s[s == 0] = 1
    return names, sp.diags(1 / s) @ W


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def align_frame(d0, s0, d1, s1) -> np.ndarray:
    """Rotation taking direction d0 to d1 and, around it, side vector s0 to s1."""
    R = rot_between(d0, d1)
    d1 = d1 / np.linalg.norm(d1)
    a = R @ s0
    a -= d1 * np.dot(a, d1)
    b = s1 - d1 * np.dot(s1, d1)
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return R
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    ang = np.arctan2(np.dot(np.cross(a, b), d1), np.dot(a, b))
    return Rotation.from_rotvec(d1 * ang).as_matrix() @ R


def skin(v: np.ndarray, W: sp.csr_matrix, names: list[str], M: dict[str, np.ndarray]) -> np.ndarray:
    """Linear blend skinning with 3x4 matrices M[bone]."""
    out = np.zeros_like(v)
    hom = np.c_[v, np.ones(len(v))]
    Wc = W.tocsc()
    for j, b in enumerate(names):
        col = Wc.getcol(j)
        if col.nnz == 0:
            continue
        ix = col.indices
        out[ix] += col.data[:, None] * (hom[ix] @ M[b].T)
    return out


def skin_vectors(d: np.ndarray, W: sp.csr_matrix, names: list[str], M: dict[str, np.ndarray]) -> np.ndarray:
    out = np.zeros_like(d)
    Wc = W.tocsc()
    for j, b in enumerate(names):
        col = Wc.getcol(j)
        if col.nnz:
            ix = col.indices
            out[ix] += col.data[:, None] * (d[ix] @ M[b][:, :3].T)
    return out


# ------------------------------------------------------------------------------------------
# BodyParts3D landmarks
# ------------------------------------------------------------------------------------------
def _by_name(parts: list[Part]) -> dict[str, Part]:
    return {p.name.lower(): p for p in parts}


def _ends(pts: np.ndarray, up_hint=np.array([0, 1, 0.0]), frac=0.06):
    """Centroids of the two ends of an elongated bone (first = the one along up_hint)."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0] if np.dot(vt[0], up_hint) >= 0 else -vt[0]
    t = (pts - c) @ ax
    lo, hi = np.quantile(t, [frac, 1 - frac])
    return pts[t >= hi].mean(0), pts[t <= lo].mean(0)


def landmarks(parts: list[Part]) -> dict[str, np.ndarray]:
    P = _by_name(parts)
    L: dict[str, np.ndarray] = {}

    def pts(name):
        p = P.get(name.lower())
        return None if p is None else p.positions.astype(np.float64)

    for side in ("right", "left"):
        q = pts(f"{side} lens")
        if q is not None:
            L[f"eye.{side[0].upper()}"] = q.mean(0) - np.array([0, 0, 0.011])   # eyeball centre
    sk = pts("skin")
    if sk is not None:
        L["top"] = sk[np.argmax(sk[:, 1])]
    for side, sgn in (("right", -1), ("left", 1)):
        s = side[0].upper()
        hum = pts(f"{side} humerus")
        rad, uln = pts(f"{side} radius"), pts(f"{side} ulna")
        fem, tib = pts(f"{side} femur"), pts(f"{side} tibia")
        if hum is None or fem is None:
            continue
        top, bot = _ends(hum)
        # humeral head: top cap, pulled medially (the head faces the scapula)
        cap = hum[hum[:, 1] > top[1] - 0.03]
        L[f"shoulder.{s}"] = cap.mean(0)
        rtop, rbot = _ends(rad)
        utop, ubot = _ends(uln)
        L[f"elbow.{s}"] = (bot + 0.5 * (rtop + utop)) / 2
        L[f"wrist.{s}"] = 0.5 * (rbot + ubot)
        L[f"radial.{s}"] = rbot                       # thumb side of the wrist
        mc = {}
        for i, nm in enumerate(["first", "second", "third", "fourth", "fifth"], 1):
            q = pts(f"{side} {nm} metacarpal bone")
            if q is not None:
                mc[i] = _ends(q, up_hint=np.array([0, 1.0, 0]))  # (proximal, distal) for hanging hand
        if 3 in mc:
            L[f"mcp3.{s}"] = mc[3][1]
        if 2 in mc and 5 in mc:
            L[f"mcp2.{s}"], L[f"mcp5.{s}"] = mc[2][1], mc[5][1]
        for i in range(1, 6):
            if i in mc:
                L[f"mc{i}base.{s}"], L[f"mc{i}head.{s}"] = mc[i]
        # fingers: tip = lowest point of the finger's distal phalanx
        for i, nm in enumerate(["thumb", "index finger", "middle finger", "ring finger", "little finger"], 1):
            q = pts(f"distal phalanx of {side} {nm}")
            if q is not None:
                L[f"tip{i}.{s}"] = q[np.argmin(q[:, 1])] if i > 1 else _ends(q)[1]
        ftop, fbot = _ends(fem)
        headreg = fem[fem[:, 1] > ftop[1] - 0.06]
        med = headreg[np.abs(headreg[:, 0]) < np.median(np.abs(headreg[:, 0]))]
        L[f"hip.{s}"] = med.mean(0)
        ttop, tbot = _ends(tib)
        L[f"knee.{s}"] = 0.5 * (fbot + ttop)
        tal = pts(f"{side} talus")
        L[f"ankle.{s}"] = tal.mean(0) if tal is not None else tbot
        mt = pts(f"{side} second metatarsal bone")
        if mt is None:
            mt = pts(f"{side} first metatarsal bone")
        if mt is not None:
            L[f"mtp.{s}"] = mt[np.argmax(mt[:, 2])]
        cal = pts(f"{side} calcaneus")
        if cal is not None:
            L[f"heel.{s}"] = cal[np.argmin(cal[:, 2])]
    return L


# ------------------------------------------------------------------------------------------
# posing
# ------------------------------------------------------------------------------------------
def _stretch(d: np.ndarray, k: float) -> np.ndarray:
    """Linear map scaling by k along direction d only."""
    u = d / np.linalg.norm(d)
    k = float(np.clip(k, 0.8, 1.4))
    return np.eye(3) + (k - 1.0) * np.outer(u, u)


def pose(v: np.ndarray, L: dict[str, np.ndarray]):
    """Returns (bone matrices, posed vertices, J) aligning the MakeHuman skeleton to landmarks."""
    J = joint_positions(v)
    skel, _ = _skeleton()
    bones = skel["bones"]
    names = bone_order()
    W = weight_matrix(len(v))[1]
    H = lambda b: J[bones[b]["head"]]
    T = lambda b: J[bones[b]["tail"]]

    targets: dict[str, tuple] = {}          # bone -> (head_target or None, R)
    for s in ("L", "R"):
        if f"shoulder.{s}" not in L:
            continue
        sh, el, wr = L[f"shoulder.{s}"], L[f"elbow.{s}"], L[f"wrist.{s}"]
        # MakeHuman .L is the character's left = +x
        for b in (f"upperarm01.{s}", f"upperarm02.{s}"):
            targets[b] = rot_between(T(f"upperarm02.{s}") - H(f"upperarm01.{s}"), el - sh)
        # forearm with roll: radius side of wrist defines palm orientation
        d0 = T(f"lowerarm02.{s}") - H(f"lowerarm01.{s}")
        side0 = J[bones[f"finger1-1.{s}"]["head"]] - J[bones[f"finger5-1.{s}"]["head"]]
        side1 = L[f"radial.{s}"] - L[f"wrist.{s}"] if f"mcp2.{s}" not in L else L[f"mcp2.{s}"] - L[f"mcp5.{s}"]
        Rf = align_frame(d0, side0, wr - el, side1)
        targets[f"lowerarm01.{s}"] = rot_between(d0, wr - el)
        targets[f"lowerarm02.{s}"] = Rf
        if f"mcp3.{s}" in L:
            hd0 = J[bones[f"finger3-1.{s}"]["head"]] - H(f"wrist.{s}")
            targets[f"wrist.{s}"] = align_frame(hd0, side0, L[f"mcp3.{s}"] - wr, side1) @ \
                _stretch(hd0, np.linalg.norm(L[f"mcp3.{s}"] - wr) / np.linalg.norm(hd0))
            # fingers: each finger straight from its knuckle toward its tip
            for i in range(1, 6):
                tip = L.get(f"tip{i}.{s}")
                if tip is None:
                    continue
                f1 = f"finger{i}-1.{s}"
                base = L.get(f"mc{i}head.{s}") if i > 1 else L.get(f"mc1head.{s}")
                if base is None:
                    continue
                d_rest = T(f"finger{i}-3.{s}") - H(f1)
                Rg = align_frame(d_rest, side0, tip - base, side1)
                # stretch the finger along its axis to the bones' length (+ the pad beyond the
                # distal phalanx), measured from the knuckle the palm stretch brings it to
                Rg = Rg @ _stretch(d_rest, (np.linalg.norm(tip - base) + 0.005) / np.linalg.norm(d_rest))
                for k in (1, 2, 3):
                    targets[f"finger{i}-{k}.{s}"] = Rg
            if f"mc1head.{s}" in L:
                targets[f"metacarpal1.{s}"] = align_frame(
                    T(f"metacarpal1.{s}") - H(f"metacarpal1.{s}"), side0,
                    L[f"mc1head.{s}"] - L[f"mc1base.{s}"], side1)
        hp, kn, an = L[f"hip.{s}"], L[f"knee.{s}"], L[f"ankle.{s}"]
        for b in (f"upperleg01.{s}", f"upperleg02.{s}"):
            targets[b] = rot_between(T(f"upperleg02.{s}") - H(f"upperleg01.{s}"), kn - hp)
        for b in (f"lowerleg01.{s}", f"lowerleg02.{s}"):
            targets[b] = rot_between(T(f"lowerleg02.{s}") - H(f"lowerleg01.{s}"), an - kn)
        if f"mtp.{s}" in L:
            targets[f"foot.{s}"] = rot_between(T(f"foot.{s}") - H(f"foot.{s}"), L[f"mtp.{s}"] - an)

    linear: dict[str, np.ndarray] = {}
    if "eye.L" in L and "eye.R" in L:
        e0 = 0.5 * (J["eye.L____head"] + J["eye.R____head"])
        e1 = 0.5 * (L["eye.L"] + L["eye.R"])
        top0 = v[np.argmax(v[:, 1])]
        r_eye = np.linalg.norm(L["eye.L"] - L["eye.R"]) / np.linalg.norm(J["eye.L____head"] - J["eye.R____head"])
        r_top = (L["top"][1] - e1[1]) / (top0[1] - e0[1]) if "top" in L else r_eye
        sc = float(np.clip(0.5 * (r_eye + r_top), 0.8, 1.25))
        # bring the head forward/back by flexing the neck (pitch about x), not by shearing it
        n0 = H("neck01")
        a0 = np.arctan2(e0[2] - n0[2], e0[1] - n0[1])
        a1 = np.arctan2(e1[2] - n0[2], e1[1] - n0[1])
        th = float(np.clip(a1 - a0, -0.5, 0.5))
        Rx = lambda t: Rotation.from_rotvec([t, 0, 0]).as_matrix()
        for k, b in enumerate(("neck01", "neck02", "neck03"), 1):
            if b in bones:
                targets[b] = Rx(th * k / 3)
        Rh = Rx(th)
        linear["head"] = (sc * Rh, e1 - sc * Rh @ e0)

    # anchor heads: shoulders, elbows, wrists, hips, knees, ankles at the BP3D joints
    anchor = {}
    for s in ("L", "R"):
        if f"shoulder.{s}" not in L:
            continue
        anchor[f"upperarm01.{s}"] = L[f"shoulder.{s}"]
        anchor[f"lowerarm01.{s}"] = L[f"elbow.{s}"]
        anchor[f"wrist.{s}"] = L[f"wrist.{s}"]
        anchor[f"upperleg01.{s}"] = L[f"hip.{s}"]
        anchor[f"lowerleg01.{s}"] = L[f"knee.{s}"]
        anchor[f"foot.{s}"] = L[f"ankle.{s}"]

    M: dict[str, np.ndarray] = {}
    G: dict[str, np.ndarray] = {}            # global linear part per bone
    for b in names:
        par = bones[b]["parent"]
        Rp = G[par] if par else np.eye(3)
        if b in linear:
            G[b] = linear[b][0]
            M[b] = np.c_[linear[b][0], linear[b][1]]
            continue
        R = targets.get(b, Rp)
        h0 = H(b)
        if b in anchor:
            h1 = anchor[b]
        elif par:
            h1 = M[par][:, :3] @ h0 + M[par][:, 3]
        else:
            h1 = h0
        G[b] = R
        M[b] = np.c_[R, h1 - R @ h0]
    names_w, W = weight_matrix(len(v))
    return M, skin(v, W, names_w, M), W, names_w


# ------------------------------------------------------------------------------------------
# mesh operators
# ------------------------------------------------------------------------------------------
def tri_faces(faces: list[list[int]]) -> np.ndarray:
    out = []
    for f in faces:
        for k in range(1, len(f) - 1):
            out.append([f[0], f[k], f[k + 1]])
    return np.asarray(out, dtype=np.int64)


def uniform_laplacian(n: int, tris: np.ndarray) -> sp.csr_matrix:
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A.data[:] = 1
    d = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.ones(n)) - sp.diags(1 / np.maximum(d, 1)) @ A


def nonrigid_fit(v, tris, target_pts, target_nrm, anchors=None, iters=6, w_data=(0.3, 0.6, 1.0, 1.5, 2.0, 2.5),
                 max_dist=0.06, keep=None, nodata=None, prior=None, wscale=None):
    """Laplacian-regularised ICP: min |L(x - v)|^2 * k + sum w|x_i - c_i|^2 (+ anchors)."""
    n = len(v)
    Lp = uniform_laplacian(n, tris)
    delta = Lp @ v
    tree = cKDTree(target_pts)
    x = v.copy()
    for it in range(iters):
        nrm = vertex_normals(x.astype(np.float32), tris.astype(np.uint32)).astype(np.float64)
        d, j = tree.query(x, k=8, workers=-1)
        # pick the nearest candidate whose normal agrees (skips the inner skin layer)
        ok = np.einsum("nkc,nc->nk", target_nrm[j], nrm) > 0.3
        first = np.where(ok.any(1), ok.argmax(1), -1)
        valid = (first >= 0)
        jj = j[np.arange(n), np.maximum(first, 0)]
        dd = d[np.arange(n), np.maximum(first, 0)]
        valid &= dd < max_dist
        if keep is not None:
            valid &= ~keep
        if nodata is not None:
            valid &= ~nodata
        c = target_pts[jj]
        # point-to-plane correspondence: project onto the target tangent plane
        tn = target_nrm[jj]
        c = x - tn * np.einsum("nc,nc->n", x - c, tn)[:, None]
        wd = w_data[min(it, len(w_data) - 1)]
        w = np.where(valid, wd, 0.0)
        if wscale is not None:
            w = w * wscale
        rows = [Lp]
        rhs = [delta]
        rows.append(sp.diags(w))
        rhs.append(w[:, None] * c)
        if anchors is not None:
            ai, ap, aw = anchors
            A = sp.csr_matrix((np.full(len(ai), aw), (np.arange(len(ai)), ai)), shape=(len(ai), n))
            rows.append(A)
            rhs.append(aw * ap)
        if prior is not None:
            rows.append(sp.diags(prior))
            rhs.append(prior[:, None] * v)
        if keep is not None:
            kw = np.where(keep, 5.0, 0.0)
            rows.append(sp.diags(kw))
            rhs.append(kw[:, None] * v)
        A = sp.vstack(rows).tocsc()
        b = np.vstack(rhs)
        AtA = (A.T @ A).tocsc()
        solve = spla.factorized(AtA)
        Atb = A.T @ b
        x = np.column_stack([solve(Atb[:, k]) for k in range(3)])
    return x


def catmull_clark(faces: list[list[int]], n: int, boundary_fixed=False):
    """One Catmull-Clark step as a sparse linear operator S (new_n x n) plus the new quads."""
    edges: dict[tuple[int, int], int] = {}
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            key = (a, b) if a < b else (b, a)
            edge_faces.setdefault(key, []).append(fi)
    nf = len(faces)
    fp0 = n
    ep0 = n + nf
    for i, key in enumerate(edge_faces):
        edges[key] = ep0 + i
    N = ep0 + len(edges)
    rows, cols, vals = [], [], []

    def add(r, c, w):
        rows.append(r), cols.append(c), vals.append(w)

    # face points
    for fi, f in enumerate(faces):
        for a in f:
            add(fp0 + fi, a, 1 / len(f))
    S_face = None
    # edge points: (a + b + fa + fb) / 4 (interior), midpoint on boundary
    face_rows = {}
    for key, ix in edges.items():
        fs = edge_faces[key]
        a, b = key
        if len(fs) == 2:
            add(ix, a, 0.25), add(ix, b, 0.25)
            for fi in fs:
                for c in faces[fi]:
                    add(ix, c, 0.25 / len(faces[fi]))
        else:
            add(ix, a, 0.5), add(ix, b, 0.5)
    # vertex points
    v_faces: dict[int, list[int]] = {}
    v_edges: dict[int, list[tuple[int, int]]] = {}
    for fi, f in enumerate(faces):
        for a in f:
            v_faces.setdefault(a, []).append(fi)
    for key in edges:
        for a in key:
            v_edges.setdefault(a, []).append(key)
    for vi in range(n):
        fs = v_faces.get(vi)
        if not fs:
            add(vi, vi, 1.0)
            continue
        es = v_edges[vi]
        bnd = [e for e in es if len(edge_faces[e]) == 1]
        if bnd:
            if boundary_fixed or len(bnd) != 2:
                add(vi, vi, 1.0)
            else:
                add(vi, vi, 0.75)
                for e in bnd:
                    o = e[0] if e[1] == vi else e[1]
                    add(vi, o, 0.125)
            continue
        k = len(fs)
        # (F + 2R + (k-3)P) / k, F = avg face points, R = avg edge midpoints
        add(vi, vi, (k - 3) / k)
        for fi in fs:
            for c in faces[fi]:
                add(vi, c, (1 / k) * (1 / k) / len(faces[fi]))
        for e in es:
            for c in e:
                add(vi, c, (2 / k) * (1 / len(es)) * 0.5)
    S = sp.csr_matrix((vals, (rows, cols)), shape=(N, n))
    quads = []
    for fi, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            a = f[k]
            e_next = edges[tuple(sorted((a, f[(k + 1) % m])))]
            e_prev = edges[tuple(sorted((f[k - 1], a)))]
            quads.append([a, e_next, fp0 + fi, e_prev])
    return S, quads, edges


def subdivide_uv(faces_uv: list[list[int]], uv: np.ndarray):
    """Linear (bilinear) subdivision of the UV layout with the same face/edge structure."""
    S, quads, _ = catmull_clark(faces_uv, len(uv), boundary_fixed=True)
    # replace smoothing by plain midpoints for UVs (keeps seams and texture placement exact)
    nf = len(faces_uv)
    n = len(uv)
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i), cols.append(i), vals.append(1.0)
    for fi, f in enumerate(faces_uv):
        for a in f:
            rows.append(n + fi), cols.append(a), vals.append(1 / len(f))
    edges = {}
    for f in faces_uv:
        for k in range(len(f)):
            key = tuple(sorted((f[k], f[(k + 1) % len(f)])))
            edges.setdefault(key, None)
    for i, key in enumerate(edges):
        for a in key:
            rows.append(n + nf + i), cols.append(a), vals.append(0.5)
    S2 = sp.csr_matrix((vals, (rows, cols)), shape=(n + nf + len(edges), n))
    return S2 @ uv, quads


# ------------------------------------------------------------------------------------------
# main entry
# ------------------------------------------------------------------------------------------
def face_landmarks(pts: np.ndarray, L: dict) -> dict[str, tuple[int, np.ndarray]]:
    """Nose tip, lips, chin and ears, by simple extremal rules relative to the eyes."""
    if "eye.L" not in L:
        return {}
    eL, eR = L["eye.L"], L["eye.R"]
    e = 0.5 * (eL + eR)
    out = {}
    rel = pts - e
    mid = np.abs(rel[:, 0]) < 0.006
    front = rel[:, 2] > -0.02

    def pick(name, mask, key):
        ix = np.nonzero(mask)[0]
        if len(ix):
            i = ix[np.argmax(key[ix])]
            out[name] = (int(i), pts[i])

    pick("nose", mid & front & (rel[:, 1] < 0.0) & (rel[:, 1] > -0.07), rel[:, 2])
    if "nose" in out:
        ny = out["nose"][1][1] - e[1]
        pick("upper_lip", mid & front & (rel[:, 1] < ny - 0.012) & (rel[:, 1] > ny - 0.03), rel[:, 2])
        pick("lower_lip", mid & front & (rel[:, 1] < ny - 0.03) & (rel[:, 1] > ny - 0.05), rel[:, 2])
        pick("chin", mid & front & (rel[:, 1] < ny - 0.055) & (rel[:, 1] > ny - 0.085), rel[:, 2])
    band = (rel[:, 1] < 0.005) & (rel[:, 1] > -0.05) & (rel[:, 2] < -0.05) & (rel[:, 2] > -0.13)
    pick("ear.L", band & (rel[:, 0] > 0), rel[:, 0])
    pick("ear.R", band & (rel[:, 0] < 0), -rel[:, 0])
    return out


FACE_W = 0.4
GENITAL_RE = r"corpus (cavernosum|spongiosum) of penis|glans penis|testis|clitoris|labium"


def _descends(b, root, bones):
    while b:
        if b == root:
            return True
        b = bones[b]["parent"]
    return False


def build_body(sex: str, anatomy: list[Part], skin_part: Part) -> Part:
    obj = load_obj(MH / "3dobjs" / "base.obj")
    n_all = len(obj.v)
    body_faces = [i for i, g in enumerate(obj.groups) if g == "body"]
    t = lambda name: load_target(name, n_all)
    base = f"universal-{sex}-young-averagemuscle-averageweight"
    v0 = obj.v + t(base) + t(f"caucasian-{sex}-young")
    d_pos = t(f"universal-{sex}-young-maxmuscle-minweight") - t(base)
    d_neg = t(f"universal-{sex}-young-minmuscle-minweight") - t(base)

    # MakeHuman units are decimetres, Y up, facing +Z: same frame as ours after scaling
    v0 = v0 * 0.1
    d_pos *= 0.1
    d_neg *= 0.1
    # global similarity: match standing height and floor
    used = np.unique(np.concatenate([obj.faces[i] for i in body_faces]))
    vb = v0[used]
    sk = skin_part.positions.astype(np.float64)
    s = (sk[:, 1].max() - sk[:, 1].min()) / (vb[:, 1].max() - vb[:, 1].min())
    v0 = v0 * s
    d_pos *= s
    d_neg *= s
    shift = np.array([sk[:, 0].mean() - v0[used, 0].mean(), sk[:, 1].min() - v0[used, 1].min(),
                      np.median(sk[:, 2]) - np.median(v0[used, 2])])
    v0 = v0 + shift

    L = landmarks(anatomy)
    M, vp, W, names = pose(v0, L)
    dp = skin_vectors(d_pos, W, names, M)
    dn = skin_vectors(d_neg, W, names, M)

    # UV islands: drop the eye pockets (BodyParts3D's own eyeballs show through), mark the mouth
    # cavity as interior (it must not be pushed by collisions)
    isl = _uv_islands(obj, body_faces)
    small = {k for k, v in isl.items() if v["n"] < 500}
    pockets = {k for k in small if abs(isl[k]["c"][0]) > 0.15}
    mouth = small - pockets
    face_island = {fi: k for k, v in isl.items() for fi in v["faces"]}
    interior_faces: list[int] = []
    body_faces = [fi for fi in body_faces if face_island[fi] not in small]
    used = np.unique(np.concatenate([obj.faces[i] for i in body_faces]))
    # restrict to body vertices
    remap = -np.ones(n_all, dtype=np.int64)
    remap[used] = np.arange(len(used))
    faces = [[int(remap[a]) for a in obj.faces[i]] for i in body_faces]
    faces_uv = [obj.faces_uv[i] for i in body_faces]
    vp_all = vp
    vp, dp, dn = vp[used], dp[used], dn[used]
    tris = tri_faces(faces)

    # regions that must keep MakeHuman's own shape: the face (features would be dragged onto the
    # scan's features) and the genital area (the scan's genitals are kept as a separate part)
    skel, _ = _skeleton()
    head_bones = {b for b in names if _descends(b, "head", skel["bones"])}
    neck_bones = {"neck01", "neck02", "neck03"}
    Wd = W[used].tocsc()
    hw = np.asarray(sum(Wd.getcol(names.index(b)).toarray() for b in head_bones)).ravel()
    nw = np.asarray(sum(Wd.getcol(names.index(b)).toarray() for b in neck_bones if b in names)).ravel()
    J = joint_positions(v0)
    eye_z = L["eye.L"][2] if "eye.L" in L else vp[:, 2].max()
    face = hw > 0.12
    gen = [p for p in anatomy if re.search(GENITAL_RE, p.name, re.I)]
    nodata = np.zeros(len(vp), bool)
    if gen:
        gp = np.vstack([p.positions for p in gen]).astype(np.float64)
        dg, _ = cKDTree(gp).query(vp, workers=-1)
        nodata |= dg < 0.05
    tn = vertex_normals(skin_part.positions, skin_part.indices).astype(np.float64)
    # the head keeps MakeHuman's posed shape (the anatomy is warped into it afterwards); the
    # rest of the body is fitted onto the scanned skin
    face = hw > 0.5
    # the head keeps MakeHuman's sculpted shape (posed onto the skull landmarks); the rest of the
    # body is fitted onto the anatomy's skin surface
    # hands too: fingers fitted point-to-point onto the scan's hand get tangled; the posed
    # MakeHuman hand (aligned on the finger landmarks) is kept instead
    hand_bones = {b for b in names if _descends(b, "wrist.L", skel["bones"]) or _descends(b, "wrist.R", skel["bones"])}
    handw = np.asarray(sum(Wd.getcol(names.index(b)).toarray() for b in hand_bones)).ravel()
    hn = np.clip(hw + 0.3 * nw + handw, 0, 1)
    prior = np.where(hn > 0.12, 4.0 * hn, np.where(nodata, 0.05, 0.0)) + 1e-4
    wscale = np.clip(1.0 - hn * 1.6, 0.0, 1.0)
    anchors = None
    fit = nonrigid_fit(vp, tris, sk, tn, nodata=nodata, prior=prior, anchors=anchors, wscale=wscale)
    fit = match_face(fit, np.clip(hw + 0.3 * nw, 0, 1), sk, L)
    # every base-mesh vertex (helpers, eye sockets...) follows its nearest fitted body vertex:
    # proxies such as the eyes are attached to them
    full = vp_all.copy()
    full[used] = fit
    rest = np.setdiff1d(np.arange(len(full)), used)
    if len(rest):
        _, j = cKDTree(vp).query(vp_all[rest], workers=-1)
        full[rest] = vp_all[rest] + (fit[j] - vp[j])
    interior_uv = np.unique(np.concatenate([obj.faces_uv[i] for i in interior_faces])) if interior_faces else np.zeros(0, int)
    return Body(fit, faces, faces_uv, obj.vt, dp, dn, extra=dict(posed=vp, full=full, landmarks=L, segw=_segment_weights(W[used], names), interior_uv=interior_uv, head=hw, neck=nw, catw=_category_weights(W[used], names)))


# MakeHuman bones the articulation rig may map to its own segments; each skinning bone is
# lumped into its nearest listed ancestor (rig.mh_group_matrix maps the groups to segments, so
# rig changes never need the cached skin fit redone)
MH_GROUP_ROOTS = ("clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist",
                  "upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot", "toe1-1", "pelvis",
                  "spine01", "spine02", "spine03", "spine04", "spine05", "neck01", "head", "breast")


def mh_groups() -> list[str]:
    out = ["root"]
    for r in MH_GROUP_ROOTS:
        out += [f"{r}.L", f"{r}.R"] if r not in ("pelvis", "spine01", "spine02", "spine03", "spine04", "spine05",
                                                 "neck01", "head") else [r]
    return out


def _segment_weights(W: sp.csr_matrix, names: list[str]) -> np.ndarray:
    """Per-vertex weight of each MakeHuman bone group (see mh_groups)."""
    skel, _ = _skeleton()
    bones = skel["bones"]
    groups = mh_groups()
    gi = {g: i for i, g in enumerate(groups)}
    M = np.zeros((len(names), len(groups)), np.float32)
    for i, b in enumerate(names):
        x, g = b, "root"
        while x:
            if x in gi:
                g = x
                break
            x = bones[x]["parent"]
        M[i, gi[g]] = 1
    return np.asarray(W @ M, np.float32)


def _category_weights(W: sp.csr_matrix, names: list[str]) -> np.ndarray:
    """Per-vertex weight of each body region (see hypertrophy.CATS); joints count for both sides."""
    skel, _ = _skeleton()
    bones = skel["bones"]
    C = np.zeros((len(names), 6))
    for j, b in enumerate(names):
        side = "L" if b.endswith(".L") else "R"
        if _descends(b, "head", bones):
            C[j, 1] = 1
        elif b.startswith(("neck",)):
            C[j, [0, 1]] = 1
        elif b.startswith(("shoulder01", "clavicle")):
            C[j, [0, 2 if side == "L" else 3]] = 1
        elif any(_descends(b, r, bones) for r in (f"upperarm01.{side}",)):
            C[j, 2 if side == "L" else 3] = 1
        elif b.startswith(("upperleg01", "pelvis")):
            C[j, [0, 4 if side == "L" else 5]] = 1
        elif any(_descends(b, r, bones) for r in (f"upperleg01.{side}",)):
            C[j, 4 if side == "L" else 5] = 1
        else:
            C[j, 0] = 1
    return np.asarray(W @ C)


def _uv_islands(obj: Obj, faces: list[int]) -> dict:
    from scipy.sparse.csgraph import connected_components
    r, c = [], []
    for i in faces:
        f = obj.faces_uv[i]
        for k in range(len(f)):
            r.append(f[k]), c.append(f[(k + 1) % len(f)])
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(obj.vt),) * 2)
    _, lab = connected_components(A, directed=False)
    out: dict = {}
    for i in faces:
        k = int(lab[obj.faces_uv[i][0]])
        e = out.setdefault(k, {"n": 0, "faces": [], "vs": []})
        e["n"] += 1
        e["faces"].append(i)
        e["vs"].extend(obj.faces[i])
    for e in out.values():
        e["c"] = obj.v[np.unique(e["vs"])].mean(0)
    return out


# ------------------------------------------------------------------------------------------
# to viewer parts
# ------------------------------------------------------------------------------------------
TEXTURE = {
    "male": ASSETS / "skins" / "young_caucasian_male" / "young_lightskinned_male_diffuse.png",
    "female": ASSETS / "skins" / "young_caucasian_female" / "young_lightskinned_female_diffuse.png",
}


EYES = ASSETS / "eyes" / "high-poly"
EYE_TEXTURE = ASSETS / "eyes" / "materials" / "brown_eye.png"
EYE_TILE = 512   # eye texture size inside the skin atlas (below the 2048² skin texture)


def _atlas(sex: str) -> tuple[Path, float]:
    """Skin texture with the eye texture appended underneath; returns (path, skin height fraction)."""
    from PIL import Image
    from common import ROOT as _R
    out = _R / ".cache" / "build" / f"skin_atlas_{sex}.png"
    skin = Image.open(TEXTURE[sex]).convert("RGB")
    W, H = skin.size
    if not out.exists() or out.stat().st_mtime < max(TEXTURE[sex].stat().st_mtime, EYE_TEXTURE.stat().st_mtime):
        skin = _even_redness(skin)
        eye = Image.open(EYE_TEXTURE).convert("RGB").resize((EYE_TILE, EYE_TILE), Image.LANCZOS)
        atlas = Image.new("RGB", (W, H + EYE_TILE), (0, 0, 0))
        atlas.paste(skin, (0, 0))
        atlas.paste(eye, (0, H))
        out.parent.mkdir(parents=True, exist_ok=True)
        atlas.save(out)
    return out, H / (H + EYE_TILE)


def _even_redness(img):
    """Even out the knee blotches baked into MakeHuman's texture (they read as rashes once
    lit): on the legs' UV area, mid-scale colour deviations from the surrounding skin that are
    darker/redder than it are removed; fine detail (pores, hair) is kept."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    a = np.asarray(img).astype(np.float32) / 255.0
    H, W = a.shape[:2]
    lum = a.mean(2)
    skin = ((lum > 0.35) & (lum < 0.97)).astype(np.float32)
    s = H / 2048.0

    def blur(x, sg):
        return gaussian_filter(x * skin, sg * s) / (gaussian_filter(skin, sg * s) + 1e-4)

    mid = np.stack([blur(a[..., c], 10) for c in range(3)], -1)
    ref = np.stack([blur(a[..., c], 90) for c in range(3)], -1)
    dev = mid - ref
    # blotch = darker than the surroundings and with red dominating that darkening
    blot = np.clip(-(dev.mean(2)) + 0.6 * (dev[..., 0] - 0.5 * (dev[..., 1] + dev[..., 2])), 0, None)
    m = np.clip(blot / 0.03, 0, 1)
    # the legs' area of the UV layout (MakeHuman hm08), genitals excluded
    yy, xx = np.mgrid[0:H, 0:W] / np.array([H, W], np.float32)[:, None, None]
    legs = (yy > 0.5) & (yy < 0.87) & (xx < 0.64) & ~((xx > 0.26) & (xx < 0.44) & (yy > 0.62) & (yy < 0.82))
    m = gaussian_filter(m * legs * skin, 4 * s)[..., None]
    a = a - dev * m
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def make_eyes(full: np.ndarray, atlas: Path, fh: float) -> Part:
    """MakeHuman's eyeballs (a proxy fitted to the base mesh through its .mhclo reference
    vertices), so the eyes sit exactly inside MakeHuman's eyelids."""
    obj = load_obj(EYES / "high-poly.obj")
    scale, refs = {}, []
    in_verts = False
    for line in (EYES / "high-poly.mhclo").read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] in ("x_scale", "y_scale", "z_scale"):
            a, b_, den = int(t[1]), int(t[2]), float(t[3])
            ax = "xyz".index(t[0][0])
            scale[ax] = abs(full[a, ax] - full[b_, ax]) / den
        elif t[0] == "verts":
            in_verts = True
        elif in_verts and len(t) == 9:
            refs.append([float(x) for x in t])
    R = np.array(refs)
    idx = R[:, :3].astype(int)
    v = (full[idx] * R[:, 3:6, None]).sum(1) + R[:, 6:9] * np.array([scale[0], scale[1], scale[2]])
    # each eye has two shells: the eyeball (iris, sclera) and a slightly larger transparent
    # cornea; keep the eyeballs only (the viewer has no transparent skin layer)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ov = np.asarray(obj.v)
    t0 = tri_faces(obj.faces)
    nv = len(ov)
    A = coo_matrix((np.ones(t0.size), (t0.ravel(), np.roll(t0, 1, 1).ravel())), shape=(nv, nv))
    _, lab = connected_components(A, directed=False)
    ext = np.array([np.ptp(ov[lab == c, 0]) for c in range(lab.max() + 1)])
    inner = ext < ext.max() - 1e-4
    keep_f = [i for i, f in enumerate(obj.faces) if inner[lab[f[0]]]]
    faces = [obj.faces[i] for i in keep_f]
    fuv = [obj.faces_uv[i] for i in keep_f]
    tris = tri_faces(faces)
    tuv = tri_faces(fuv)
    pairs = np.stack([tris.ravel(), tuv.ravel()], 1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    pi, ui = uniq[:, 0], uniq[:, 1]
    pos = v[pi].astype(np.float32)
    idx3 = inv.ravel().astype(np.uint32)
    vt = np.asarray(obj.vt)[ui]
    tile = 1.0 - fh                                      # height fraction of the eye tile
    uvs = np.c_[vt[:, 0] * EYE_TILE / 2048.0, fh + (1.0 - vt[:, 1]) * tile]
    e = Part(id="MH_eyes", name="Eyes", system="integumentary", positions=pos,
             normals=vertex_normals(pos, idx3), indices=idx3, color="#ffffff",
             info={"concepts": ["integument", "eye"]})
    e.uv = uvs.astype(np.float32)
    e.texture = atlas
    return e


def make_skin_part(sex: str, anatomy: list[Part], skin_part: Part, levels: int = 1) -> tuple[Part, Part]:
    body = build_body(sex, anatomy, skin_part)
    faces, faces_uv = body.faces, body.faces_uv
    pos, dp, dn, uv = body.pos, body.morph, body.morph_neg, body.uv
    head = body.extra["head"]
    catw = body.extra["catw"]
    neck = body.extra["neck"]
    segw = body.extra["segw"]
    # interior faces (mouth cavity): tracked through subdivision (each face -> its child quads)
    int_uv = set(body.extra["interior_uv"].tolist())
    face_int = np.array([all(u in int_uv for u in f) for f in faces_uv])
    for _ in range(levels):
        S, quads, _ = catmull_clark(faces, len(pos))
        uv, quads_uv = subdivide_uv(faces_uv, uv)
        pos, dp, dn, head, catw, neck, segw = S @ pos, S @ dp, S @ dn, S @ head, S @ catw, S @ neck, S @ segw
        face_int = np.repeat(face_int, [len(f) for f in faces])
        faces, faces_uv = quads, quads_uv
    tris_int = np.repeat(face_int, [len(f) - 2 for f in faces])
    L = body.extra["landmarks"]
    eye_y = 0.5 * (L["eye.L"][1] + L["eye.R"][1]) if "eye.L" in L else np.inf
    # collision pushes allowed on the head except the face (pushing it distorts the features):
    # the cranium (above the brows, behind the ears) and the throat under the jaw
    eye_z = 0.5 * (L["eye.L"][2] + L["eye.R"][2]) if "eye.L" in L else np.inf
    mand = [q for q in anatomy if q.name.lower() == "mandible"]
    jaw_y = float(mand[0].positions[:, 1].min()) if mand else -np.inf
    fy = np.clip((eye_y + 0.035 - pos[:, 1]) / 0.02, 0, 1) * np.clip((pos[:, 1] - jaw_y) / 0.015, 0, 1)
    fz = np.clip((pos[:, 2] - (eye_z - 0.075)) / 0.02, 0, 1)
    cranium = head * (1.0 - fy * fz)
    pushmax = np.clip(np.clip(neck - head, 0, 1) + 0.6 * cranium, 0, 1)
    tris = tri_faces(faces)
    tris_uv = tri_faces(faces_uv)
    nrm_w = vertex_normals(pos.astype(np.float32), tris.astype(np.uint32))
    # split vertices on UV seams: one output vertex per (position, uv) pair
    pairs = np.stack([tris.ravel(), tris_uv.ravel()], 1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    pi, ui = uniq[:, 0], uniq[:, 1]
    interior = np.zeros(len(uniq), bool)
    interior[inv.reshape(-1, 3)[tris_int].ravel()] = True
    p = Part(
        id="MH_skin",
        name="Skin",
        system="integumentary",
        positions=pos[pi].astype(np.float32),
        normals=nrm_w[pi],
        indices=inv.ravel().astype(np.uint32),
        color="#ffffff",
        info={"fixed_morph": True, "_weld": pi, "_interior": interior, "_nocollide": (head[pi] + neck[pi]) > 0.25, "_catw": catw[pi], "_pushmax": pushmax[pi], "_segw": segw[pi], "concepts": ["integument", "body surface"]},
    )
    p.delta = dp[pi].astype(np.float32)
    p.delta_neg = dn[pi].astype(np.float32)
    atlas, fh = _atlas(sex)
    # OBJ v is bottom-up; images top-down; the skin occupies the top fh of the atlas
    p.uv = np.c_[uv[ui, 0], (1.0 - uv[ui, 1]) * fh].astype(np.float32)
    p.texture = atlas
    return p, make_eyes(body.extra["full"], atlas, fh)


def genital_skin(anatomy: list[Part], skin_part: Part, body: Part | None = None) -> Part | None:
    """Cut the external genitalia out of the BodyParts3D skin (MakeHuman's body has none)."""
    org = [p for p in anatomy if re.search(r"corpus (cavernosum|spongiosum) of penis|glans penis|testis", p.name, re.I)]
    if not org:
        return None
    gp = np.vstack([p.positions for p in org]).astype(np.float64)
    tri = skin_part.indices.reshape(-1, 3)
    d, _ = cKDTree(gp).query(skin_part.positions, workers=-1)
    near = d < 0.022
    # below the pubic region only (the organs' top), so the lower belly is not taken
    top = gp[:, 1].max() - 0.005
    near &= skin_part.positions[:, 1] < top
    keep = near[tri].all(1)
    if keep.sum() < 50:
        return None
    t = tri[keep]
    used, inv = np.unique(t, return_inverse=True)
    pos = skin_part.positions[used]
    idx = inv.reshape(-1).astype(np.uint32)
    part = Part(id="BP_external_genitalia_skin", name="Skin of external genitalia", system="integumentary",
                positions=pos, normals=skin_part.normals[used], indices=idx, color="#ffffff",
                info={"concepts": ["integument", "external genitalia"]})
    if body is not None and body.uv is not None:
        # borrow the colour of the nearby body texture (lower belly / crotch)
        _, j = cKDTree(body.positions).query(pos, workers=-1)
        part.uv = body.uv[j]
    return part


def head_landmarks(pts: np.ndarray, L: dict) -> dict[str, np.ndarray]:
    """Face landmarks plus head extremes, by identical geometric rules on any head surface."""
    out = {k: v[1] for k, v in face_landmarks(pts, L).items()}
    e = 0.5 * (L["eye.L"] + L["eye.R"])
    rel = pts - e
    head = (rel[:, 1] > -0.15) & (np.abs(rel[:, 0]) < 0.12) & (rel[:, 2] > -0.16)
    mid = head & (np.abs(rel[:, 0]) < 0.008)

    def pick(name, mask, key):
        ix = np.nonzero(mask)[0]
        if len(ix):
            out[name] = pts[ix[np.argmax(key[ix])]]

    pick("top", mid, rel[:, 1])
    pick("back", mid & (rel[:, 1] > -0.01) & (rel[:, 1] < 0.05), -rel[:, 2])
    pick("forehead", mid & (rel[:, 1] > 0.03) & (rel[:, 1] < 0.05), rel[:, 2])
    pick("menton", mid & (rel[:, 2] > -0.05) & (rel[:, 1] < -0.07), -rel[:, 1])
    band = head & (rel[:, 1] > 0.025) & (rel[:, 1] < 0.045) & (rel[:, 2] < -0.02) & (rel[:, 2] > -0.12)
    pick("side.L", band & (rel[:, 0] > 0), rel[:, 0])
    pick("side.R", band & (rel[:, 0] < 0), -rel[:, 0])
    # neck at mid height: front, back and sides
    ny = e[1] - 0.17
    nb = (np.abs(rel[:, 1] - (ny - e[1])) < 0.008) & (np.abs(rel[:, 0]) < 0.12) & (rel[:, 2] > -0.2) & (rel[:, 2] < 0.1)
    pick("neck.front", nb & (np.abs(rel[:, 0]) < 0.01), rel[:, 2])
    pick("neck.back", nb & (np.abs(rel[:, 0]) < 0.01), -rel[:, 2])
    pick("neck.L", nb & (rel[:, 0] > 0) & (rel[:, 0] < 0.09), rel[:, 0])
    pick("neck.R", nb & (rel[:, 0] < 0) & (rel[:, 0] > -0.09), -rel[:, 0])
    out["eye.L"], out["eye.R"] = L["eye.L"], L["eye.R"]
    return out


def match_face(fit: np.ndarray, w: np.ndarray, sk: np.ndarray, L: dict) -> np.ndarray:
    """Move the MakeHuman face features (nose, lips, chin, ears...) onto the anatomy's own face
    with a thin-plate spline through matching landmarks. Only the skin moves (weighted by the head
    skinning weight w); the anatomy is never deformed."""
    from scipy.interpolate import RBFInterpolator
    if "eye.L" not in L:
        return fit
    src = head_landmarks(fit, L)
    dst = head_landmarks(sk, L)
    # face features only (the cranium keeps its shape); eyes pinned
    keys = [k for k in src if k in dst and k in ("nose", "upper_lip", "lower_lip", "chin", "menton", "forehead",
                                                 "eye.L", "eye.R", "top", "back", "side.L", "side.R")]
    if len(keys) < 6:
        return fit
    S = np.array([src[k] for k in keys])
    D = np.array([dst[k] for k in keys]) - S
    # cranium points are pinned (zero), features move 60% of the way: a gentle, natural change;
    # the skin's depth bias in the viewer hides the remaining centimetre
    pin = np.array([k in ("eye.L", "eye.R", "top", "back", "side.L", "side.R", "forehead") for k in keys])
    D = np.where(pin[:, None], 0.0, np.clip(D, -0.04, 0.04) * 0.6)
    f = RBFInterpolator(S, D, kernel="thin_plate_spline", smoothing=2e-4)
    sel = w > 0.01
    out = fit.copy()
    out[sel] += f(fit[sel]) * np.clip(w[sel], 0, 1)[:, None]
    print("  face landmarks matched: " + ", ".join(f"{k} {np.linalg.norm(d)*100:.1f}" for k, d in zip(keys, D)) + " cm")
    return out


def warp_head(parts: list[Part], old_skin: Part, body: Part, L: dict) -> float:
    """Thin-plate-spline warp of the scan's head anatomy into the MakeHuman head, from matching
    landmarks; pinned to zero below the neck so the body is untouched."""
    from scipy.interpolate import RBFInterpolator
    src = head_landmarks(old_skin.positions.astype(np.float64), L)
    dst = head_landmarks(body.positions.astype(np.float64), L)
    keys = [k for k in src if k in dst]
    S = np.array([src[k] for k in keys])
    D = np.array([dst[k] for k in keys]) - S
    # zero-displacement pins on the scanned skin below the chin and on the trunk
    sk = old_skin.positions.astype(np.float64)
    e = 0.5 * (L["eye.L"] + L["eye.R"])
    rng = np.random.default_rng(0)
    neck = sk[(sk[:, 1] < e[1] - 0.29) & (sk[:, 1] > e[1] - 0.34)]
    trunk = sk[(sk[:, 1] < e[1] - 0.45)]
    pins = np.vstack([neck[rng.choice(len(neck), min(40, len(neck)), replace=False)],
                      trunk[rng.choice(len(trunk), min(40, len(trunk)), replace=False)]])
    S = np.vstack([S, pins])
    D = np.vstack([D, np.zeros_like(pins)])
    f = RBFInterpolator(S, D, kernel="thin_plate_spline", smoothing=1e-6)
    moved = 0.0
    for p in parts:
        if p.system == "integumentary" and p is not old_skin:
            continue
        x = p.positions.astype(np.float64)
        sel = x[:, 1] > e[1] - 0.4
        if not sel.any():
            continue
        d = f(x[sel])
        x[sel] += d
        p.positions = x.astype(np.float32)
        p.normals = vertex_normals(p.positions, p.indices)
        moved = max(moved, float(np.abs(d).max()))
    return moved


def warp_anatomy(parts: list[Part], old_skin: Part, body: Part, sigma: float = 0.025, skip=None) -> float:
    """Move the anatomy so it sits under the new body surface: displacement field from the old
    (scanned) skin to the new skin, smoothed on the old skin, applied to every structure with a
    weight fading with depth (superficial muscles, cartilage, eyes, teeth follow the face;
    deep organs and bones barely move)."""
    bp = old_skin.positions.astype(np.float64)
    bn = vertex_normals(old_skin.positions, old_skin.indices).astype(np.float64)
    # closest point on the new body (dense samples of its surface)
    tri = body.indices.reshape(-1, 3)
    P = body.positions.astype(np.float64)
    bary = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]])
    samples = np.einsum("kj,tjc->tkc", bary, P[tri]).reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    snrm = np.repeat(fn, len(bary), axis=0)
    d, j = cKDTree(samples).query(bp, k=6, workers=-1)
    agree = np.einsum("nkc,nc->nk", snrm[j], bn) > 0.3
    first = np.where(agree.any(1), agree.argmax(1), -1)
    jj = j[np.arange(len(bp)), np.maximum(first, 0)]
    D = samples[jj] - bp
    valid = (first >= 0) & (np.linalg.norm(D, axis=1) < 0.05)
    if skip is not None:
        valid &= ~skip(bp)
        D[skip(bp)] = 0
    D[~valid] = 0
    # diffuse into invalid vertices, then smooth everything
    from hypertrophy import adjacency
    A, deg = adjacency(len(bp), old_skin.indices)
    w = valid.astype(np.float64)
    for _ in range(60):
        Dn = (A @ (D * w[:, None])) / np.maximum(A @ w, 1e-9)[:, None]
        D = np.where(valid[:, None], D, Dn)
        w = np.maximum(w, (A @ w > 0) * 0.5)
    for _ in range(15):
        D = 0.5 * D + 0.5 * (A @ D) / deg[:, None]
    tree = cKDTree(bp)
    moved = 0.0
    for p in parts:
        if p is old_skin or p.system == "integumentary":
            continue
        dist, i = tree.query(p.positions, k=8, workers=-1)
        ww = np.exp(-(dist / 0.01) ** 2) + 1e-12
        Dx = (D[i] * ww[..., None]).sum(1) / ww.sum(1)[:, None]
        fade = np.exp(-(dist[:, 0] / sigma) ** 2)
        disp = Dx * fade[:, None]
        if skip is not None:
            disp[skip(p.positions.astype(np.float64))] = 0
        p.positions = (p.positions + disp).astype(np.float32)
        p.normals = vertex_normals(p.positions, p.indices)
        moved = max(moved, float(np.abs(disp).max()))
    return moved
