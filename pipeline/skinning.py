"""Skinning math shared by the pipeline: the exact twin of src/viewer/pose.ts + the vertex shader
(segment transforms with the scapulohumeral rhythm, dual-quaternion blending), plus mesh
Laplacian helpers."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import Part, vertex_normals
import rig as rigmod


def rhythm_lookup(rh: dict, v: np.ndarray) -> tuple[Rotation, Rotation]:
    """Clavicle and scapula (relative to the clavicle) rotations for an arm pointing along v
    (trunk frame): bilinear interpolation of shoulder.py's table in (elevation, plane)."""
    th = np.degrees(np.arccos(np.clip(-v[1], -1, 1)))
    ph = np.degrees(np.arctan2(v[2], v[0] * rh["sx"]))
    T, P = rh["theta"], rh["phi"]
    nt, np_ = len(T), len(P)
    ft = np.clip((th - T[0]) / (T[1] - T[0]), 0, nt - 1 - 1e-9)
    fp = np.clip((ph - P[0]) / (P[1] - P[0]), 0, np_ - 1 - 1e-9)
    i, k = int(ft), int(fp)
    a, b = ft - i, fp - k
    out = []
    for key in ("qc", "qs"):
        Q = np.asarray(rh[key]).reshape(nt, np_, 4)
        q = ((1 - a) * (1 - b) * Q[i, k] + a * (1 - b) * Q[i + 1, k] + (1 - a) * b * Q[i, k + 1] +
             a * b * Q[i + 1, k + 1])
        out.append(Rotation.from_quat(q / np.linalg.norm(q)))
    return out[0], out[1]


def segment_transforms(rig: dict, pose: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """World rotation matrices (S,3,3) and translations (S,3) of every segment."""
    segs = rig["segments"]
    n = len(segs)
    local = [Rotation.identity() for _ in range(n)]
    down = np.array([0, -1.0, 0])
    for j in rig["joints"]:
        q = Rotation.identity()
        for d in j["dofs"]:
            deg = pose.get(f"{j['id']}/{d['id']}", 0.0)
            if deg:
                q = q * Rotation.from_rotvec(np.radians(deg) * np.asarray(d["axis"]))
        if "rhythm" in j:
            qc, qs = rhythm_lookup(j["rhythm"], q.apply(down))
            local[j["rhythm"]["clav"]] = qc
            local[j["rhythm"]["scap"]] = qs
            q = (qc * qs).inv() * q        # the arm keeps the orientation the angles ask for
        local[j["seg"]] = q
    R = [None] * n
    T = [None] * n

    def visit(i):
        if R[i] is not None:
            return
        c = np.asarray(segs[i]["pivot"])
        tl = c - local[i].apply(c)
        par = segs[i]["parent"]
        if par is None:
            R[i], T[i] = local[i], tl
        else:
            visit(par)
            R[i] = R[par] * local[i]
            T[i] = R[par].apply(tl) + T[par]

    for i in range(n):
        visit(i)
    return np.stack([r.as_matrix() for r in R]), np.stack(T)


def _dq(Rm: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = Rotation.from_matrix(Rm).as_quat()            # x, y, z, w
    t = T
    d = 0.5 * np.c_[t[:, 0] * q[:, 3] + t[:, 1] * q[:, 2] - t[:, 2] * q[:, 1],
                    -t[:, 0] * q[:, 2] + t[:, 1] * q[:, 3] + t[:, 2] * q[:, 0],
                    t[:, 0] * q[:, 1] - t[:, 1] * q[:, 0] + t[:, 2] * q[:, 3],
                    -(t[:, 0] * q[:, 0] + t[:, 1] * q[:, 1] + t[:, 2] * q[:, 2])]
    return q, d


def _unpack(skin: np.ndarray):
    b = skin[:, :4].astype(np.int64)
    w = skin[:, 4:8].astype(np.float64) / 255.0
    return b, w


def vertex_transforms(skin: np.ndarray, Rm: np.ndarray, T: np.ndarray, cor: np.ndarray | None = None,
                      x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex blended rigid transform (rotation (n,3,3), translation (n,3)), as in the shader.
    Rotation: normalised blend of the (sign-aligned) bone quaternions. Without `cor`: dual-quaternion
    skinning. With `cor` (centre offsets c - x, see centres_of_rotation) and the rest positions x:
    centre-of-rotation skinning, the vertex turns with the blended rotation about its centre c and c
    follows the linear blend of the bone transforms: y = R (x - c) + sum_i w_i T_i(c). The returned
    affine (R, t = LBS(c) - R c) is exact for x and for small rest-space offsets of it."""
    qs, ds = _dq(Rm, T)
    b, w = _unpack(skin)
    r0 = qs[b[:, 0]]
    r = np.zeros((len(b), 4))
    d = np.zeros((len(b), 4))
    for i in range(4):
        ri, di = qs[b[:, i]], ds[b[:, i]]
        sg = np.where((r0 * ri).sum(1) < 0, -1.0, 1.0)[:, None]
        r += w[:, i:i + 1] * sg * ri
        d += w[:, i:i + 1] * sg * di
    ln = np.linalg.norm(r, axis=1, keepdims=True)
    r, d = r / ln, d / ln
    Rv = Rotation.from_quat(r).as_matrix()
    if cor is None:
        rv, rw, dv, dw = r[:, :3], r[:, 3:], d[:, :3], d[:, 3:]
        tv = 2 * (rw * dv - dw * rv + np.cross(rv, dv))
        return Rv, tv
    c = x + cor
    lc = np.zeros_like(c)
    for i in range(4):
        lc += w[:, i:i + 1] * (np.einsum("nij,nj->ni", Rm[b[:, i]], c) + T[b[:, i]])
    return Rv, lc - np.einsum("nij,nj->ni", Rv, c)


def apply(Rv, tv, x):
    return np.einsum("nij,nj->ni", Rv, x) + tv


COR_SIGMA = 0.1      # weight-space similarity width (Le & Hodgins 2016)
COR_STEP = 0.05      # weight-space grid used to sum the similar vertices


def centres_of_rotation(x: np.ndarray, skin: np.ndarray, tris: np.ndarray, nseg: int) -> np.ndarray:
    """Per-vertex centre of rotation, as offset c - x, over ONE part (welded vertices): the
    area-weighted centroid of the part's vertices whose weight vectors are similar (Gaussian in
    weight space, COR_SIGMA). Inside a muscle crossing a joint the iso-weight set is a cross-section
    of the belly, so the belly follows the chord between its two ends (a stretching band) instead of
    swinging around the joint; around a joint (skin, capsule) the set circles the joint and the
    centre falls on it (dual-quaternion-like). Single-bone vertices get 0 (rigid either way)."""
    n = len(x)
    out = np.zeros((n, 3))
    b, w = _unpack(skin)
    blend = w.max(1) < 0.985
    if not blend.any():
        return out
    W = np.zeros((n, nseg))
    for i in range(4):
        np.add.at(W, (np.arange(n), b[:, i]), w[:, i])
    used = np.nonzero(W.max(0) > 0)[0]
    W = W[:, used]
    area = np.zeros(n)
    if len(tris):
        a = 0.5 * np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1)
        for k in range(3):
            np.add.at(area, tris[:, k], a / 3)
    area += 1e-12
    # sum the part on a weight-space grid, then evaluate the Gaussian against the grid cells
    key = np.round(W / COR_STEP).astype(np.int32)
    _, cell, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    A = np.bincount(inv, area)
    P = np.stack([np.bincount(inv, area * x[:, k]) for k in range(3)], 1)
    Wc = np.stack([np.bincount(inv, area * W[:, j]) for j in range(W.shape[1])], 1) / A[:, None]
    idx = np.nonzero(blend)[0]
    from scipy.spatial import cKDTree as _T
    tree = _T(Wc)
    for s in range(0, len(idx), 8192):
        ii = idx[s:s + 8192]
        nb = tree.query_ball_point(W[ii], 3 * COR_SIGMA, workers=-1)
        cnt = np.fromiter((len(j) for j in nb), np.int64, len(nb))
        rows = np.repeat(np.arange(len(ii)), cnt)
        cols = np.concatenate([np.asarray(j, np.int64) for j in nb])
        g = np.exp(-((Wc[cols] - W[ii[rows]]) ** 2).sum(1) / COR_SIGMA ** 2) * A[cols]
        num = np.stack([np.bincount(rows, g * P[cols, k] / A[cols], len(ii)) for k in range(3)], 1)
        out[ii] = num / np.bincount(rows, g, len(ii))[:, None] - x[ii]
    return out


def part_centres(p: Part, nseg: int) -> np.ndarray | None:
    """centres_of_rotation for a Part (computed on its welded surface), float32 (n, 3)."""
    sk = p.info.get("_skin")
    if sk is None or (sk[:, 4] == 255).all():
        return None
    if p.info.get("_lbs"):
        # fibre-weighted fan muscles (skinweights.fibre_weights): each point blends its two bones
        # linearly (centre = the point itself), so it stays on the line between its fibre's ends
        return np.zeros((len(p.positions), 3), np.float32)
    x, inv, tris = weld(p)
    first = np.unique(inv, return_index=True)[1]
    c = centres_of_rotation(x, sk[first], tris, nseg)
    return c[inv].astype(np.float32)


# ------------------------------------------------------------------------------------------
# mesh helpers
# ------------------------------------------------------------------------------------------
def weld(p: Part) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unique positions, map vertex->unique, triangles on unique vertices)."""
    key = np.round(p.positions.astype(np.float64) / 1e-5).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    tris = inv[p.indices.reshape(-1, 3)]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    return p.positions[first].astype(np.float64), inv, tris


def edges_of(tris: np.ndarray) -> np.ndarray:
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    e = np.sort(e, 1)
    return np.unique(e, axis=0)


def laplacian(n: int, e: np.ndarray) -> sp.csr_matrix:
    W = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    W = W + W.T
    return (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()


def smooth(field: np.ndarray, e: np.ndarray, iters: int, fixed: np.ndarray | None = None, lam=0.5) -> np.ndarray:
    n = len(field)
    W = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    W = W + W.T
    deg = np.asarray(W.sum(1)).ravel()
    deg[deg == 0] = 1
    f = field.copy()
    for _ in range(iters):
        avg = (W @ f) / deg[:, None]
        nf = f + lam * (avg - f)
        if fixed is not None:
            nf[fixed] = f[fixed]
        f = nf
    return f



def smooth_geodesic(X: np.ndarray, tris: np.ndarray, W: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth per-vertex fields W (n, k) over a length scale `sigma` (m) along the surface,
    independent of the mesh resolution: implicit diffusion (I + sigma^2 L) W' = W with edge
    weights 1 / length^2 (lengths floored at 0.2 mm). Rows are renormalised to sum 1."""
    e = edges_of(tris)
    n = len(X)
    if len(e) == 0:
        return W
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l ** 2, (e[:, 0], e[:, 1])), shape=(n, n))
    A = A + A.T
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    M = (sp.identity(n) + (sigma ** 2 / 1.5) * L).tocsc()
    cols = np.nonzero(W.max(0) > 0)[0]
    lu = spla.splu(M)
    out = np.zeros_like(W)
    out[:, cols] = np.clip(lu.solve(np.ascontiguousarray(W[:, cols])), 0, None)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


def _distal_segments(rig: dict, seg: int) -> set[int]:
    out = {seg}
    changed = True
    while changed:
        changed = False
        for i, s in enumerate(rig["segments"]):
            if s["parent"] in out and i not in out:
                out.add(i)
                changed = True
    return out
