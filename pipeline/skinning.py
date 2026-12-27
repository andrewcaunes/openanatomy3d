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


def vertex_transforms(skin: np.ndarray, Rm: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex blended rigid transform (rotation (n,3,3), translation (n,3)) as in the shader."""
    qs, ds = _dq(Rm, T)
    b0, b1 = skin[:, 0].astype(int), skin[:, 1].astype(int)
    w = (skin[:, 2].astype(np.float64) / 255.0)[:, None]
    r0, d0, r1, d1 = qs[b0], ds[b0], qs[b1].copy(), ds[b1].copy()
    flip = (r0 * r1).sum(1) < 0
    r1[flip] *= -1
    d1[flip] *= -1
    r = w * r0 + (1 - w) * r1
    d = w * d0 + (1 - w) * d1
    ln = np.linalg.norm(r, axis=1, keepdims=True)
    r, d = r / ln, d / ln
    Rv = Rotation.from_quat(r).as_matrix()
    rv, rw, dv, dw = r[:, :3], r[:, 3:], d[:, :3], d[:, 3:]
    tv = 2 * (rw * dv - dw * rv + np.cross(rv, dv))
    return Rv, tv


def apply(Rv, tv, x):
    return np.einsum("nij,nj->ni", Rv, x) + tv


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
