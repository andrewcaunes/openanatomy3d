"""Baked pose correctives: realistic soft-tissue shapes on top of the viewer's skinning.

The viewer poses the body with dual-quaternion skinning (rigid bones, smooth blends; see
rig.py). That alone bends muscles like rubber tubes. For each joint degree of freedom, at a few
sample angles, this module computes what the tissue should look like and stores the difference
as rest-space corrective deltas, which the viewer interpolates by angle:

  1. muscles crossing the joint contract (or stretch) between their attachments: their rest
     shape is scaled along the fibre axis by the change of origin-insertion distance (the belly
     takes it, tendons don't stretch) and across it at constant volume, then fitted to the
     posed attachments by a Poisson solve that keeps the skinning's local orientation (the
     muscle still wraps the joint) while its belly shortens and thickens;
  2. tissue does not pass through bone, and muscles of the two limb segments that newly
     overlap give way to each other and meet at a shared contact surface;
  3. everything else (other muscles, vessels, nerves, fascia, skin) follows the resulting
     displacement field, then gets the same contact treatment.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import Part, vertex_normals
import rig as rigmod


# ------------------------------------------------------------------------------------------
# skinning, identical to src/viewer/pose.ts + the vertex shader
# ------------------------------------------------------------------------------------------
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
            v = q.apply(down)
            el = np.arccos(np.clip(down @ v, -1, 1))
            if el > 1e-4:
                ax = np.cross(down, v)
                g = Rotation.from_rotvec(ax / np.linalg.norm(ax) * el * j["rhythm"]["k"])
                local[j["rhythm"]["seg"]] = g
                q = g.inv() * q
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


def arap(rest_tgt: np.ndarray, x0: np.ndarray, e: np.ndarray, pinned: np.ndarray, iters: int = 10,
         w_pin: float = 50.0, w_reg: float = 0.02) -> np.ndarray:
    """As-rigid-as-possible fit of the shape `rest_tgt` with pinned vertices at x0, regularised
    weakly toward x0 (keeps free regions from drifting)."""
    n = len(x0)
    L = laplacian(n, e)
    wp = np.where(pinned, w_pin, w_reg)
    A = (L + sp.diags(wp)).tocsc()
    solve = spla.factorized(A)
    i, j = e[:, 0], e[:, 1]
    dr = rest_tgt[i] - rest_tgt[j]
    x = x0.copy()
    for _ in range(iters):
        dx = x[i] - x[j]
        S = np.zeros((n, 3, 3))
        o = np.einsum("ea,eb->eab", dr, dx)
        np.add.at(S, i, o)
        np.add.at(S, j, o)
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nba,ncb->nac", Vt, U)          # V U^T
        det = np.linalg.det(R)
        bad = det < 0
        if bad.any():
            Vt[bad, 2] *= -1
            R[bad] = np.einsum("nba,ncb->nac", Vt[bad], U[bad])
        rhs_e = 0.5 * np.einsum("eab,eb->ea", R[i] + R[j], dr)
        b = np.zeros((n, 3))
        np.add.at(b, i, rhs_e)
        np.add.at(b, j, -rhs_e)
        b += wp[:, None] * x0
        x = np.stack([solve(b[:, k]) for k in range(3)], 1)
    return x


# ------------------------------------------------------------------------------------------
# one joint sample
# ------------------------------------------------------------------------------------------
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


def solve_pose(parts: list[Part], rig: dict, joint: dict, pose: dict[str, float], verbose=False) -> dict[int, np.ndarray]:
    """Target positions minus skinned positions for every affected part (index -> (n,3)) at
    this pose (only the given joint is away from rest)."""
    Rm, T = segment_transforms(rig, pose)
    distal = np.array(sorted(_distal_segments(rig, joint["seg"])))
    piv = np.asarray(rig["segments"][joint["seg"]]["pivot"])
    # posed pivot of the joint (it moves with its parent)
    par = rig["segments"][joint["seg"]]["parent"]
    c = Rm[par] @ piv + T[par] if par is not None else piv
    region = 0.22                                   # m: tissue farther from the joint is untouched
    posed, rest, distf, kind, limb = {}, {}, {}, {}, {}
    for k, p in enumerate(parts):
        x = p.positions.astype(np.float64)
        near = np.linalg.norm(x - piv, axis=1) < region
        if not near.any():
            continue
        sk = p.info["_skin"]
        w0 = sk[:, 2] / 255.0
        f = np.isin(sk[:, 0], distal) * w0 + np.isin(sk[:, 1], distal) * (1 - w0)
        # limb tissue only: the parent segment and everything distal (not the trunk beside it)
        limb_set = np.r_[distal, [par]] if par is not None else distal
        g = np.isin(sk[:, 0], limb_set) * w0 + np.isin(sk[:, 1], limb_set) * (1 - w0)
        if (g > 0.5).sum() == 0:
            continue
        limb[k] = g
        Rv, tv = vertex_transforms(sk, Rm, T)
        posed[k] = (Rv, tv, apply(Rv, tv, x))
        rest[k] = x
        distf[k] = f
        kind[k] = "bone" if rigmod.bone_segment(p) is not None else ("muscle" if p.system == "muscular" else
                                                                      ("skin" if p.system == "integumentary" else "soft"))
    if not posed:
        return {}
    # posed bones (for collisions)
    bone_k = [k for k in posed if kind[k] == "bone"]
    bx = np.vstack([posed[k][2] for k in bone_k])
    bn = np.vstack([np.einsum("nij,nj->ni", posed[k][0], parts[k].normals.astype(np.float64)) for k in bone_k])
    btree = cKDTree(bx)

    rbx = np.vstack([rest[k] for k in bone_k])
    rtree = cKDTree(rbx)

    delta: dict[int, np.ndarray] = {}
    welded = {}
    # ---- 1. muscles crossing the joint: belly contraction at constant volume, wrapped like the
    #         skinning (local orientation kept), solved between the attachments, kept off bone
    for k in [k for k in posed if kind[k] == "muscle"]:
        f = distf[k]
        if not (f.min() < 0.3 and f.max() > 0.7) or limb[k].mean() < 0.5:
            continue
        p = parts[k]
        X, inv, tris = weld(p)
        if len(tris) < 20:
            continue
        e = edges_of(tris)
        first = np.zeros(len(X), np.int64)
        first[inv] = np.arange(len(inv))
        Rw = posed[k][0][first]
        Xp = posed[k][2][first]
        cen = X.mean(0)
        _, _, Vt = np.linalg.svd(X - cen, full_matrices=False)
        a = Vt[0]
        t = (X - cen) @ a
        lo, hi = t.min(), t.max()
        span = max(hi - lo, 1e-6)
        u = (t - lo) / span
        capA, capB = u < 0.08, u > 0.92
        L0 = np.linalg.norm(X[capA].mean(0) - X[capB].mean(0))
        L1 = np.linalg.norm(Xp[capA].mean(0) - Xp[capB].mean(0))
        s = L1 / max(L0, 1e-6)
        sb = float(np.clip(1.0 + (s - 1.0) / 0.75, 0.6, 1.3))
        sm = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))
        belly = sm(0.06, 0.3, u) * sm(0.06, 0.3, 1 - u)
        si = 1.0 + (sb - 1.0) * belly
        aa = np.outer(a, a)
        Mi = si[:, None, None] * aa + (1.0 / np.sqrt(si))[:, None, None] * (np.eye(3) - aa)
        # only the contraction's change of each edge, on top of the skinned edge
        F = np.einsum("nij,njk->nik", Rw, Mi - np.eye(3))
        rd, _ = rtree.query(X, workers=-1)
        pinned = capA | capB | (rd < 0.003)
        n = len(X)
        L = laplacian(n, e)
        i0, i1 = e[:, 0], e[:, 1]
        ge = (Xp[i0] - Xp[i1]) + 0.5 * np.einsum("eab,eb->ea", F[i0] + F[i1], X[i0] - X[i1])
        div = np.zeros((n, 3))
        np.add.at(div, i0, ge)
        np.add.at(div, i1, -ge)
        tgt = Xp.copy()
        clear = np.minimum(rd, 0.002)
        Y = Xp
        for it in range(4):
            wp = np.where(pinned, 50.0, 0.02)
            solve = spla.factorized((L + sp.diags(wp)).tocsc())
            b = div + wp[:, None] * tgt
            Y = np.stack([solve(b[:, c_]) for c_ in range(3)], 1)
            db, jb = btree.query(Y, workers=-1)
            dep = ((Y - bx[jb]) * bn[jb]).sum(1)
            hit = (dep < clear) & (db < 0.02)
            if not hit.any():
                break
            tgt[hit] = Y[hit] + bn[jb[hit]] * (clear[hit] - dep[hit])[:, None]
            pinned = pinned | hit
        delta[k] = (Y - Xp)[inv]
        welded[k] = (X, inv, tris, e)
        if verbose:
            print(f"    {p.name}: length x{s:.2f} -> belly x{sb:.2f}, max move {np.abs(Y - Xp).max()*1000:.0f} mm")

    # ---- 2. contact: muscles of the two segments must not pass through each other; where they
    #         newly overlap, both sides give way and meet at a shared surface
    near_m = [k for k in posed if kind[k] == "muscle" and limb[k].mean() > 0.8
              and np.linalg.norm(posed[k][2] - c, axis=1).min() < 0.12]
    side = {k: distf[k].mean() >= 0.5 for k in near_m}
    import trimesh
    meshes = {}
    for k in near_m:
        x = posed[k][2] + delta.get(k, 0.0)
        meshes[k] = (trimesh.Trimesh(x, parts[k].indices.reshape(-1, 3), process=False),
                     trimesh.Trimesh(rest[k], parts[k].indices.reshape(-1, 3), process=False))
    push = {k: np.zeros((len(parts[k].positions), 3)) for k in near_m}
    for ka in near_m:
        xa = meshes[ka][0].vertices
        for kb in near_m:
            if side[ka] == side[kb]:
                continue
            mb = meshes[kb][0]
            lo_b, hi_b = mb.bounds
            cand = np.nonzero(((xa > lo_b - 1e-3) & (xa < hi_b + 1e-3)).all(1))[0]
            if len(cand) == 0:
                continue
            try:
                ins = mb.contains(xa[cand])
            except Exception:
                continue
            if not ins.any():
                continue
            cand = cand[ins]
            was = meshes[kb][1].contains(meshes[ka][1].vertices[cand])
            cand = cand[~was]
            if len(cand) == 0:
                continue
            vb = mb.vertices
            nb_ = mb.vertex_normals
            d, j_ = cKDTree(vb).query(xa[cand], workers=-1)
            depth = np.maximum(-((xa[cand] - vb[j_]) * nb_[j_]).sum(1), 0)
            depth = np.minimum(depth, 0.03)
            mv = nb_[j_] * (0.5 * depth + 0.0005)[:, None]
            cur = push[ka][cand]
            better = np.linalg.norm(mv, axis=1) > np.linalg.norm(cur, axis=1)
            push[ka][cand[better]] = mv[better]
    for k in near_m:
        if not push[k].any():
            continue
        X, inv, tris = weld(parts[k]) if k not in welded else welded[k][:3]
        e = welded[k][3] if k in welded else edges_of(tris)
        pw = np.zeros((len(X), 3))
        np.add.at(pw, inv, push[k])
        cnt = np.bincount(inv, minlength=len(X))[:, None]
        pw /= np.maximum(cnt, 1)
        hit = np.abs(pw).sum(1) > 0
        pw = smooth(pw, e, 6, fixed=hit, lam=0.6)          # spread the bulge around the contact
        delta[k] = delta.get(k, 0.0) + pw[inv]
        if verbose:
            print(f"    contact {parts[k].name}: {int(hit.sum())} verts, max {np.abs(pw).max()*1000:.0f} mm")

    # ---- 3. displacement field for everything else (vessels, nerves, fascia, skin...)
    src_k = [k for k in delta if kind[k] == "muscle"]
    if src_k:
        sx = np.vstack([posed[k][2] for k in src_k])
        sd = np.vstack([np.broadcast_to(delta[k], posed[k][2].shape) for k in src_k])
        stree = cKDTree(sx)
        for k in posed:
            if k in delta or kind[k] == "bone":
                continue
            x = posed[k][2]
            kk = 16 if kind[k] == "skin" else 8
            d, j_ = stree.query(x, k=kk, workers=-1)
            w = 1.0 / (d + 0.002) ** 2
            v = (sd[j_] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
            fall = np.exp(-np.maximum(d[:, 0] - 0.004, 0) / (0.02 if kind[k] == "skin" else 0.01))
            delta[k] = v * (fall * np.clip((limb[k] - 0.5) * 2, 0, 1))[:, None]
    # ---- rest-space deltas (inverse of each vertex's skinning rotation)
    res = {}
    for k, dv in delta.items():
        Rv = posed[k][0]
        dr = np.einsum("nji,nj->ni", Rv, dv).astype(np.float32)
        if np.abs(dr).max() > 1e-4:
            res[k] = dr
    return res


# ------------------------------------------------------------------------------------------
# baking
# ------------------------------------------------------------------------------------------
# joint kind -> dof -> sample angles (degrees; 0 is implicit)
SAMPLES = {
    "elbow": {"flex": [45, 90, 120, 145]},
}


_JOB = {}


def _solve_job(args):
    jid, key, a = args
    parts, rig, lats = _JOB["parts"], _JOB["rig"], _JOB["lats"]
    j = next(x for x in rig["joints"] if x["id"] == jid)
    return solve_pose_lattice(parts, rig, j, {key: a}, lat=lats.get(jid))


def bake(parts: list[Part], rig: dict, samples: dict = SAMPLES, verbose: bool = True, lats: dict | None = None,
         workers: int = 8) -> list[dict]:
    """Stores sparse correctives in p.info['_corr'] = {global dof: (vertex idx, deltas (K,m,3))}
    and returns the manifest's per-dof sample table. Samples are solved in parallel (forked
    workers share the parts in memory)."""
    import multiprocessing as mp
    jobs, meta = [], []
    g = 0
    for j in rig["joints"]:
        kind = j["id"].split(".")[0]
        for d in j["dofs"]:
            angles = sorted(a for a in samples.get(kind, {}).get(d["id"], []) if d["min"] <= a <= d["max"])
            if angles:
                meta.append((g, j, d, angles))
                for a in angles:
                    jobs.append((j["id"], f"{j['id']}/{d['id']}", a))
            g += 1
    _JOB.update(parts=parts, rig=rig, lats=lats or {})
    if verbose:
        print(f"  baking {len(jobs)} pose samples on {workers} workers")
    with mp.get_context("fork").Pool(min(workers, max(1, len(jobs)))) as pool:
        results = pool.map(_solve_job, jobs, chunksize=1)
    out = dict(zip([(jb[1], jb[2]) for jb in jobs], results))
    table = []
    for g, j, d, angles in meta:
        per_part: dict[int, list] = {}
        for ai, a in enumerate(angles):
            for k, dr in out[(f"{j['id']}/{d['id']}", a)].items():
                per_part.setdefault(k, [None] * len(angles))[ai] = dr
        for k, lst in per_part.items():
            n = len(parts[k].positions)
            D = np.stack([np.zeros((n, 3), np.float32) if x is None else x for x in lst])
            idx = np.nonzero(np.abs(D).max((0, 2)) > 2e-4)[0]
            if len(idx):
                parts[k].info.setdefault("_corr", {})[g] = (idx, D[:, idx])
        table.append({"g": g, "joint": j["id"], "dof": d["id"], "angles": angles})
    return table


class CorrTexture:
    """Builds the RGBA16F corrective texture. Texel 0 is unused (index 0 = no corrective).
    Record at index i: (nBlocks); per block: (global dof, K), then K delta texels (x, y, z)."""

    def __init__(self):
        self.chunks = [np.zeros((1, 4), np.float32)]
        self.size = 1

    def add_part(self, corr: dict, n: int) -> np.ndarray:
        cix = np.zeros(n, np.uint32)
        if not corr:
            return cix
        blocks_of = {}
        for gd, (idx, D) in corr.items():
            for jj, v in enumerate(idx):
                blocks_of.setdefault(int(v), []).append((gd, D[:, jj]))
        verts = sorted(blocks_of)
        rows = []
        off = self.size
        for v in verts:
            bl = blocks_of[v][:4]
            cix[v] = off
            rec = [[len(bl), 0, 0, 0]]
            for gd, d in bl:
                rec.append([gd, len(d), 0, 0])
                rec += [[x, y, z, 0] for x, y, z in d]
            rows += rec
            off += len(rec)
        self.chunks.append(np.asarray(rows, np.float32))
        self.size = off
        return cix

    def finish(self, width: int = 2048) -> tuple[np.ndarray, int, int]:
        data = np.vstack(self.chunks)
        h = (len(data) + width - 1) // width
        out = np.zeros((h * width, 4), np.float16)
        out[: len(data)] = data.astype(np.float16)
        return out, width, h


# ------------------------------------------------------------------------------------------
# volumetric solve: all tissue around the joint embedded in one lattice
# ------------------------------------------------------------------------------------------
def arap_edges(dr: np.ndarray, x0: np.ndarray, e: np.ndarray, pin_w: np.ndarray, pin_x: np.ndarray,
               iters: int = 12) -> np.ndarray:
    """ARAP on an edge graph with per-edge rest vectors dr and soft positional pins."""
    n = len(x0)
    L = laplacian(n, e)
    solve = spla.factorized((L + sp.diags(pin_w)).tocsc())
    i, j = e[:, 0], e[:, 1]
    x = x0.copy()
    for _ in range(iters):
        dx = x[i] - x[j]
        S = np.zeros((n, 3, 3))
        o = np.einsum("ea,eb->eab", dr, dx)
        np.add.at(S, i, o)
        np.add.at(S, j, o)
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nba,ncb->nac", Vt, U)
        bad = np.linalg.det(R) < 0
        if bad.any():
            Vt[bad, 2] *= -1
            R[bad] = np.einsum("nba,ncb->nac", Vt[bad], U[bad])
        rhs_e = 0.5 * np.einsum("eab,eb->ea", R[i] + R[j], dr)
        b = np.zeros((n, 3))
        np.add.at(b, i, rhs_e)
        np.add.at(b, j, -rhs_e)
        b += pin_w[:, None] * pin_x
        x = np.stack([solve(b[:, k]) for k in range(3)], 1)
    return x


CORNERS = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])


class Lattice:
    """Rest-pose lattice of the limb tissue around one joint (cells inside the skin), with the
    bone nodes, the rim, and harmonic (bone-heat) weights of the distal segment."""

    def __init__(self, parts: list[Part], rig: dict, joint: dict, h: float = 0.005, radius: float = 0.13):
        self.h, self.radius = h, radius
        seg = joint["seg"]
        self.seg, self.par = seg, rig["segments"][seg]["parent"]
        self.distal = np.array(sorted(_distal_segments(rig, seg)))
        self.piv = piv = np.asarray(rig["segments"][seg]["pivot"])
        limb_set = np.r_[self.distal, [self.par]]
        self.near = {}
        for k, p in enumerate(parts):
            x = p.positions.astype(np.float64)
            if np.linalg.norm(x - piv, axis=1).min() < radius:
                self.near[k] = x
        kind = lambda k: "bone" if rigmod.bone_segment(parts[k]) is not None else ("skin" if parts[k].id == "MH_skin" else "soft")
        self.kind = {k: kind(k) for k in self.near}
        skin_k = [k for k in self.near if self.kind[k] == "skin"]
        bone_k = [k for k in self.near if self.kind[k] == "bone"]
        nb = self.nb = int(np.ceil(2 * radius / h))
        lo = self.lo = piv - radius
        ci = np.stack(np.meshgrid(*[np.arange(nb)] * 3, indexing="ij"), -1).reshape(-1, 3)
        cc = lo + (ci + 0.5) * h
        keep = np.linalg.norm(cc - piv, axis=1) < radius
        ci, cc = ci[keep], cc[keep]
        sx = np.vstack([self.near[k] for k in skin_k])
        sn = np.vstack([parts[k].normals for k in skin_k]).astype(np.float64)
        _, js = cKDTree(sx).query(cc, workers=-1)
        inside = ((cc - sx[js]) * sn[js]).sum(1) < 0.75 * h
        tk = list(self.near)
        allx = np.vstack([self.near[k] for k in tk])
        allsk = np.vstack([parts[k].info["_skin"] for k in tk])
        w0 = allsk[:, 2] / 255.0
        allg = np.isin(allsk[:, 0], limb_set) * w0 + np.isin(allsk[:, 1], limb_set) * (1 - w0)
        allf = np.isin(allsk[:, 0], self.distal) * w0 + np.isin(allsk[:, 1], self.distal) * (1 - w0)
        atree = cKDTree(allx)
        _, ja = atree.query(cc, workers=-1)
        ci = ci[inside & (allg[ja] > 0.5)]
        self.ncells = len(ci)
        cn = (ci[:, None, :] + CORNERS[None]).reshape(-1, 3)
        key = (cn[:, 0] * (nb + 1) + cn[:, 1]) * (nb + 1) + cn[:, 2]
        self.ukey, inv = np.unique(key, return_inverse=True)
        cell_nodes = inv.reshape(-1, 8)
        ijk = np.stack([self.ukey // ((nb + 1) ** 2), (self.ukey // (nb + 1)) % (nb + 1), self.ukey % (nb + 1)], 1)
        X = self.X = lo + ijk * h
        n = self.n = len(X)
        pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
        e = np.vstack([cell_nodes[:, [a, b]] for a, b in pairs])
        self.e = np.unique(np.sort(e, 1), axis=0)
        bx = np.vstack([self.near[k] for k in bone_k])
        bnrm = np.vstack([parts[k].normals for k in bone_k]).astype(np.float64)
        bseg = np.concatenate([np.full(len(self.near[k]), rigmod.bone_segment(parts[k])) for k in bone_k])
        db, jb = cKDTree(bx).query(X, workers=-1)
        self.in_bone = (db < 0.0025) | ((((X - bx[jb]) * bnrm[jb]).sum(1) < 0) & (db < 0.012))
        self.bone_x, self.bone_n, self.bone_seg = bx, bnrm, bseg
        # rest signed distance of each node to the nearest bone surface (positive = outside)
        self.rest_dep = ((X - bx[jb]) * bnrm[jb]).sum(1)
        self.bseg = bseg[jb]
        self.rim = np.linalg.norm(X - piv, axis=1) > radius - 2.5 * h
        # harmonic distal fraction: 1 on distal bones, 0 on other bones, rim keeps the current
        # weights, smooth (Laplace) in between
        # rim values from the nearest limb tissue (never the trunk lying beside the limb)
        limbv = allg > 0.5
        _, jn = cKDTree(allx[limbv]).query(X, workers=-1)
        fixed = self.in_bone | self.rim
        val = np.where(self.in_bone, np.isin(self.bseg, self.distal).astype(float), allf[limbv][jn])
        L = laplacian(n, self.e).tocsr()
        free = ~fixed
        A = L[free][:, free].tocsc()
        b = -L[free][:, fixed] @ val[fixed]
        f = val.copy()
        if free.any():
            f[free] = spla.spsolve(A, b)
        self.f = np.clip(f, 0, 1)

    def interp(self, x: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trilinear interpolation of a node field at points x; returns (values, valid mask)."""
        q = (x - self.lo) / self.h
        i0 = np.floor(q).astype(np.int64)
        fr = q - i0
        nb = self.nb
        ok = ((i0 >= 0) & (i0 < nb)).all(1)
        idx = np.full((len(x), 8), -1, np.int64)
        for c, (a, b, cc) in enumerate(CORNERS):
            kk = ((i0[:, 0] + a) * (nb + 1) + (i0[:, 1] + b)) * (nb + 1) + (i0[:, 2] + cc)
            pos = np.clip(np.searchsorted(self.ukey, kk), 0, len(self.ukey) - 1)
            idx[:, c] = np.where((self.ukey[pos] == kk) & ok, pos, -1)
        valid = (idx >= 0).all(1)
        w = np.stack([np.where(a, fr[:, 0], 1 - fr[:, 0]) * np.where(b, fr[:, 1], 1 - fr[:, 1]) *
                      np.where(cc, fr[:, 2], 1 - fr[:, 2]) for a, b, cc in CORNERS], 1)
        sh = (len(x),) + field.shape[1:]
        out = (field[np.maximum(idx, 0)] * w.reshape(len(x), 8, *([1] * (field.ndim - 1)))).sum(1).reshape(sh)
        return out, valid

    def rim_fade(self, x: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(x - self.piv, axis=1)
        return np.clip((self.radius - 4 * self.h - r) / (4 * self.h), 0, 1)


def lattice_weights(parts: list[Part], rig: dict, kinds=("elbow",), verbose=True) -> dict[str, Lattice]:
    """Bone-heat skinning weights around the given joints, for all soft tissue and the skin."""
    lats = {}
    for j in rig["joints"]:
        if j["id"].split(".")[0] not in kinds:
            continue
        lat = Lattice(parts, rig, j)
        lats[j["id"]] = lat
        changed = 0
        for k, x in lat.near.items():
            if lat.kind[k] == "bone":
                continue
            fv, ok = lat.interp(x, lat.f)
            fade = lat.rim_fade(x) * ok
            if not (fade > 0).any():
                continue
            sk = parts[k].info["_skin"].copy()
            w0 = sk[:, 2] / 255.0
            f_old = np.isin(sk[:, 0], lat.distal) * w0 + np.isin(sk[:, 1], lat.distal) * (1 - w0)
            g_old = np.isin(sk[:, 0], np.r_[lat.distal, [lat.par]]) * w0 + np.isin(sk[:, 1], np.r_[lat.distal, [lat.par]]) * (1 - w0)
            m = (fade > 0) & (g_old > 0.5)
            fnew = fade * fv + (1 - fade) * f_old
            sk[m, 0] = lat.seg
            sk[m, 1] = lat.par
            sk[m, 2] = np.round(np.clip(fnew[m], 0, 1) * 255)
            parts[k].info["_skin"] = sk
            changed += int(m.sum())
        if verbose:
            print(f"  bone-heat weights {j['id']}: {lat.ncells} cells, {lat.n} nodes, {changed} vertices")
    return lats


def solve_pose_lattice(parts: list[Part], rig: dict, joint: dict, pose: dict[str, float],
                       lat: Lattice | None = None, verbose: bool = False) -> dict[int, np.ndarray]:
    import trimesh
    lat = lat or Lattice(parts, rig, joint)
    Rm, T = segment_transforms(rig, pose)
    seg, par, piv, distal = lat.seg, lat.par, lat.piv, lat.distal
    X, e, n, h = lat.X, lat.e, lat.n, lat.h
    in_bone = lat.in_bone
    # ---- node pose by skinning with the harmonic weights (smooth: no tears)
    sk_n = np.zeros((n, 4), np.uint8)
    sk_n[:, 0], sk_n[:, 1] = seg, par
    sk_n[:, 2] = np.round(lat.f * 255)
    Rn, tn = vertex_transforms(sk_n, Rm, T)
    Xp = apply(Rn, tn, X)
    pin_w = np.full(n, 1e-3)
    pin_x = Xp.copy()
    sb_ = lat.bseg[in_bone]
    pin_x[in_bone] = np.einsum("nij,nj->ni", Rm[sb_], X[in_bone]) + T[sb_]
    pin_w[in_bone] = 100.0
    pin_w[lat.rim & ~in_bone] = 20.0
    # ---- muscle contraction: nodes inside a muscle crossing the joint take its rest shape
    Mn = np.tile(np.eye(3), (n, 1, 1))
    for k, x in lat.near.items():
        p = parts[k]
        if p.system != "muscular" or lat.kind[k] == "bone":
            continue
        sk = p.info["_skin"]
        w0 = sk[:, 2] / 255.0
        f = np.isin(sk[:, 0], distal) * w0 + np.isin(sk[:, 1], distal) * (1 - w0)
        if not (f.min() < 0.3 and f.max() > 0.7):
            continue
        xp = apply(*vertex_transforms(sk, Rm, T), x)
        cen = x.mean(0)
        _, _, Vt = np.linalg.svd(x - cen, full_matrices=False)
        a = Vt[0]
        t = (x - cen) @ a
        u = (t - t.min()) / max(np.ptp(t), 1e-9)
        capA, capB = u < 0.08, u > 0.92
        s = np.linalg.norm(xp[capA].mean(0) - xp[capB].mean(0)) / max(np.linalg.norm(x[capA].mean(0) - x[capB].mean(0)), 1e-6)
        sb = float(np.clip(1.0 + (s - 1.0) / 0.75, 0.6, 1.3))
        if abs(sb - 1) < 0.02:
            continue
        lo_m, hi_m = x.min(0) - h, x.max(0) + h
        cand = np.nonzero(((X > lo_m) & (X < hi_m)).all(1) & ~in_bone)[0]
        if not len(cand):
            continue
        try:
            ins = trimesh.Trimesh(x, p.indices.reshape(-1, 3), process=False).contains(X[cand])
        except Exception:
            continue
        cand = cand[ins]
        tc = ((X[cand] - cen) @ a - t.min()) / max(np.ptp(t), 1e-9)
        bel = np.clip(np.minimum(tc, 1 - tc) / 0.25, 0, 1)
        si = 1.0 + (sb - 1.0) * bel
        aa = np.outer(a, a)
        Mn[cand] = si[:, None, None] * aa + (1.0 / np.sqrt(si))[:, None, None] * (np.eye(3) - aa)
        if verbose:
            print(f"    {p.name}: length x{s:.2f} -> belly x{sb:.2f} ({len(cand)} nodes)")
    dr = 0.5 * np.einsum("eab,eb->ea", Mn[e[:, 0]] + Mn[e[:, 1]], X[e[:, 0]] - X[e[:, 1]])
    # posed bone surfaces (rigid)
    pbx = np.einsum("nij,nj->ni", Rm[lat.bone_seg], lat.bone_x) + T[lat.bone_seg]
    pbn = np.einsum("nij,nj->ni", Rm[lat.bone_seg], lat.bone_n)
    ptree = cKDTree(pbx)

    def bone_collide(Y, pin_w, pin_x, tag):
        """Tissue nodes that ended up inside (or too close to) a bone are held at its surface."""
        for it in range(3):
            d, j = ptree.query(Y, workers=-1)
            dep = ((Y - pbx[j]) * pbn[j]).sum(1)
            clear = np.minimum(np.maximum(lat.rest_dep, 0.0), 0.002)
            hit = ~in_bone & (dep < clear - 0.0005) & (d < 0.02)
            if not hit.any():
                break
            pin_x, pin_w = pin_x.copy(), pin_w.copy()
            pin_x[hit] = Y[hit] + pbn[j[hit]] * (clear[hit] - dep[hit])[:, None]
            pin_w[hit] = 50.0
            Y = arap_edges(dr, Y, e, pin_w, pin_x, iters=6)
            if verbose:
                print(f"    bone collision ({tag}) {it}: {int(hit.sum())} nodes, max {(clear[hit]-dep[hit]).max()*1000:.0f} mm")
        return Y, pin_w, pin_x

    Y = arap_edges(dr, Xp, e, pin_w, pin_x)
    if verbose:
        dd = np.linalg.norm(Y - Xp, axis=1)
        print(f"    arap: max node move {dd.max()*1000:.0f} mm (p99 {np.quantile(dd, 0.99)*1000:.0f})")
    Y, pin_w, pin_x = bone_collide(Y, pin_w, pin_x, "arap")
    # ---- flexion-side contact: distal and proximal tissue meet at the bisecting plane
    child = [i for i, sg in enumerate(rig["segments"]) if sg["parent"] == seg]
    p_rest = np.asarray(rig["segments"][par]["pivot"]) - piv
    d_rest = (np.asarray(rig["segments"][child[0]]["pivot"]) - piv) if child else -p_rest
    c = Rm[par] @ piv + T[par]
    up = Rm[par] @ (p_rest / np.linalg.norm(p_rest))
    dn = Rm[seg] @ (d_rest / np.linalg.norm(d_rest))
    if np.arccos(np.clip(up @ dn, -1, 1)) < np.radians(150):
        nrm = (up - dn) / np.linalg.norm(up - dn)
        bis = (up + dn) / np.linalg.norm(up + dn)
        n0 = p_rest / np.linalg.norm(p_rest)
        s0 = (X - piv) @ n0
        fn = lat.f
        for it in range(3):
            s_ = (Y - c) @ nrm
            front = ((Y - c) @ bis) > 0.01
            pen = np.where(fn >= 0.5, s_ - np.maximum(s0, 0), -s_ - np.maximum(-s0, 0))
            hit = front & (pen > 0) & ~in_bone
            if not hit.any():
                break
            sgn = np.where(fn >= 0.5, -1.0, 1.0)
            pin_x, pin_w = pin_x.copy(), pin_w.copy()
            pin_x[hit] = Y[hit] + (sgn[hit] * pen[hit])[:, None] * nrm
            pin_w[hit] = 20.0
            Y = arap_edges(dr, Y, e, pin_w, pin_x, iters=6)
            if verbose:
                print(f"    contact {it}: {int(hit.sum())} nodes, max pen {pen[hit].max()*1000:.0f} mm")
    Y, pin_w, pin_x = bone_collide(Y, pin_w, pin_x, "contact")
    # ---- carry every structure along
    D = Y - Xp                                     # lattice correction of the skinned lattice
    res = {}
    for k, x in lat.near.items():
        if lat.kind[k] == "bone":
            continue
        dv, ok = lat.interp(x, D)
        sk = parts[k].info["_skin"]
        Rv, _ = vertex_transforms(sk, Rm, T)
        w0 = sk[:, 2] / 255.0
        g = np.isin(sk[:, 0], np.r_[distal, [par]]) * w0 + np.isin(sk[:, 1], np.r_[distal, [par]]) * (1 - w0)
        fade = lat.rim_fade(x) * ok * np.clip((g - 0.5) * 2, 0, 1)
        dv = dv * fade[:, None]
        dr_ = np.einsum("nji,nj->ni", Rv, dv).astype(np.float32)
        if np.abs(dr_).max() > 1e-4:
            res[k] = dr_
    return res
