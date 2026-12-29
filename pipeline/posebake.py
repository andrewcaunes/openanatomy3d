"""Baked pose correctives: realistic soft-tissue shapes on top of the viewer's skinning.

The viewer poses the body with dual-quaternion skinning (rigid bones, smooth blends; see rig.py
and skinweights.py). For each joint degree of freedom, at a few sample angles, all tissue around
the joint is embedded in a lattice and solved as-rigid-as-possible with: rigid bones, muscles
crossing the joint contracting / stretching between their attachments at constant volume,
tissue kept out of bone, flexion-side contact, then delta mush on the skin. The difference to
plain skinning is stored as rest-space corrective deltas, interpolated by angle in the viewer.
Each sample is cached on disk (keyed by the inputs and the code), so only what changed re-bakes.
"""
from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pathlib import Path

from common import Part, vertex_normals
import rig as rigmod
from skinning import (segment_transforms, vertex_transforms, apply, laplacian, smooth,
                      _distal_segments, weld, edges_of)
from skinweights import (PELVIC_HANGING, Lattice, lattice_weights, _weights_matrix, _topk, CORNERS, RADIUS, CELL,
                         AXILLA, TUBES)


from posesamples import SAMPLES


_JOB = {}


def todo_any(jobs, cfile) -> bool:
    return any(not cfile(jb).exists() for jb in jobs)


def _solve_indexed(ij):
    return ij[0], _solve_job(ij[1])


def _solve_job(args):
    jid, key, a = args
    parts, rig, lats = _JOB["parts"], _JOB["rig"], _JOB["lats"]
    j = next(x for x in rig["joints"] if x["id"] == jid)
    return solve_pose_lattice(parts, rig, j, {key: a}, lat=lats.get(jid))


BAKE_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "build" / "bake"


def bake(parts: list[Part], rig: dict, samples: dict = SAMPLES, verbose: bool = True, lats: dict | None = None,
         workers: int = 4) -> list[dict]:
    """Stores sparse correctives in p.info['_corr'] = {global dof: (vertex idx, deltas (K,m,3))}
    and returns the manifest's per-dof sample table. Samples are solved in parallel (forked
    workers share the parts in memory; few of them, to keep the machine responsive) and cached
    on disk by (geometry + weights, code, joint, dof, angle): only new or changed ones are solved."""
    import json
    import multiprocessing as mp
    from common import code_hash, parts_hash
    here = Path(__file__).resolve().parent
    key0 = (parts_hash(parts, "_skin") + code_hash(here / "skinning.py", here / "skinweights.py", here / "posebake.py",
                                                    here / "rig.py") + str(bool(os.environ.get("SKIN"))) + json.dumps(rig["segments"]) +
            json.dumps(rig["joints"]))
    import hashlib
    key0 = hashlib.sha1(key0.encode()).hexdigest()[:16]
    BAKE_CACHE.mkdir(parents=True, exist_ok=True)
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
    if todo_any(jobs, cfile := (lambda jb: BAKE_CACHE / f"{key0}-{jb[1].replace('/', '_')}-{jb[2]}.npz")):
        _JOB["sdf"] = BoneSDF(parts, rig)          # built once, shared by the forked workers
    out, todo = {}, []
    for jb in jobs:
        f = cfile(jb)
        if f.exists():
            z = np.load(f)
            out[(jb[1], jb[2])] = {int(k): z[k] for k in z.files}
        else:
            todo.append(jb)
    if verbose:
        print(f"  pose samples: {len(jobs) - len(todo)} cached, {len(todo)} to solve on {workers} workers")
    if todo:
        # each sample is saved as soon as it is solved: an interrupted bake resumes where it stopped
        with mp.get_context("fork").Pool(min(workers, len(todo))) as pool:
            for n, (i, res) in enumerate(pool.imap_unordered(_solve_indexed, list(enumerate(todo)), chunksize=1), 1):
                jb = todo[i]
                out[(jb[1], jb[2])] = res
                np.savez(cfile(jb), **{str(k): v for k, v in res.items()})
                if verbose and n % 6 == 0:
                    print(f"    {n}/{len(todo)} pose samples solved", flush=True)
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



def _delta_mush(p: Part, x: np.ndarray, dv: np.ndarray, Rm, T, region: np.ndarray, iters: int = 24) -> np.ndarray:
    """Delta mush on the skin: smooth the posed surface, then add back each vertex's rest detail
    (offset from the smoothed rest surface) rotated with its skinning. Removes the folds and
    crumples of blended skinning in the armpit / groin / elbow pit while keeping surface detail.
    Returns the new posed-space correction (on top of plain skinning)."""
    Rv, tv = vertex_transforms(p.info["_skin"], Rm, T, p.info.get("_cor"), x)
    xp = apply(Rv, tv, x)
    y = xp + dv
    f = p.indices.reshape(-1, 3)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if "_mush_rest" not in p.info:
        p.info["_mush_rest"] = smooth(x, e, iters)
    xs = p.info["_mush_rest"]
    ys = smooth(y, e, iters)
    y2 = ys + np.einsum("nij,nj->ni", Rv, x - xs)
    return dv + region[:, None] * (y2 - y)


PUSH_CLEAR = 0.0015      # m: tissue that touched a bone at rest keeps up to this much clearance in pose


CORR_SMOOTH = 0.02       # m, along each structure's surface


def smooth_field(p: Part, f: np.ndarray, sigma: float) -> np.ndarray:
    """Implicit diffusion (I + sigma^2/1.5 L) of a per-vertex field over the part's welded surface."""
    X, inv, tris = weld(p)
    n = len(X)
    e = edges_of(tris)
    if len(e) == 0:
        return f
    first = np.zeros(n, int)
    first[inv] = np.arange(len(inv))
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l ** 2, (e[:, 0], e[:, 1])), shape=(n, n))
    A = A + A.T
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    out = spla.splu((sp.identity(n) + (sigma ** 2 / 1.5) * L).tocsc()).solve(np.ascontiguousarray(f[first], np.float64))
    return out[inv]


class BoneSDF:
    """Signed distance to the bones of each rig segment (m, inside < 0) on rest-space grids,
    from the same winding-number grids as the viewer's collision check (collide.py), kept in
    float: trilinear value and gradient at any point of a segment's (rigid) rest frame."""

    def __init__(self, parts: list[Part], rig: dict):
        from collide import _signed_distance, STEP
        self.h = STEP
        self.g = {}
        bf: dict[int, list] = {}
        for p in parts:
            sg = rigmod.bone_segment(p)
            if sg is not None:
                bf.setdefault(sg, []).append((p.positions.astype(np.float64),
                                              np.asarray(p.indices, np.int64).reshape(-1, 3)))
        for sg, meshes in bf.items():
            x = np.vstack([m[0] for m in meshes])
            lo = np.round(x.min(0) - 0.01, 5)
            dims = np.ceil((x.max(0) + 0.01 - lo) / STEP).astype(int) + 1
            self.g[sg] = (lo, dims, _signed_distance(meshes, lo, dims).astype(np.float32))

    def query(self, sg: int, loc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(value (n,), gradient (n,3)) at rest-frame points; +1 m and zero gradient off the grid."""
        lo, dims, G = self.g[sg]
        u = (loc - lo) / self.h
        i0 = np.floor(u).astype(int)
        ok = ((i0 >= 0) & (i0 < dims - 1)).all(1)
        val = np.full(len(loc), 1.0)
        grad = np.zeros((len(loc), 3))
        if not ok.any():
            return val, grad
        i, f = i0[ok], u[ok] - i0[ok]
        c = np.empty((len(i), 2, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                for d in (0, 1):
                    c[:, a, b, d] = G[i[:, 0] + a, i[:, 1] + b, i[:, 2] + d]
        fx, fy, fz = f[:, 0, None, None], f[:, 1, None], f[:, 2]
        cx = c[:, 0] * (1 - fx) + c[:, 1] * fx                      # (n,2,2) over y,z
        cxy = cx[:, 0] * (1 - fy) + cx[:, 1] * fy                   # (n,2) over z
        val[ok] = cxy[:, 0] * (1 - fz) + cxy[:, 1] * fz
        gz = cxy[:, 1] - cxy[:, 0]
        gy_ = cx[:, 1] - cx[:, 0]
        gy = gy_[:, 0] * (1 - fz) + gy_[:, 1] * fz
        gx_ = c[:, 1] - c[:, 0]
        gx_y = gx_[:, 0] * (1 - f[:, 1, None]) + gx_[:, 1] * f[:, 1, None]
        gx = gx_y[:, 0] * (1 - fz) + gx_y[:, 1] * fz
        grad[ok] = np.stack([gx, gy, gz], 1) / self.h
        return val, grad

    def depth(self, y: np.ndarray, Rm, T, segs) -> tuple[np.ndarray, np.ndarray]:
        """Nearest bone over `segs` at posed points: (signed distance, outward unit normal, posed)."""
        best = np.full(len(y), 1.0)
        nrm = np.zeros_like(y)
        for sg in segs:
            if sg not in self.g:
                continue
            loc = (y - T[sg]) @ Rm[sg]                               # R^T (y - T)
            v, g = self.query(sg, loc)
            m = v < best
            best[m] = v[m]
            gp = g[m] @ Rm[sg].T
            nrm[m] = gp / np.maximum(np.linalg.norm(gp, axis=1, keepdims=True), 1e-9)
        return best, nrm


def _tear(p: Part, y: np.ndarray) -> float:
    """p99.9 edge stretch over the median of posed positions y (as audit.py's tear)."""
    X, inv, tris = weld(p)
    e = edges_of(tris)
    if len(e) == 0:
        return 1.0
    first = np.zeros(len(X), int)
    first[inv] = np.arange(len(inv))
    L0 = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
    ok = L0 > 1.5e-3
    if ok.sum() < 20:
        return 1.0
    yw = y[first]
    r = np.linalg.norm(yw[e[ok, 0]] - yw[e[ok, 1]], axis=1) / L0[ok]
    return float(np.percentile(r, 99.9) / max(np.median(r), 0.5))


def _guard(p: Part, y0: np.ndarray, d: np.ndarray, slack: float = 0.5) -> float:
    """Share of the displacement d a structure posed at y0 takes: d must not tear it much more
    than it is torn at y0. 1, 0.5, 0.25 or 0."""
    t0 = _tear(p, y0)
    for f in (1.0, 0.5, 0.25):
        if _tear(p, y0 + f * d) <= max(1.25 * t0, t0 + slack):
            return f
    return 0.0


def _tear_guard(p: Part, x: np.ndarray, dv: np.ndarray, Rm, T) -> float:
    """Share of the lattice correction a structure takes: the correction must not tear it more than
    its own skinning does. At hip flexion 150 the lattice pulled the gluteus maximus into the iliac
    wing (tear x21)."""
    Rv, tv = vertex_transforms(p.info["_skin"], Rm, T, p.info.get("_cor"), x)
    return _guard(p, apply(Rv, tv, x), dv)


PUSH_SMOOTH = (0.02, 0.04)   # m: a bone push spreads over this much of the structure's surface (the
                             # wider one where the narrower tears it); 1 cm tore the gluteus maximus
PUSH_SLACK = 1.0             # a push may raise the tear (p99.9 stretch) by this much


def _bone_push(p: Part, x: np.ndarray, dv: np.ndarray, Rm, T, sdf: BoneSDF, segs, rounds: int = 6,
               smooth: float = PUSH_SMOOTH[0], path: list | None = None) -> np.ndarray:
    """The structure's actual posed surface (its own skinning, centres of rotation included, plus the
    lattice correction dv) can still cut into a bone: a muscle crossing a joint takes the chord
    between its ends where it should wrap round the bone end (triceps over the back of the elbow).
    Vertices that were outside the bones at rest and are inside them (or closer than their rest
    clearance) in pose are pushed out along the bone's distance gradient. The push is the smoothest
    field (screened over PUSH_SMOOTH along the surface) that gives each such vertex its clearance:
    a push diffused a few edges from fixed vertices made steps that tore the gluteus maximus x16 at
    hip flexion 150. Returns the extra posed-space displacement."""
    I = np.broadcast_to(np.eye(3), (len(Rm), 3, 3))
    r0, _ = sdf.depth(x, I, np.zeros((len(Rm), 3)), segs)
    near = (r0 > -0.0005) & (r0 < 0.03)                 # outside the bone at rest, close to it
    if not near.any():
        return np.zeros_like(x)
    Rv, tv = vertex_transforms(p.info["_skin"], Rm, T, p.info.get("_cor"), x)
    y0 = apply(Rv, tv, x) + dv
    clear = np.clip(r0, 0.0, PUSH_CLEAR)
    X, inv, tris = weld(p)
    n = len(X)
    first = np.zeros(n, int)
    first[inv] = np.arange(len(inv))
    e = edges_of(tris)
    if len(e) == 0:
        return np.zeros_like(x)
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l ** 2, (e[:, 0], e[:, 1])), shape=(n, n))
    A = A + A.T
    L = (smooth ** 2 / 1.5) * (sp.diags(np.asarray(A.sum(1)).ravel()) - A)
    push = np.zeros((n, 3))
    target = np.zeros((n, 3))
    has = np.zeros(n, bool)
    nearw, clw = near[first], clear[first]
    # a vertex carried right through a thin bone (the gluteus minimus, carried by the trochanter
    # through the iliac wing in a split) ends outside it on the wrong side, which the distance alone
    # does not see: follow the joint's path from rest; a vertex that enters a bone and is out of it
    # again at the end is held where it entered
    through = np.zeros(n, bool)
    back = np.zeros((n, 3))
    if path and p.system in ("muscular", "connective"):
        # (vessels and nerves sweep transiently through the clavicle or the humeral head along an
        # arm raise and end rightly on its far side: only flat tissue lying on a bone is held)
        y0w = y0[first]
        sk_w = p.info["_skin"][first]
        cor = p.info.get("_cor")
        cor_w = None if cor is None else cor[first]
        entered = np.full(n, -1)
        entry = np.zeros((n, 3))
        entry_n = np.zeros((n, 3))
        Rp, Tp = path[0]
        prev = xw = x[first]
        # tissue sunk a little into a bone in the source data (a third of the gluteus minimus lies
        # in the ilium) starts inside it
        emb = (r0[first] <= -0.0005) & (r0[first] > -0.012)
        for sg in segs:
            if sg in sdf.g:
                loc = (xw - Tp[sg]) @ Rp[sg]
                v_, g_ = sdf.query(sg, loc)
                new = emb & (entered < 0) & (v_ < -0.0005)
                entered[new], entry[new], entry_n[new] = sg, loc[new], g_[new]
        for Rs, Ts in path[1:]:
            Rv_s, tv_s = vertex_transforms(sk_w, Rs, Ts, cor_w, xw)
            ys = apply(Rv_s, tv_s, xw)
            for sg in segs:
                if sg not in sdf.g:
                    continue
                v_, _ = sdf.query(sg, (ys - Ts[sg]) @ Rs[sg])
                new = ((nearw & (r0[first] < 0.01)) | emb) & (entered < 0) & (v_ < -0.0005)
                entered[new] = sg
                entry[new] = (prev[new] - Tp[sg]) @ Rp[sg]
                entry_n[new] = sdf.query(sg, entry[new])[1]
            prev, Rp, Tp = ys, Rs, Ts
        for sg in np.unique(entered[entered >= 0]):
            ii = np.nonzero(entered == sg)[0]
            v_, g_ = sdf.query(sg, (y0w[ii] - T[sg]) @ Rm[sg])
            out = (v_ > 0) & ((g_ * entry_n[ii]).sum(1) < 0)     # out of it on the other side
            ii = ii[out]
            b_ = entry[ii] @ Rm[sg].T + T[sg] - y0w[ii]
            ok = np.linalg.norm(b_, axis=1) < 0.025              # a wall's thickness, not a sweep
            through[ii[ok]] = True
            back[ii[ok]] = b_[ok]
    for _ in range(rounds):
        yw = y0[first] + push
        dep, nrm = sdf.depth(yw, Rm, T, segs)
        hit = nearw & (dep < clw - 0.0003) & ~through
        hit |= through
        if not hit.any():
            break
        target[through] = back[through]
        hit_d = hit & ~through
        target[hit_d] = push[hit_d] + nrm[hit_d] * (clw[hit_d] - dep[hit_d])[:, None]
        has |= hit
        w = np.where(has, 50.0, 1.0)
        push = spla.splu((sp.diags(w) + L).tocsc()).solve(w[:, None] * target)
    return push[inv]


def solve_pose_lattice(parts: list[Part], rig: dict, joint: dict, pose: dict[str, float],
                       lat: Lattice | None = None, verbose: bool = False) -> dict[int, np.ndarray]:
    import trimesh
    lat = lat or Lattice(parts, rig, joint)
    Rm, T = segment_transforms(rig, pose)
    path = [segment_transforms(rig, {k_: v_ * f_ for k_, v_ in pose.items()}) for f_ in np.linspace(0, 1, 13)]
    seg, par, piv, distal = lat.seg, lat.par, lat.piv, lat.distal
    root_seg = next(i for i, sg in enumerate(rig["segments"]) if sg["parent"] is None)
    side_x = 1.0 if joint["id"].endswith(".L") else -1.0 if joint["id"].endswith(".R") else 0.0
    X, e, n, h = lat.X, lat.e, lat.n, lat.h
    in_bone = lat.in_bone
    # ---- node pose by skinning with the harmonic weights (smooth: no tears)
    sk_n = _topk(lat.W)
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
        f = _weights_matrix(sk, len(Rm))[:, distal].sum(1)
        if not (f.min() < 0.3 and f.max() > 0.7):
            continue
        xp = apply(*vertex_transforms(sk, Rm, T, p.info.get("_cor"), x), x)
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
        big = dd > 0.05
        if big.any():
            S_ = [sg["name"] for sg in rig["segments"]]
            sk_ = sk_n[big]
            from collections import Counter
            print(f"      {int(big.sum())} nodes >5cm; rest offset from pivot (mm):",
                  np.round((X[big] - piv).mean(0) * 1000), "rim", int(lat.rim[big].sum()), "bone", int(in_bone[big].sum()),
                  Counter((S_[a_], S_[b_], int(w_) // 32) for a_, b_, w_ in sk_[:, :3]).most_common(6))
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
    sdf = _JOB.get("sdf")
    if sdf is None:
        sdf = _JOB["sdf"] = BoneSDF(parts, rig)
    push_segs = sorted({par, *distal.tolist()} if hasattr(distal, "tolist") else {par, *distal})
    D = Y - Xp                                     # lattice correction of the skinned lattice
    res = {}
    for k, x in lat.near.items():
        if lat.kind[k] == "bone" or (lat.kind[k] == "skin" and not os.environ.get("SKIN")):
            continue                 # the skin is not shipped for now (build.KEEP_SKIN)
        if PELVIC_HANGING.search(parts[k].name):
            continue                 # genitals: moved by the trunk alone (skinweights)
        sk_ = parts[k].info["_skin"]
        if par == root_seg and (sk_[:, 4] == 255).all() and (sk_[:, 0] == par).all():
            # a structure moved by the trunk alone, on the midline or across it (pyramidalis,
            # perineum, larynx): the lattice of one hip or shoulder tore it
            xm = float(np.median(parts[k].positions[:, 0]))
            if abs(xm) < 0.015 or xm * side_x < 0:
                continue
        dv, ok = lat.interp(x, D, None if parts[k].system == "muscular" else lat.vertex_side(parts[k].info["_skin"]))
        sk = parts[k].info["_skin"]
        Rv, _ = vertex_transforms(sk, Rm, T)
        g = _weights_matrix(sk, len(Rm))[:, np.r_[distal, [par]]].sum(1)
        fade = lat.rim_fade(x) * ok * np.clip((g - 0.5) * 2, 0, 1)
        dv = dv * fade[:, None]
        if lat.kind[k] == "skin":
            dv = _delta_mush(parts[k], x, dv, Rm, T, lat.rim_fade(x))
        else:
            # the lattice field, sampled per vertex (and per side of a cut), varies within a
            # structure: alone it tore the vessels of the axilla apart. Smoothed along the
            # structure's own surface it moves it as a whole.
            dv = smooth_field(parts[k], dv, CORR_SMOOTH)
            dv = dv * _tear_guard(parts[k], x, dv, Rm, T)
            Rv0, tv0 = vertex_transforms(parts[k].info["_skin"], Rm, T, parts[k].info.get("_cor"), x)
            y0 = apply(Rv0, tv0, x) + dv
            for sm in PUSH_SMOOTH:
                push = _bone_push(parts[k], x, dv, Rm, T, sdf, push_segs, smooth=sm, path=path)
                f = _guard(parts[k], y0, push, PUSH_SLACK) if np.abs(push).max() > 1e-5 else 1.0
                if f == 1.0:
                    break
            dv = dv + f * push
        dr_ = np.einsum("nji,nj->ni", Rv, dv).astype(np.float32)
        if np.abs(dr_).max() > 1e-4:
            res[k] = dr_
    return res
