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
                      _distal_segments)
from skinweights import (Lattice, lattice_weights, _weights_matrix, _top2, CORNERS, RADIUS, CELL,
                         AXILLA, TUBES)


from posesamples import SAMPLES


_JOB = {}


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
                                                    here / "rig.py") + json.dumps(rig["segments"]) +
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
    cfile = lambda jb: BAKE_CACHE / f"{key0}-{jb[1].replace('/', '_')}-{jb[2]}.npz"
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
        with mp.get_context("fork").Pool(min(workers, len(todo))) as pool:
            results = pool.map(_solve_job, todo, chunksize=1)
        for jb, res in zip(todo, results):
            out[(jb[1], jb[2])] = res
            np.savez(cfile(jb), **{str(k): v for k, v in res.items()})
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
    Rv, tv = vertex_transforms(p.info["_skin"], Rm, T)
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


def solve_pose_lattice(parts: list[Part], rig: dict, joint: dict, pose: dict[str, float],
                       lat: Lattice | None = None, verbose: bool = False) -> dict[int, np.ndarray]:
    import trimesh
    lat = lat or Lattice(parts, rig, joint)
    Rm, T = segment_transforms(rig, pose)
    seg, par, piv, distal = lat.seg, lat.par, lat.piv, lat.distal
    X, e, n, h = lat.X, lat.e, lat.n, lat.h
    in_bone = lat.in_bone
    # ---- node pose by skinning with the harmonic weights (smooth: no tears)
    sk_n = _top2(lat.W)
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
    D = Y - Xp                                     # lattice correction of the skinned lattice
    res = {}
    for k, x in lat.near.items():
        if lat.kind[k] == "bone":
            continue
        dv, ok = lat.interp(x, D, None if parts[k].system == "muscular" else lat.vertex_side(parts[k].info["_skin"]))
        sk = parts[k].info["_skin"]
        Rv, _ = vertex_transforms(sk, Rm, T)
        w0 = sk[:, 2] / 255.0
        g = np.isin(sk[:, 0], np.r_[distal, [par]]) * w0 + np.isin(sk[:, 1], np.r_[distal, [par]]) * (1 - w0)
        fade = lat.rim_fade(x) * ok * np.clip((g - 0.5) * 2, 0, 1)
        dv = dv * fade[:, None]
        if lat.kind[k] == "skin":
            dv = _delta_mush(parts[k], x, dv, Rm, T, lat.rim_fade(x))
        dr_ = np.einsum("nji,nj->ni", Rv, dv).astype(np.float32)
        if np.abs(dr_).max() > 1e-4:
            res[k] = dr_
    return res
