"""Muscle layer crossings: pairs of muscles whose volumes pass through each other (a deeper muscle
poking through a superficial one), and their removal at rest.

Inside test. The source meshes are not clean closed surfaces: BodyParts3D muscles have unwelded
seams, slivers and paper-thin slabs, and the Z-Anatomy imports (fitted with a smooth residual
field) have folded, inside-out patches and overlapping pieces. "Behind the nearest surface point"
is then wrong most of the time (on the female model ~70% of the flagged pairs, including all the
latissimus-dorsi ones, are artifacts of inverted patches). A vertex is therefore only counted as
inside a muscle when its generalised winding number with respect to that muscle is |w| > 0.5
(|w| because inside-out patches enclose material with w = -1); the cheap nearest-sample test only
selects the candidates.

resolve_crossings() moves the vertices of the misfit muscle out of the other one, on the side
given by the layering (the deeper muscle goes under, the superficial one over), with a smooth
Gaussian falloff, never into bone and never out through the skin.
"""
from __future__ import annotations

import time

import re

import numpy as np
from scipy.spatial import cKDTree

from common import Part, vertex_normals

WORKERS = 4  # processes / KD-tree threads (the build machine runs at most 4 workers)


def _w(n: int) -> int:
    """KD-tree query threads: only worth it for big queries."""
    return WORKERS if n > 20000 else 1


# ---------------------------------------------------------------------------------------------
# geometry


def _surface(x: np.ndarray, tris: np.ndarray):
    """Dense samples of a surface (vertices + triangle centroids) with outward normals."""
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area, 1e-15)[:, None]
    vn = np.zeros_like(x)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn * area[:, None])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)
    P = np.vstack([x, (a + b + c) / 3])
    N = np.vstack([vn, fn])
    return P, N


class Winding:
    """Generalised winding number of a triangle surface (1 inside a closed outward surface, 0
    outside, -1 inside an inside-out piece, 2 where two pieces overlap). Two-level Barnes-Hut
    (triangles in fine grid cells, fine cells in coarse cells): far clusters contribute their
    dipole term, near fine clusters the exact solid angles of their triangles (van
    Oosterom-Strackee). Fully vectorised over (query, cluster) and (query, triangle) pairs."""

    def __init__(self, V, F, fine: float = 0.004, coarse: float = 0.02, theta: float = 1.2):
        V = np.asarray(V, np.float64)
        F = np.asarray(F).reshape(-1, 3).astype(np.int64)
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cen = (A + B + C) / 3
        an = 0.5 * np.cross(B - A, C - A)
        trad = np.linalg.norm(np.stack([A, B, C], 1) - cen[:, None], axis=2).max(1)
        kc = np.floor(cen / coarse).astype(np.int64)
        kf = np.floor(cen / fine).astype(np.int64)
        # sort triangles by (coarse cell, fine cell)
        _, lc = np.unique(kc, axis=0, return_inverse=True)
        _, lf = np.unique(np.c_[kc, kf], axis=0, return_inverse=True)
        lc, lf = lc.ravel(), lf.ravel()
        order = np.lexsort((lf, lc))
        lc, lf = lc[order], lf[order]
        self.A, self.B, self.C = A[order], B[order], C[order]
        cen, an, trad = cen[order], an[order], trad[order]
        # fine clusters (relabel in sorted order)
        firstf = np.r_[True, lf[1:] != lf[:-1]]
        f = np.cumsum(firstf) - 1
        nf = int(f[-1]) + 1 if len(f) else 0
        self.fstart = np.r_[np.nonzero(firstf)[0], len(f)]
        cntf = np.diff(self.fstart)
        self.fc = np.stack([np.bincount(f, cen[:, k], nf) for k in range(3)], 1) / cntf[:, None]
        self.fn = np.stack([np.bincount(f, an[:, k], nf) for k in range(3)], 1)
        self.fr = np.zeros(nf)
        np.maximum.at(self.fr, f, np.linalg.norm(cen - self.fc[f], axis=1) + trad)
        # coarse clusters over fine clusters
        lcf = lc[self.fstart[:-1]]
        firstc = np.r_[True, lcf[1:] != lcf[:-1]]
        c = np.cumsum(firstc) - 1
        nc = int(c[-1]) + 1 if len(c) else 0
        self.cstart = np.r_[np.nonzero(firstc)[0], len(c)]
        w = cntf.astype(float)
        self.cc = np.stack([np.bincount(c, self.fc[:, k] * w, nc) for k in range(3)], 1) / np.bincount(c, w, nc)[:, None]
        self.cn = np.stack([np.bincount(c, self.fn[:, k], nc) for k in range(3)], 1)
        self.cr = np.zeros(nc)
        np.maximum.at(self.cr, c, np.linalg.norm(self.fc - self.cc[c], axis=1) + self.fr)
        self.theta = theta

    @staticmethod
    def _expand(start, ids):
        """For cluster ids, the flat list of their member indices and the owner position."""
        n = start[ids + 1] - start[ids]
        tot = int(n.sum())
        own = np.repeat(np.arange(len(ids)), n)
        mem = np.repeat(start[ids], n) + np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
        return own, mem

    def __call__(self, q) -> np.ndarray:
        q = np.asarray(q, np.float64).reshape(-1, 3)
        out = np.zeros(len(q))
        if not len(q) or not len(self.cc):
            return out
        th = self.theta
        for s in range(0, len(q), 1024):
            qq = q[s:s + 1024]
            nq = len(qq)
            d = qq[:, None] - self.cc[None]
            dist = np.linalg.norm(d, axis=2)
            far = dist >= th * self.cr[None]
            w = -(np.where(far, np.einsum("qck,ck->qc", d, self.cn), 0.0) / np.maximum(dist, 1e-12) ** 3).sum(1)
            qi, ci = np.nonzero(~far)
            if len(qi):
                own, fi = self._expand(self.cstart, ci)
                qf = qi[own]
                dv = qq[qf] - self.fc[fi]
                df = np.linalg.norm(dv, axis=1)
                ff = df >= th * self.fr[fi]
                w -= np.bincount(qf[ff], np.einsum("ij,ij->i", dv[ff], self.fn[fi[ff]]) / df[ff] ** 3, nq)
                qn, fn_ = qf[~ff], fi[~ff]
                if len(qn):
                    own, ti = self._expand(self.fstart, fn_)
                    qt = qn[own]
                    for t0 in range(0, len(ti), 400000):
                        tq, tt = qt[t0:t0 + 400000], ti[t0:t0 + 400000]
                        a = self.A[tt] - qq[tq]
                        b = self.B[tt] - qq[tq]
                        c = self.C[tt] - qq[tq]
                        la, lb, lc = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1)
                        num = np.einsum("ij,ij->i", a, np.cross(b, c))
                        den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", a, c) * lb
                               + np.einsum("ij,ij->i", b, c) * la)
                        w += np.bincount(tq, 2 * np.arctan2(num, den), nq)
            out[s:s + 1024] = w
        return out / (4 * np.pi)


class _Mesh:
    """Per-part query structures (rebuilt when the part moves)."""

    def __init__(self, x: np.ndarray, tris: np.ndarray):
        self.x = x
        self.t = tris
        self.P, self.N = _surface(x, tris)
        self.tree = cKDTree(self.P)
        self.lo, self.hi = x.min(0), x.max(0)
        self._w = None
        self._ray = None

    @property
    def winding(self) -> Winding:
        if self._w is None:
            self._w = Winding(self.x, self.t)
        return self._w

    def inside(self, pts) -> np.ndarray:
        return np.abs(self.winding(pts)) > 0.5

    def rays(self, o: np.ndarray, d: np.ndarray, length: float):
        """Hits of the segments o + t d (0 < t <= length): (ray index, t, leaving, triangle).
        Triangles are binned in a uniform grid (bounding boxes inflated by half a cell) and each
        segment collects the triangles of the cells of its samples (every half cell)."""
        h = 0.004
        if self._ray is None:
            A, B, C = (self.x[self.t[:, k]] for k in range(3))
            lo = np.floor((np.minimum(np.minimum(A, B), C) - h / 2) / h).astype(np.int64)
            hi = np.floor((np.maximum(np.maximum(A, B), C) + h / 2) / h).astype(np.int64)
            ext = hi - lo + 1
            n = ext.prod(1)
            tid = np.repeat(np.arange(len(A)), n)
            k = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
            e = ext[tid]
            cz = lo[tid, 2] + k % e[:, 2]
            cy = lo[tid, 1] + (k // e[:, 2]) % e[:, 1]
            cx = lo[tid, 0] + k // (e[:, 2] * e[:, 1])
            key = _cellkey(cx, cy, cz)
            o_ = np.argsort(key, kind="stable")
            self._ray = (A, B - A, C - A, key[o_], tid[o_])
        A, E1, E2, keys, tids = self._ray
        ns = int(np.ceil(length / (h / 2))) + 1
        ts = np.linspace(0.0, length, ns)
        pts = o[:, None] + ts[None, :, None] * d[:, None]
        c = np.floor(pts / h).astype(np.int64).reshape(-1, 3)
        kq = _cellkey(c[:, 0], c[:, 1], c[:, 2]).reshape(len(o), ns)
        # consecutive samples in the same cell: once
        keep = np.ones(kq.shape, bool)
        keep[:, 1:] = kq[:, 1:] != kq[:, :-1]
        rs = np.repeat(np.arange(len(o)), ns).reshape(len(o), ns)[keep]
        kq = kq[keep]
        a = np.searchsorted(keys, kq, "left")
        b = np.searchsorted(keys, kq, "right")
        cnt = b - a
        ri = np.repeat(rs, cnt)
        if not len(ri):
            z = np.zeros(0, np.int64)
            return z, np.zeros(0), np.zeros(0, bool), z
        pos = np.repeat(a, cnt) + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ti = tids[pos]
        dd, oo = d[ri], o[ri]
        e1, e2 = E1[ti], E2[ti]
        p = np.cross(dd, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-18
        inv = 1.0 / np.where(ok, det, 1.0)
        tv = oo - A[ti]
        u = np.einsum("ij,ij->i", tv, p) * inv
        qv = np.cross(tv, e1)
        v = np.einsum("ij,ij->i", dd, qv) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = np.nonzero(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-7) & (t <= length))[0]
        # a triangle spanning several cells is found several times
        _, first = np.unique(ri[hit] * len(A) + ti[hit], return_index=True)
        hit = hit[first]
        # face normal e1 x e2 = -det along d: the segment leaves the face's inside when det < 0
        return ri[hit], t[hit], det[hit] < 0, ti[hit]


def _cellkey(cx, cy, cz):
    off = 1 << 20
    return ((cx + off) << 42) | ((cy + off) << 21) | (cz + off)


def _exits(mesh: _Mesh, o: np.ndarray, d: np.ndarray, length: float, w0: np.ndarray):
    """Distance along d at which points o (inside mesh, winding w0) leave it, and the triangle
    crossed there. inf where they do not leave within length."""
    ri, t, leaving, ti = mesh.rays(o, d, length)
    out_t = np.full(len(o), np.inf)
    out_f = np.full(len(o), -1, np.int64)
    if not len(ri):
        return out_t, out_f
    order = np.lexsort((t, ri))
    ri, t, leaving, ti = ri[order], t[order], leaving[order], ti[order]
    step = np.where(leaving, -1.0, 1.0)
    first = np.r_[True, ri[1:] != ri[:-1]]
    grp = np.cumsum(first) - 1
    cs = np.cumsum(step)
    base = np.r_[0.0, cs][np.nonzero(first)[0]]
    w = np.round(w0)[ri] + cs - base[grp]
    done = np.abs(w) < 0.5
    sel = np.nonzero(done)[0]
    if len(sel):
        r = ri[sel]
        firsth = np.r_[True, r[1:] != r[:-1]]
        sel = sel[firsth]
        out_t[ri[sel]] = t[sel]
        out_f[ri[sel]] = ti[sel]
    return out_t, out_f


# ---------------------------------------------------------------------------------------------
# detection


def crossings(parts: list[Part], idx: list[int], positions: dict[int, np.ndarray] | None = None,
              tol: float = 0.0008, reach: float = 0.02):
    """Cheap test only (kept for reference, artifact-prone on these meshes: see robust_crossings).
    Returns [(frac, depth_p95, i, j, mask)] for muscles i with vertices behind muscle j's nearest
    surface sample."""
    pos = {i: (positions[i] if positions and i in positions else parts[i].positions).astype(np.float64) for i in idx}
    surf, lo, hi, trees = {}, {}, {}, {}
    for i in idx:
        t = parts[i].indices.reshape(-1, 3)
        P, N = _surface(pos[i], t)
        surf[i] = (P, N)
        trees[i] = cKDTree(P)
        lo[i], hi[i] = pos[i].min(0), pos[i].max(0)
    out = []
    for i in idx:
        for j in idx:
            if i == j or (lo[i] > hi[j]).any() or (hi[i] < lo[j]).any():
                continue
            x = pos[i]
            d, k = trees[j].query(x, distance_upper_bound=reach, workers=_w(len(x)))
            ok = np.isfinite(d)
            if ok.sum() < 3:
                continue
            P, N = surf[j]
            kk = np.minimum(k, len(P) - 1)
            s = ((x - P[kk]) * N[kk]).sum(1)
            inside = ok & (s < -tol)
            frac = inside.mean()
            if inside.sum() >= 5 and frac > 0.01:
                out.append((float(frac), float(np.percentile(-s[inside], 95)), i, j, inside))
    out.sort(key=lambda r: -r[0] * r[1])
    return out


def _bbox_pairs(meshes: dict, idx: list[int], margin: float):
    ids = np.array(idx)
    lo = np.array([meshes[i].lo for i in idx]) - margin
    hi = np.array([meshes[i].hi for i in idx]) + margin
    ov = ((lo[:, None] <= hi[None]) & (hi[:, None] >= lo[None])).all(2)
    np.fill_diagonal(ov, False)
    a, b = np.nonzero(ov)
    return list(zip(ids[a].tolist(), ids[b].tolist()))


_G: dict = {}


def _detect_task(args):
    j, ilist, reach, tol, loose = args
    meshes, moved = _G["meshes"], _G.get("moved")
    B = meshes[j]
    lst = []
    checked = {}
    for i in ilist:
        A = meshes[i]
        box = ((A.x > B.lo - reach) & (A.x < B.hi + reach)).all(1)
        if moved is not None:
                # incremental: only vertices of i that moved, or near enough to the moved part of j's
            # surface to have changed side (closer than that move + 3 mm)
            sub = moved[i][0].copy() if i in moved else np.zeros(len(A.x), bool)
            if j in moved and moved[j][0].any():
                mk, dj = moved[j]
                mj, rj = B.x[mk], dj[mk] + 0.003
                near = np.nonzero(box & ~sub & ((A.x > mj.min(0) - rj.max()) & (A.x < mj.max(0) + rj.max())).all(1))[0]
                if len(near):
                    dd, kk = cKDTree(mj).query(A.x[near], distance_upper_bound=float(rj.max()))
                    ok = np.isfinite(dd)
                    sub[near[ok][dd[ok] < rj[kk[ok]]]] = True
            box &= sub
        sel = np.nonzero(box)[0]
        checked[i] = sel
        if not len(sel):
            continue
        d, k = B.tree.query(A.x[sel], distance_upper_bound=reach)
        ok = np.isfinite(d)
        kk = np.minimum(k, len(B.P) - 1)
        s = ((A.x[sel] - B.P[kk]) * B.N[kk]).sum(1)
        c = ok & ((s < -tol) | (d < loose))
        if c.any():
            lst.append((i, sel[c], d[c]))
    out = {}
    if lst:
        w = B.winding(np.concatenate([meshes[i].x[v] for i, v, _ in lst]))
        o = 0
        for i, v, d in lst:
            wi = w[o:o + len(v)]
            o += len(v)
            m = np.abs(wi) > 0.5
            out[i] = (v[m], d[m], wi[m])
    z = np.zeros(0, np.int64)
    return [(i, j, *out.get(i, (z, np.zeros(0), np.zeros(0))), checked.get(i, z)) for i in ilist]


def _detect(meshes: dict, pairs, reach: float, tol: float, loose: float = 0.0, procs: int = WORKERS,
            moved: dict | None = None):
    """For ordered pairs (i, j): vertices of i inside j. Candidates: behind j's nearest surface
    sample (or closer than `loose` to it), confirmed by j's winding number.
    moved: {part: (bool mask of moved vertices, displacement)}: then only the vertices that
    moved or lie near the moved surface of the other part are checked (incremental update).
    Returns {(i, j): (vertex ids, distance to j's surface, winding number)}; in incremental mode
    {(i, j): (..., checked vertex ids)} for every pair (old hits of checked vertices are stale)."""
    byj: dict[int, list] = {}
    for i, j in pairs:
        byj.setdefault(j, []).append(i)
    tasks = [(j, il, reach, tol, loose) for j, il in byj.items()]
    tasks.sort(key=lambda t: -len(meshes[t[0]].t) * sum(len(meshes[i].x) for i in t[1]))
    _G["meshes"] = meshes
    if moved is not None:
        _G["moved"] = moved
    try:
        if procs > 1 and len(tasks) > 16:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(procs) as pool:
                res = list(pool.imap_unordered(_detect_task, tasks, chunksize=1))
        else:
            res = [_detect_task(t) for t in tasks]
    finally:
        _G.clear()
    if moved is None:
        return {(i, j): (v, d, w) for r in res for i, j, v, d, w, _ in r if len(v)}
    return {(i, j): (v, d, w, c) for r in res for i, j, v, d, w, c in r}


def muscle_indices(parts: list[Part], system: str = "muscular", min_verts: int = 20) -> list[int]:
    return [k for k, p in enumerate(parts) if p.system == system and len(p.positions) >= min_verts]


def robust_crossings(parts: list[Part], idx: list[int] | None = None,
                     positions: dict[int, np.ndarray] | None = None, reach: float = 0.02,
                     tol: float = 0.0003, loose: float = 0.0):
    """Returns [(frac, depth_p95, i, j, vertex ids)] for parts i with vertices inside part j
    (winding-number confirmed); frac is over i's vertices, depth = distance to j's surface.
    positions: optional override of part positions (morphed)."""
    if idx is None:
        idx = muscle_indices(parts)
    meshes = {i: _Mesh((positions[i] if positions and i in positions else parts[i].positions).astype(np.float64),
                       parts[i].indices.reshape(-1, 3).astype(np.int64)) for i in idx}
    hits = _detect(meshes, _bbox_pairs(meshes, idx, 0.0), reach, tol, loose)
    out = [(len(v) / len(meshes[i].x), float(np.percentile(d, 95)), i, j, v) for (i, j), (v, d, _) in hits.items()]
    out.sort(key=lambda r: -r[0] * r[1])
    return out


def summarize(res, frac: float = 0.05, depth: float = 0.002) -> int:
    return sum(1 for r in res if r[0] > frac and r[1] > depth)


# ---------------------------------------------------------------------------------------------
# resolution


def _envelope(x: np.ndarray, req_v: np.ndarray, req_s: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth signed scalar field over the vertices x from requests (vertex ids, signed amounts):
    upper envelope of Gaussian bumps (each request reached exactly unless a bigger neighbour
    covers it), positive and negative requests separately."""
    m = np.zeros(len(x))
    for sign in (1.0, -1.0):
        sel = (req_s * sign) > 0
        if not sel.any():
            continue
        pv, ps = x[req_v[sel]], np.abs(req_s[sel])
        box = np.nonzero(((x > pv.min(0) - 3 * sigma) & (x < pv.max(0) + 3 * sigma)).all(1))[0]
        k = min(32, len(pv))
        dist, nb = cKDTree(pv).query(x[box], k=k, distance_upper_bound=3 * sigma, workers=_w(len(box)))
        if k == 1:
            dist, nb = dist[:, None], nb[:, None]
        ok = np.isfinite(dist)
        nb = np.minimum(nb, len(pv) - 1)
        val = np.where(ok, ps[nb] * np.exp(-0.5 * (np.where(ok, dist, 0.0) / sigma) ** 2), 0.0).max(1)
        m[box] += sign * val
    return m


def _smooth_scalar(x: np.ndarray, c: np.ndarray, sigma: float, idx: np.ndarray) -> np.ndarray:
    """Smooth version of the per-vertex factor c on vertices idx, never above c: erode (min
    within sigma), Gaussian-average, then min with c."""
    if not len(idx):
        return c
    tr = cKDTree(x)
    k = min(24, len(x))
    dist, nb = tr.query(x[idx], k=k, distance_upper_bound=2 * sigma, workers=_w(len(idx)))
    if dist.ndim == 1:
        dist, nb = dist[:, None], nb[:, None]
    ok = np.isfinite(dist)
    nb = np.minimum(nb, len(x) - 1)
    tmp = c.copy()
    tmp[idx] = np.where(ok & (dist < sigma), c[nb], 1.0).min(1)
    K = np.where(ok, np.exp(-0.5 * (np.where(ok, dist, 0) / sigma) ** 2), 0.0)
    out = c.copy()
    out[idx] = np.minimum(c[idx], (K * tmp[nb]).sum(1) / np.maximum(K.sum(1), 1e-12))
    return out


def _is_import(p: Part) -> bool:
    return str(p.id).startswith("ZA_")


_C: dict = {}  # context of resolve_crossings, inherited by the forked workers


def _pmap(fn, items, procs: int = WORKERS):
    """map in forked worker processes (they inherit _C / _G); serial for small jobs."""
    items = list(items)
    if procs > 1 and len(items) > 16:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            return list(pool.imap_unordered(fn, items, chunksize=max(1, len(items) // (procs * 8))))
    return [fn(t) for t in items]


def _depth(i, v):
    C = _C
    return C["DEP0"][i][v] - ((C["meshes"][i].x[v] - C["x0"][i][v]) * C["U0"][i][v]).sum(1)


def _bone_near(x):
    """(distance, point) of the nearest bone surface within 3 cm (inf beyond)."""
    bt = _C.get("btree")
    if bt is None:
        return np.full(len(x), np.inf), x + np.inf
    d, k = bt.query(x, distance_upper_bound=0.03)
    return d, _C["bP"][np.minimum(k, len(_C["bP"]) - 1)]


def _task_requests(item):
    """Move requests of one crossing pair: (pair, state, [(part, vertex ids, signed amounts)])."""
    key, dirs, st = item
    C = _C
    meshes, U0, prm = C["meshes"], C["U0"], C["prm"]
    if st is None:
        st = _decide(C["parts"], meshes, key[0], key[1], dirs, U0, _depth, C["gdepth"], prm["ray"])
    sup, deep = st["sup"], st["deep"]
    rays = []
    for (i, j), (v, d, w) in dirs.items():
        xi, u = meshes[i].x[v], U0[i][v]
        sgn = 1.0 if i == sup else -1.0  # superficial i leaves j upward, deep i downward
        te, tf = _exits(meshes[j], xi, sgn * u, prm["ray"], w)
        ok = np.isfinite(te)
        L = np.minimum(np.where(ok, te, d) + prm["gap"], prm["max_move"])
        rays.append((i, j, v, L, ok, tf, sgn))
    # room: bone under the deep muscle, skin over the superficial one, where they would move
    need = float(np.median(np.concatenate([r[3] for r in rays])))
    vs, vd = [], []
    for i, j, v, L, ok, tf, sgn in rays:
        (vs if i == sup else vd).append(v)
        (vd if i == sup else vs).append(meshes[j].t[tf[ok], 0])
    vs, vd = np.concatenate(vs), np.concatenate(vd)
    room_d = float(np.median(_bone_near(meshes[deep].x[vd])[0])) - prm["bone_gap"] if len(vd) else np.inf
    room_s = float(np.median(_depth(sup, vs))) - prm["skin_gap"] if len(vs) else np.inf
    ws = st["share_sup"]
    if room_d < (1 - ws) * need and room_s >= need:
        ws = 1.0
    elif room_s < ws * need and room_d >= need:
        ws = 0.0
    elif room_d < (1 - ws) * need and room_s < ws * need:
        tot_room = max(room_d, 0) + max(room_s, 0)
        ws = max(room_s, 0) / tot_room if tot_room > 0 else ws
    st = dict(st, share_sup=ws)
    out = []
    for i, j, v, L, ok, tf, sgn in rays:
        wi = ws if i == sup else 1.0 - ws
        if wi > 0:
            out.append((i, v, sgn * wi * L))
        if wi < 1 and ok.any():  # the other one moves its crossed face the other way
            out.append((j, meshes[j].t[tf[ok]].ravel(), np.repeat(-sgn * (1 - wi) * L[ok], 3)))
    return key, st, out


def _inside_bone(x: np.ndarray, reach: float = 0.012) -> np.ndarray:
    """Exact inside-bone test (winding number |w| > 0.5 of any bone with a surface sample within
    `reach`; points further than `reach` from every bone are only tested against nothing, which
    is exact for points that moved less than `reach` from outside the bones)."""
    out = np.zeros(len(x), bool)
    bt = _C.get("btree")
    if bt is None or not len(x):
        return out
    d, k = bt.query(x, distance_upper_bound=reach)
    near = np.nonzero(np.isfinite(d))[0]
    if not len(near):
        return out
    lst = bt.query_ball_point(x[near], reach)
    lab = _C["blab"]
    pairs = np.array([(q, b) for q, l in zip(near, lst) for b in set(lab[l].tolist())], np.int64)
    for b in np.unique(pairs[:, 1]):
        qs = pairs[pairs[:, 1] == b, 0]
        W = _C["bw"].get(b)
        if W is None:
            W = _C["bw"][b] = Winding(*_C["bones"][b])
        out[qs] |= np.abs(W(x[qs])) > 0.5
    return out


def _bad_triangles(x0, x1, t, verts):
    """Vertices of the triangles touching `verts` that the move flips, folds (normal turned by more
    than ~70 deg) or squashes (area below a quarter of the rest area)."""
    tt = t[np.isin(t, verts).any(1)]
    n0 = np.cross(x0[tt[:, 1]] - x0[tt[:, 0]], x0[tt[:, 2]] - x0[tt[:, 0]])
    n1 = np.cross(x1[tt[:, 1]] - x1[tt[:, 0]], x1[tt[:, 2]] - x1[tt[:, 0]])
    a0, a1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    ok = a0 > 1e-10
    bad = ok & (((n0 * n1).sum(1) < 0.34 * a0 * a1) | (a1 < 0.25 * a0))
    return np.unique(tt[bad])


def _task_field(item):
    """Smooth displacement of one part from its requests [(pair, vertex ids, amounts)]:
    (part, new positions or None, moved mask)."""
    i, lst = item
    C = _C
    M, U0, x0, prm = C["meshes"][i], C["U0"][i], C["x0"][i], C["prm"]
    sigma = prm["sigma"]
    n = len(M.x)
    tot = np.zeros(n)
    for key in sorted({k for k, _, _ in lst}):  # per pair: strongest per vertex; summed over pairs
        best = np.zeros(n)
        for k, v, a in lst:
            if k == key:
                o = np.argsort(np.abs(a))
                upd = np.abs(a[o]) > np.abs(best[v[o]])
                best[v[o][upd]] = a[o][upd]
        tot += best
    rv = np.nonzero(tot)[0]
    if not len(rv):
        return i, None, None
    # upward pushes (from a muscle underneath) and downward ones (from one on top), each a smooth
    # envelope over the whole part. Their sum translates the muscle as a whole; where both act it
    # is also thinned: the inner face goes up and the outer face down by the smaller of the two.
    # Inner / outer is a smooth weight (normal against the outward direction, diffused over the
    # mesh), so thin sheets whose normals flicker are not torn along a seam.
    pos = _envelope(M.x, rv[tot[rv] > 0], tot[rv[tot[rv] > 0]], sigma)
    neg = _envelope(M.x, rv[tot[rv] < 0], tot[rv[tot[rv] < 0]], sigma)
    th = np.minimum(pos, -neg)
    m = pos + neg
    if (th > 0).any():
        wo = (M.N[:n] * U0).sum(1)
        e = np.r_[M.t[:, [0, 1]], M.t[:, [1, 2]], M.t[:, [2, 0]]]
        deg = np.maximum(np.bincount(e[:, 0], minlength=n), 1)
        for _ in range(4):
            wo = 0.5 * wo + 0.5 * np.bincount(e[:, 0], wo[e[:, 1]], n) / deg
        wo = np.clip(0.5 + wo / 0.7, 0.0, 1.0)
        m = m + (1.0 - 2.0 * wo) * th
    mv = np.nonzero(np.abs(m) > 5e-6)[0]
    if not len(mv):
        return i, None, None
    Dm = m[mv, None] * U0[mv]
    mag = np.abs(m[mv])
    c = np.ones(n)
    # skin: never out through it
    allow = np.maximum(_depth(i, mv) - prm["skin_gap"], 0.0)
    c[mv] = np.minimum(c[mv], np.where(m[mv] > allow, allow / np.maximum(m[mv], 1e-12), 1.0))
    # total displacement from the rest shape
    tl = np.linalg.norm(M.x[mv] + Dm - x0[mv], axis=1)
    c[mv] = np.minimum(c[mv], np.where(tl > prm["max_total"], 1.0 - (tl - prm["max_total"]) / np.maximum(mag, 1e-12), 1.0).clip(0, 1))
    if (c[mv] < 0.999).any():
        c = _smooth_scalar(M.x, c, 0.5 * sigma, mv)
    # guard (exact): no vertex newly inside bone, no flipped / folded / squashed triangle.
    # Offending vertices take a smaller share of the move, smoothed (never raised) around them.
    in0 = _inside_bone(M.x[mv])
    for it in range(8):
        x = M.x.copy()
        x[mv] += Dm * c[mv, None]
        bad_b = mv[_inside_bone(x[mv]) & ~in0]
        bad_t = _bad_triangles(x0, x, M.t, mv[c[mv] > 0])
        bad = np.union1d(bad_b, bad_t)
        bad = bad[c[bad] > 0]
        if not len(bad):
            break
        c[bad] *= 0.0 if it >= 5 else 0.35
        c = _smooth_scalar(M.x, c, 0.5 * sigma, mv)
    else:
        x = M.x.copy()
        x[mv] += Dm * c[mv, None]
    D = Dm * c[mv, None]
    if np.abs(D).max() < 5e-5:
        return i, None, None
    dm = np.zeros(n)
    dm[mv] = np.linalg.norm(D, axis=1)
    return i, x, (dm > prm["recheck"], dm)


def resolve_crossings(parts: list[Part], system: str = "muscular", gap: float = 0.0005,
                      sigma: float = 0.006, rounds: int = 3, reach: float = 0.012, ray: float = 0.025,
                      bone_gap: float = 0.0005, skin_gap: float = 0.001, max_move: float = 0.015,
                      max_total: float = 0.010, min_depth: float = 0.0005, recheck: float = 0.0002,
                      verbose: int = 1) -> dict:
    """Removes the crossings between muscles at rest by moving vertices; positions and normals of
    the moved parts are updated in place (vertex count and order unchanged, so per-vertex arrays
    such as the morph deltas stay valid). Must run after the Z-Anatomy imports are merged and
    orient_outward has been applied, and before the muscularity morph (hypertrophy.compute).

    Per crossing pair (winding-number confirmed, some vertex deeper than min_depth):
    - layering (_decide): the muscle lying less deep under the skin around the overlap goes over;
      if both lie as deep (side by side, or one embedded in the other) the cheaper separation;
    - move: along the skin's outward normal u, by the ray-cast exit distance + gap, applied to
      the penetrating vertices of one muscle and to the crossed face of the other;
    - share: a Z-Anatomy import (id ZA_...) takes all of it against a BodyParts3D part, two parts
      of the same source split it; a side with no room (bone under the deep muscle, skin over the
      superficial one) hands its share to the other.
    Requests become a smooth field over each moved part: upper envelope of Gaussian bumps (sigma)
    per face (outer / inner face w.r.t. u); a one-sided push moves both faces (the muscle moves
    as a whole), opposite pushes on the two faces thin it (a muscle squeezed between two others).
    A vertex never enters bone and no triangle flips, folds or collapses (exact winding-number
    and per-triangle checks; offending spots take a smaller, smoothed share of the move), no
    vertex leaves the skin, and the total displacement stays below max_total.
    Detection and moves are iterated `rounds` times, re-checking only what moved by more than
    `recheck`. Work is spread over WORKERS forked processes. Returns a report dict."""
    t0 = time.time()
    idx = muscle_indices(parts, system)
    if not idx:
        return {}
    skin = [p for p in parts if p.system == "integumentary"]
    skin = max(skin, key=lambda p: len(p.positions)) if skin else None
    bones = [p for p in parts if p.system == "skeletal"]
    meshes = {i: _Mesh(parts[i].positions.astype(np.float64), parts[i].indices.reshape(-1, 3).astype(np.int64)) for i in idx}
    x0 = {i: meshes[i].x.copy() for i in idx}

    # outward direction (skin normal averaged over the nearest skin vertices) and depth under the
    # skin at rest, per vertex; later: depth = rest depth - displacement along u
    allx = np.concatenate([x0[i] for i in idx])
    if skin is not None:
        sx = skin.positions.astype(np.float64)
        sn = vertex_normals(sx, skin.indices).astype(np.float64)
        st_ = skin.indices.reshape(-1, 3)
        if np.einsum("ij,ij->", sx[st_[:, 0]], np.cross(sx[st_[:, 1]], sx[st_[:, 2]])) < 0:
            sn = -sn
        d, k = cKDTree(sx).query(allx, k=8, workers=WORKERS)
        w = 1.0 / np.maximum(d, 1e-4) ** 2
        U = (sn[k] * w[..., None]).sum(1)
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        DEP = ((sx[k[:, 0]] - allx) * sn[k[:, 0]]).sum(1)
    else:
        ctr = allx.mean(0)
        U = (allx - ctr) / np.maximum(np.linalg.norm(allx - ctr, axis=1, keepdims=True), 1e-12)
        DEP = 1.0 - np.linalg.norm(allx - ctr, axis=1)
    off = np.cumsum([0] + [len(x0[i]) for i in idx])
    U0 = {i: U[off[n]:off[n + 1]] for n, i in enumerate(idx)}
    DEP0 = {i: DEP[off[n]:off[n + 1]] for n, i in enumerate(idx)}
    _C.clear()
    _C.update(parts=parts, meshes=meshes, x0=x0, U0=U0, DEP0=DEP0,
              gdepth={i: float(np.median(DEP0[i])) for i in idx},
              prm=dict(gap=gap, sigma=sigma, ray=ray, bone_gap=bone_gap, skin_gap=skin_gap,
                       max_move=max_move, max_total=max_total, recheck=recheck))
    if bones:
        bm = [(b.positions.astype(np.float64), b.indices.reshape(-1, 3).astype(np.int64)) for b in bones]
        bs = [_surface(*m)[0] for m in bm]
        _C["bP"] = np.concatenate(bs)
        _C["blab"] = np.concatenate([np.full(len(q), k) for k, q in enumerate(bs)])
        _C["btree"] = cKDTree(_C["bP"])
        _C["bones"] = bm
        _C["bw"] = {k: Winding(*m) for k, m in enumerate(bm)}

    all_pairs = [(i, j) for i, j in _bbox_pairs(meshes, idx, 0.0)
                 if not embedded_pair(parts[i].name, parts[j].name)]
    pair_state: dict = {}
    hits = _detect(meshes, all_pairs, reach, 0.0003)
    log = []

    def refresh(moved):
        todo = [(i, j) for i, j in all_pairs if i in moved or j in moved]
        new = _detect(meshes, todo, reach, 0.0003, moved=moved)
        for key, (v, d, w, chk) in new.items():
            old = hits.pop(key, None)
            if old is not None and len(chk):
                keep = ~np.isin(old[0], chk)
                old = tuple(a[keep] for a in old)
            vv = np.concatenate([old[0], v]) if old is not None else v
            if len(vv):
                hits[key] = (vv, np.concatenate([old[1], d]) if old is not None else d,
                             np.concatenate([old[2], w]) if old is not None else w)

    try:
        for rnd in range(rounds + 1):
            upairs: dict = {}
            for (i, j), h in hits.items():
                if h[1].max() >= min_depth:
                    upairs.setdefault((min(i, j), max(i, j)), {})[(i, j)] = h
            nin = sum(len(h[0]) for h in hits.values())
            big = summarize([(len(h[0]) / len(meshes[i].x), float(np.percentile(h[1], 95))) for (i, j), h in hits.items()])
            log.append((rnd, len(upairs), big, nin, time.time() - t0))
            if verbose:
                print(f"  layers round {rnd}: {len(upairs)} crossing pairs ({big} > 5% & > 2 mm), "
                      f"{nin} vertices inside ({time.time()-t0:.0f}s)")
            if not upairs or rnd == rounds:
                break
            tr0 = time.time()
            req: dict[int, list] = {}
            for key, st, out in _pmap(_task_requests, [(k, d, pair_state.get(k)) for k, d in upairs.items()]):
                pair_state[key] = st
                for i, v, a in out:
                    req.setdefault(i, []).append((key, v, a))
            tr1 = time.time()
            moved = {}
            for i, x, mk in _pmap(_task_field, req.items()):
                if x is not None:
                    meshes[i] = _Mesh(x, meshes[i].t)
                    moved[i] = mk
            tr2 = time.time()
            if not moved:
                break
            refresh(moved)
            if verbose > 1:
                print(f"    requests {tr1-tr0:.0f}s, fields {tr2-tr1:.0f}s, re-check {time.time()-tr2:.0f}s")
    finally:
        _C.clear()

    # write back
    report = {"rounds": log, "moved": {}, "decisions": {}}
    for i in idx:
        mag = np.linalg.norm(meshes[i].x - x0[i], axis=1)
        if mag.max() < 1e-6:
            continue
        p = parts[i]
        p.positions = meshes[i].x.astype(np.float32)
        p.normals = vertex_normals(p.positions, p.indices)
        report["moved"][i] = (float(mag.max()), float((mag > 1e-4).mean()))
    for (a, b), st in pair_state.items():
        report["decisions"][(a, b)] = (st["sup"], st["share_sup"])
    report["remaining"] = sorted([(len(v) / len(meshes[i].x), float(np.percentile(d, 95)), i, j, v)
                                  for (i, j), (v, d, _) in hits.items()], key=lambda r: -r[0] * r[1])
    report["time"] = time.time() - t0
    if verbose:
        print(f"  layers: {len(report['moved'])} muscles moved, {len(pair_state)} pairs handled, "
              f"{summarize(report['remaining'])} pairs left > 5% & > 2 mm ({report['time']:.0f}s)")
    return report


# Sheets the sources run straight through a thick muscle (the aponeuroses of the internal oblique
# and transversus abdominis through the rectus abdominis, which in the body split around it or pass
# behind it): no layering can separate them by moving the sheet, so the resolver leaves these pairs
# and trim_embedded cuts the part of the sheet inside the muscle (it is hidden there anyway).
EMBEDDED = [(re.compile(r"^(left|right) (internal oblique|transversus abdominis)$", re.I),
             re.compile(r"^(left|right) rectus abdominis$", re.I))]


def embedded_pair(a: str, b: str) -> bool:
    """True for a (sheet, muscle) pair of EMBEDDED, either way round, on the same side."""
    for s_, m_ in EMBEDDED:
        for x, y in ((a, b), (b, a)):
            if s_.match(x) and m_.match(y) and x.split()[0].lower() == y.split()[0].lower():
                return True
    return False


def trim_embedded(parts: list[Part], near: float = 0.006) -> list[str]:
    """Cuts the triangles of each EMBEDDED sheet lying inside its muscle or over it (centroid
    inside by winding number, or within `near` of its surface): the sheet then ends at the
    muscle's border (the source sheet also covered the front of the rectus, undulating through its
    surface: patches of rectus showed through it). Vertices are kept (per-vertex arrays stay
    valid). Returns a report."""
    out = []
    for p in parts:
        for s_, m_ in EMBEDDED:
            if not s_.match(p.name):
                continue
            side = p.name.split()[0].lower()
            for q in parts:
                if not (m_.match(q.name) and q.name.split()[0].lower() == side):
                    continue
                t = p.indices.reshape(-1, 3)
                c = p.positions[t].astype(np.float64).mean(1)
                lo, hi = q.positions.min(0) - near, q.positions.max(0) + near
                box = ((c > lo) & (c < hi)).all(1)
                if not box.any():
                    continue
                qx, qt = q.positions.astype(np.float64), q.indices.reshape(-1, 3).astype(np.int64)
                w = np.zeros(len(t))
                w[box] = Winding(qx, qt)(c[box])
                d = np.full(len(t), np.inf)
                d[box] = cKDTree(_surface(qx, qt)[0]).query(c[box], workers=WORKERS)[0]
                cut = (w > 0.5) | (d < near)
                if cut.any():
                    p.indices = t[~cut].ravel().astype(p.indices.dtype)
                    out.append(f"{p.name} in {q.name}: {int(cut.sum())}/{len(t)} triangles")
    return out


def _decide(parts, meshes, a, b, dirs, U0, depth, gdepth, reach, clear: float = 0.002):
    """Which muscle of a crossing pair goes over the other, and the share of the move it takes.
    Primary: the layering. The muscle lying less deep under the skin around the overlap (median
    over its vertices within the overlap's extent + 1 cm) goes over, when the two differ by more
    than `clear`. Otherwise (same depth: side-by-side muscles, one embedded in the other) the
    cheaper separation: ray-cast exit distances along the skin normal for a over b vs b over a."""
    pts = np.concatenate([meshes[i].x[h[0]] for (i, j), h in dirs.items()])
    c = pts.mean(0)
    r = float(np.linalg.norm(pts - c, axis=1).max()) + 0.01

    def local(i):
        m = np.nonzero(np.linalg.norm(meshes[i].x - c, axis=1) < r)[0]
        return float(np.median(depth(i, m))) if len(m) >= 3 else gdepth[i]
    da, db = local(a), local(b)
    ca = cb = 0.0
    if abs(da - db) < clear:
        cost = {a: [], b: []}  # cost[x]: exit distances if x goes over
        for (i, j), (v, d, w) in dirs.items():
            xi, u = meshes[i].x[v], U0[i][v]
            for sgn, over in ((1.0, i), (-1.0, j)):
                te, _ = _exits(meshes[j], xi, sgn * u, reach, w)
                cost[over].append(np.where(np.isfinite(te), te, reach))
        ca, cb = (float(np.mean(np.concatenate(cost[k]))) for k in (a, b))
        da, db = (0.0, 1.0) if ca < cb else (1.0, 0.0)
    sup, deep = (a, b) if da <= db else (b, a)
    zs, zd = _is_import(parts[sup]), _is_import(parts[deep])
    share = 1.0 if (zs and not zd) else 0.0 if (zd and not zs) else 0.5
    return {"sup": sup, "deep": deep, "share_sup": share, "cost": (ca, cb)}
