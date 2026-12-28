"""Per-vertex fibre direction and tendon weight of the muscles (the viewer's `fib` stream).

The source muscle meshes include their tendons and aponeuroses (finger flexor tendons, the
palmar aponeurosis of palmaris longus, the external oblique's aponeurosis over the rectus): the
shader paints vertices pale and glossy by this weight, and draws the striation along the fibre
direction.

- s: harmonic coordinate along the muscle (0 / 1 on the 2 % end caps of its long axis); the fibre
  direction is its surface gradient.
- tendon where the muscle is thin: its cross-section at that s is much narrower than the belly
  (long tendons), or the surface is a thin sheet (< ~2 mm, opposite surface found along -normal)
  in a muscle whose belly is thick (aponeuroses, tendon fans);
- the abdominal wall: the obliques and transversus are aponeurotic medial to the semilunar line
  (lateral border of the rectus abdominis); the latissimus dorsi over the lower back (the
  thoracolumbar aponeurosis part).
"""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from common import Part
from skinning import weld, edges_of

BINS = 32
ABDO = re.compile(r"\b(external|internal) (abdominal )?oblique\b|transversus abdominis", re.I)
LAT = re.compile(r"latissimus dorsi", re.I)
SKIP = re.compile(r"heart|papillary|myocard|ventric|atri", re.I)       # cardiac muscle


def _laplacian(X, e):
    n = len(X)
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l, (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr(), A


def _harmonic(L, A, fixed, val):
    n = L.shape[0]
    s = np.zeros(n)
    s[fixed] = val[fixed]
    nc, lab = csgraph.connected_components(A, directed=False)
    ok = np.zeros(nc, bool)
    ok[lab[fixed]] = True
    free = ~fixed & ok[lab]
    if free.any():
        Lff = L[free][:, free].tocsc() + sp.identity(int(free.sum())) * 1e-12
        s[free] = spla.spsolve(Lff, -L[free][:, fixed] @ s[fixed])
    return np.clip(s, 0, 1), ok[lab]


def _thickness(X, N):
    """Distance to the nearest vertex whose normal faces the other way (the opposite surface)."""
    tree = cKDTree(X)
    k = min(48, len(X))
    d, j = tree.query(X, k=k, workers=-1)
    opp = (N[j] * N[:, None, :]).sum(2) < -0.5
    d = np.where(opp, d, np.inf)
    return d.min(1)


def _smooth_scalar(X, e, f, sigma):
    L, _ = _laplacian(X, e)
    n = len(X)
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l ** 2, (e[:, 0], e[:, 1])), shape=(n, n))
    A = A + A.T
    L2 = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    return spla.splu((sp.identity(n) + (sigma ** 2 / 1.5) * L2).tocsc()).solve(f)


def compute(parts: list[Part]) -> int:
    """Sets p.info['_fib'] (n, 4) float32 (fibre dir xyz, tendon 0..1) on muscles. Returns count."""
    rect = [p.positions for p in parts if p.system == "muscular" and re.search(r"rectus abdominis", p.name, re.I)]
    rect = np.vstack(rect).astype(np.float64) if rect else None
    cnt = 0
    for p in parts:
        if p.system != "muscular" or len(p.positions) < 30 or SKIP.search(p.name):
            continue
        X, inv, tris = weld(p)
        if len(tris) < 20:
            continue
        n = len(X)
        first = np.zeros(n, int)
        first[inv] = np.arange(len(inv))
        N = p.normals[first].astype(np.float64)
        e = edges_of(tris)
        L, A = _laplacian(X, e)
        c = X - X.mean(0)
        ax = np.linalg.svd(c[:: max(1, n // 4000)], full_matrices=False)[2][0]
        t = c @ ax
        lo, hi = np.quantile(t, 0.02), np.quantile(t, 0.98)
        fixed = (t <= lo) | (t >= hi)
        s, ok = _harmonic(L, A, fixed, (t >= hi).astype(float))
        s = np.where(ok, s, np.clip((t - lo) / max(hi - lo, 1e-9), 0, 1))
        # fibre direction: surface gradient of s, per triangle, area-averaged onto vertices
        a, b, cc = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
        fn = np.cross(b - a, cc - a)
        ar = np.linalg.norm(fn, axis=1, keepdims=True)
        fnu = fn / np.maximum(ar, 1e-15)
        g = (np.cross(fnu, cc - b) * s[tris[:, 0], None] + np.cross(fnu, a - cc) * s[tris[:, 1], None] +
             np.cross(fnu, b - a) * s[tris[:, 2], None])          # gradient * 2*area
        G = np.zeros((n, 3))
        for k in range(3):
            np.add.at(G, tris[:, k], g)
        ln = np.linalg.norm(G, axis=1, keepdims=True)
        fdir = np.where(ln > 1e-12, G / np.maximum(ln, 1e-12), ax[None, :])
        # cross-section size along s
        vb = np.minimum((s * BINS).astype(int), BINS - 1)
        cen = np.stack([np.bincount(vb, X[:, k], BINS) for k in range(3)], 1) / np.maximum(np.bincount(vb, minlength=BINS), 1)[:, None]
        rad = np.bincount(vb, np.linalg.norm(X - cen[vb], axis=1), BINS) / np.maximum(np.bincount(vb, minlength=BINS), 1)
        filled = np.bincount(vb, minlength=BINS) > 0
        R = np.quantile(rad[filled], 0.85) if filled.any() else 0
        length = hi - lo
        tend = np.zeros(n)
        if R > 0 and length > 4 * R:                                # elongated muscles: thin = tendon
            q = rad[vb] / R
            tend = np.clip((0.42 - q) / (0.42 - 0.22), 0, 1)
        th = _thickness(X, N)
        fin = np.isfinite(th)
        if fin.sum() > 20:
            # thickness along the muscle: the median of each cross-section (a belly's thin rims
            # do not count); far thinner than the belly = tendon (the four tendons of a finger
            # flexor fan out across the hand: wide, but each thin)
            mt = np.full(BINS, np.nan)
            for k in range(BINS):
                m = (vb == k) & fin
                if m.sum() >= 3:
                    mt[k] = np.median(th[m])
            belly = np.nanquantile(mt, 0.9) if np.isfinite(mt).any() else 0
            if belly > 0.006:
                q = np.where(np.isfinite(mt), mt / belly, 1.0)[vb]
                tend = np.maximum(tend, np.clip((0.5 - q) / 0.2, 0, 1))
                # thin sheets of a thick muscle (aponeuroses, fans)
                tend = np.maximum(tend, np.clip((0.0022 - th) / 0.001, 0, 1))
        if ABDO.search(p.name) and rect is not None:
            # medial to the semilunar line (lateral border of the rectus, ~2.5 cm margin)
            yb = np.round(rect[:, 1] / 0.02).astype(int)
            edge = {}
            for k in np.unique(yb):
                edge[k] = np.abs(rect[yb == k, 0]).max()
            ky = np.round(X[:, 1] / 0.02).astype(int)
            xl = np.array([edge.get(k, np.nan) for k in ky])
            over = np.isfinite(xl) & (X[:, 2] > np.median(X[:, 2]) - 0.02)
            w = np.clip((xl + 0.025 - np.abs(X[:, 0])) / 0.015, 0, 1)
            tend = np.maximum(tend, np.where(over, w, 0))
        if LAT.search(p.name):
            ylo = np.quantile(X[:, 1], 0.45)
            w = np.clip((0.07 - np.abs(X[:, 0])) / 0.02, 0, 1) * np.clip((ylo - X[:, 1]) / 0.03, 0, 1)
            tend = np.maximum(tend, w)
        tend = np.clip(_smooth_scalar(X, e, tend, 0.004), 0, 1)
        fib = np.zeros((n, 4), np.float32)
        fib[:, :3] = fdir
        fib[:, 3] = tend
        p.info["_fib"] = fib[inv]
        cnt += 1
    return cnt
