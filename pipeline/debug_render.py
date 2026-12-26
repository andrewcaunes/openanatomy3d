"""Tiny offline point-splat renderer for checking pipeline geometry (no GPU / browser needed)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def sample(pos, tris, n=600_000, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    fn = np.cross(b - a, c - a)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    k = rng.choice(len(tris), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    p = a[k] + (b[k] - a[k]) * u[:, None] + (c[k] - a[k]) * v[:, None]
    return p, fn[k]


def render(meshes, view="front", size=900, out="/tmp/r.png", center=None, extent=None, n=600_000):
    """meshes: list of (pos, tris, rgb). view: front|back|left|right|top or (yaw_deg, pitch_deg)."""
    yaw = {"front": 0, "back": 180, "left": -90, "right": 90}.get(view, 0) if isinstance(view, str) else view[0]
    pitch = 0 if isinstance(view, str) else view[1]
    ry, rp = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rp), -np.sin(rp)], [0, np.sin(rp), np.cos(rp)]])
    R = Rx @ Ry
    P, N, C = [], [], []
    for pos, tris, rgb in meshes:
        pos, tris = np.asarray(pos, np.float64), np.asarray(tris)
        if center is not None and extent is not None:   # crop to the view box before sampling
            cen = pos[tris].mean(1)
            tris = tris[np.abs(cen - np.asarray(center)).max(1) < extent * 0.75]
            if len(tris) == 0:
                continue
        p, nn = sample(pos, tris, n=n)
        P.append(p @ R.T), N.append(nn @ R.T), C.append(np.broadcast_to(np.asarray(rgb, float), p.shape))
    P, N, C = np.vstack(P), np.vstack(N), np.vstack(C)
    if center is None:
        center = (P.max(0) + P.min(0)) / 2
    else:
        center = np.asarray(center) @ R.T
    if extent is None:
        extent = (P.max(0) - P.min(0))[:2].max() * 1.05
    px = ((P[:, 0] - center[0]) / extent + 0.5) * size
    py = (0.5 - (P[:, 1] - center[1]) / extent) * size
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    px, py, z = px[ok].astype(int), py[ok].astype(int), P[ok, 2]
    N, C = N[ok], C[ok]
    shade = np.abs(N @ np.array([0.3, 0.4, 0.86])) * 0.75 + 0.25
    col = C * shade[:, None]
    order = np.argsort(z)                      # far first; later (nearer) writes win
    img = np.full((size, size, 3), 30, np.uint8)
    img[py[order], px[order]] = (np.clip(col[order], 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img).save(out)
    return out
