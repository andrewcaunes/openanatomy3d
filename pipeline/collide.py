"""Bone-collision data for the articulated humans.

For every body segment: a coarse signed-distance grid of its bones (rest space, inside < 0) and a
set of sample points on its bone surfaces. The viewer moves the samples of each segment into the
rest frame of every other segment and looks up the grid: a sample deeper than a few millimetres
inside another segment's bone is a bone conflict (the pose is not anatomically possible).

Articular surfaces already touch their partner at rest (humeral head in the glenoid, femoral head
in the acetabulum...): a sample within EXCL of another segment's bone at rest is not tested
against that segment.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

import rig as rigmod
from common import Part

STEP = 0.004       # m, grid spacing
CLIP = 0.03        # m, distances stored up to +-CLIP (int8, 0.25 mm units)
EXCL = 0.006       # m, rest proximity that marks an articular contact
N_SAMPLES = {"trunk": 2500}
# m, radius of the articular region around each joint centre (keyed by the child segment)
ARTICULAR = {"clavicle": 0.02, "girdle": 0.025, "humerus": 0.03, "forearm": 0.035, "hand": 0.03, "femur": 0.032, "leg": 0.045, "foot": 0.035}
# segment pairs never tested: the scapula glides on the ribs over subscapularis / serratus
IGNORE: list[tuple[str, str]] = []


def build(parts: list[Part], rig: dict) -> tuple[bytes, dict]:
    segs = [s["name"] for s in rig["segments"]]
    nseg = len(segs)
    bx = {i: [] for i in range(nseg)}
    bn = {i: [] for i in range(nseg)}
    for p in parts:
        s = rigmod.bone_segment(p)
        if s is not None:
            bx[s].append(p.positions.astype(np.float64))
            bn[s].append(p.normals.astype(np.float64))
    X = {i: np.vstack(v) for i, v in bx.items() if v}
    Nn = {i: np.vstack(bn[i]) for i in X}
    trees = {i: cKDTree(X[i]) for i in X}
    rng = np.random.default_rng(0)
    blobs, grids, samples = [], [], []
    off = 0
    sp_all, seg_all = [], []
    for i in sorted(X):
        x, nrm = X[i], Nn[i]
        lo = x.min(0) - 0.01
        dims = np.ceil((x.max(0) + 0.01 - lo) / STEP).astype(int) + 1
        g = np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), -1).reshape(-1, 3)
        gp = lo + g * STEP
        d, j = trees[i].query(gp, workers=-1, distance_upper_bound=CLIP * 2)
        fin = np.isfinite(d)
        jj = np.minimum(j, len(x) - 1)
        # inside: behind the nearest surface normal, and close to it (bones are thin; a far point
        # behind a concave surface is outside)
        inside = fin & (((gp - x[jj]) * nrm[jj]).sum(1) < 0) & (d < 0.015)
        d = np.where(fin, d, CLIP) * np.where(inside, -1.0, 1.0)
        q = np.clip(np.round(d / 0.00025), -127, 127).astype(np.int8)   # 0.25 mm units
        blobs.append(q.tobytes())
        grids.append({"seg": i, "origin": [round(float(v), 5) for v in lo], "dims": [int(v) for v in dims],
                      "offset": off})
        off += q.size
        k = N_SAMPLES.get(segs[i].split(".")[0], 700)
        pick = rng.choice(len(x), size=min(k, len(x)), replace=False)
        sp_all.append(x[pick])
        seg_all.append(np.full(len(pick), i, np.uint8))
    grid_bytes = b"".join(blobs)
    pad = (-len(grid_bytes)) % 4
    grid_bytes += b"\0" * pad
    sp = np.vstack(sp_all).astype(np.float32)
    sa = np.concatenate(seg_all)
    # articular contacts (and overlaps in the data): at rest within EXCL of another segment's bone,
    # measured with the very lookup the check uses -> that pair is not tested for this sample
    grid = np.frombuffer(grid_bytes, np.int8)
    ex = np.full(len(sp), 255, np.uint8)
    best = np.full(len(sp), -np.inf)
    for gd in grids:
        dep = _lookup(grid, gd, STEP, sp.astype(np.float64)) * -0.00025
        m = (sa != gd["seg"]) & (dep > -EXCL) & (dep > best)
        ex[m], best[m] = gd["seg"], dep[m]
    # articular region of each joint: samples of the two segments near the joint centre roll on
    # each other's cartilage (the fitted axis is a few mm off the true contact): not tested
    # against each other
    spd = sp.astype(np.float64)
    for c, sg in enumerate(rig["segments"]):
        par = sg["parent"]
        if par is None:
            continue
        r = ARTICULAR.get(sg["name"].split(".")[0])
        if r is None:
            continue
        near = np.linalg.norm(spd - np.asarray(sg["pivot"]), axis=1) < r
        ex[near & (sa == c)] = par
        ex[near & (sa == par)] = c
    meta = np.stack([sa, ex], 1).astype(np.uint8)
    data = grid_bytes + sp.tobytes() + meta.tobytes()
    ign = []
    for a_, b_ in IGNORE:
        for i, nm in enumerate(segs):
            if nm.split(".")[0] == a_:
                for j, nm2 in enumerate(segs):
                    if nm2.split(".")[0] == b_:
                        ign.append([i, j])
    desc = {"step": STEP, "unit": 0.00025, "grids": grids, "gridBytes": len(grid_bytes),
            "samples": int(len(sp)), "ignore": ign, "threshold": 0.003}
    return data, desc


def _lookup(grid: np.ndarray, gd: dict, step: float, loc: np.ndarray) -> np.ndarray:
    """Grid value (0.25 mm units, inside < 0) at rest-space points; +127 outside the grid."""
    q = np.round((loc - np.asarray(gd["origin"])) / step).astype(int)
    dims = np.asarray(gd["dims"])
    ok = ((q >= 0) & (q < dims)).all(1)
    out = np.full(len(loc), 127.0)
    qq = q[ok]
    out[ok] = grid[gd["offset"] + (qq[:, 0] * dims[1] + qq[:, 1]) * dims[2] + qq[:, 2]]
    return out


def penetration(rig: dict, pose: dict, data: bytes, desc: dict, thresh: float = 0.003):
    """Python twin of the viewer check (used by the offline sweep). Returns {(segA, segB): depth}."""
    import skinning as posebake
    Rm, T = posebake.segment_transforms(rig, pose)
    gb = desc["gridBytes"]
    grid = np.frombuffer(data[:gb], np.int8)
    n = desc["samples"]
    sp = np.frombuffer(data[gb:gb + 12 * n], np.float32).reshape(n, 3).astype(np.float64)
    meta = np.frombuffer(data[gb + 12 * n:gb + 14 * n], np.uint8).reshape(n, 2)
    sa = meta[:, 0].astype(int)
    world = np.einsum("nij,nj->ni", Rm[sa], sp) + T[sa]
    out = {}
    for gdesc in desc["grids"]:
        b = gdesc["seg"]
        m = (sa != b) & (meta[:, 1] != b)
        for i_, j_ in desc.get("ignore", []):
            if j_ == b:
                m &= sa != i_
            if i_ == b:
                m &= sa != j_
        if not m.any():
            continue
        loc = np.einsum("ji,nj->ni", Rm[b], world[m] - T[b])      # into b's rest frame
        dep = -_lookup(grid, gdesc, desc["step"], loc) * desc["unit"]
        hit = dep > thresh
        if hit.any():
            src = sa[m][hit]
            for a in np.unique(src):
                out[(int(a), b)] = float(dep[hit][src == a].max())
    return out
