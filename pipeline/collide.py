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
from scipy.ndimage import distance_transform_edt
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
    bf = {i: [] for i in range(nseg)}
    for p in parts:
        s = rigmod.bone_segment(p)
        if s is not None and not rigmod.PATELLA_RE.search(p.name):   # the patella is not rigid with the leg
            bx[s].append(p.positions.astype(np.float64))
            bf[s].append((p.positions.astype(np.float64), np.asarray(p.indices, np.int64).reshape(-1, 3)))
    X = {i: np.vstack(v) for i, v in bx.items() if v}
    rng = np.random.default_rng(0)
    blobs, grids, samples = [], [], []
    off = 0
    sp_all, seg_all = [], []
    for i in sorted(X):
        x = X[i]
        lo = np.round(x.min(0) - 0.01, 5)
        dims = np.ceil((x.max(0) + 0.01 - lo) / STEP).astype(int) + 1
        d = _signed_distance(bf[i], lo, dims).ravel()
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


# --- signed distance of a union of closed triangle meshes on a regular grid
# Sign: winding number of the grid nodes, counted by casting the grid lines along x, y and z through
# the triangles (each crossing adds -+1 by the side its outward normal faces), majority of the three
# directions -> robust to the odd hole or non-manifold patch, and overlapping meshes (vertebra +
# disk) just add up. Magnitude: exact distance to the nearest triangle within NARROW of the surface
# (candidates from a k-d tree of dense surface samples), a distance-transform estimate (~STEP) farther.
# Earlier version: sign "behind the nearest VERTEX normal" within 15 mm -- wrong on these coarse bone
# meshes (femur edges ~11 mm, hip bone ~7.5 mm): beside a large face, in a concave fossa or near a
# crest, the nearest vertex's normal puts outside points inside (and vertex distance != surface distance).

SAMPLE_H = 0.003    # m, surface sample spacing for the nearest-triangle candidates
K_CAND = 8
NARROW = 0.012     # m, nodes this close to a surface sample get exact distances


def _signed_distance(meshes: list[tuple[np.ndarray, np.ndarray]], lo: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Signed distance (m, inside < 0, |d| clipped to CLIP) at the nodes lo + STEP * ijk, shape dims."""
    xs, fs, n0 = [], [], 0
    for x, f in meshes:
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        if len(f) == 0:
            continue
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        if (a * np.cross(b, c)).sum() < 0:      # inward-wound mesh: flip it
            f = f[:, [0, 2, 1]]
        xs.append(x)
        fs.append(f + n0)
        n0 += len(x)
    V = np.vstack(xs)
    T = V[np.vstack(fs)]                         # (m, 3 corners, 3)
    votes = np.zeros(tuple(dims), np.int8)
    for ax in range(3):
        votes += _winding_axis(T, lo, dims, ax) > 0
    inside = votes >= 2
    d = _unsigned_distance(T, lo, dims)
    return np.where(inside.ravel(), -d, d).reshape(tuple(dims))


def _winding_axis(T: np.ndarray, lo: np.ndarray, dims: np.ndarray, ax: int) -> np.ndarray:
    """Winding number at every grid node from the crossings of the grid lines parallel to axis ax."""
    u, v = [k for k in range(3) if k != ax]
    # grid lines shifted by a tiny irrational fraction of a cell: no line runs exactly through a vertex or an edge
    eu, ev = 1.234567e-4 * STEP, 0.7654321e-4 * STEP
    pu = (T[:, :, u] - lo[u] - eu) / STEP
    pv = (T[:, :, v] - lo[v] - ev) / STEP
    i0 = np.maximum(np.ceil(pu.min(1)).astype(np.int64), 0)
    i1 = np.minimum(np.floor(pu.max(1)).astype(np.int64), dims[u] - 1)
    j0 = np.maximum(np.ceil(pv.min(1)).astype(np.int64), 0)
    j1 = np.minimum(np.floor(pv.max(1)).astype(np.int64), dims[v] - 1)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    t = np.repeat(np.arange(len(T)), cnt)
    r = np.arange(len(t)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ii = i0[t] + r // nj[t]
    jj = j0[t] + r % nj[t]
    # 2D edge functions of the line (ii, jj) against the projected triangle
    au, av = pu[t, 0] - ii, pv[t, 0] - jj
    bu, bv = pu[t, 1] - ii, pv[t, 1] - jj
    cu, cv = pu[t, 2] - ii, pv[t, 2] - jj
    w0 = bu * cv - bv * cu
    w1 = cu * av - cv * au
    w2 = au * bv - av * bu
    hit = ((w0 > 0) & (w1 > 0) & (w2 > 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0))
    t, ii, jj, w0, w1, w2 = t[hit], ii[hit], jj[hit], w0[hit], w1[hit], w2[hit]
    area = w0 + w1 + w2
    w = (w0 * T[t, 0, ax] + w1 * T[t, 1, ax] + w2 * T[t, 2, ax]) / area
    if ax == 1:                                  # (u, v, ax) = (x, z, y) is left-handed
        area = -area                             # now > 0: the outward normal faces +ax
    k = np.ceil((w - lo[ax]) / STEP).astype(np.int64)    # first node past the crossing
    keep = k < dims[ax]
    k = np.maximum(k[keep], 0)
    step = np.where(area[keep] > 0, -1, 1)       # entering a solid through a face that looks back (-ax)
    shp = [int(dims[0]), int(dims[1]), int(dims[2])]
    idx = [None, None, None]
    idx[u], idx[v], idx[ax] = ii[keep], jj[keep], k
    acc = np.zeros(int(np.prod(shp)), np.int32)
    np.add.at(acc, np.ravel_multi_index(idx, shp), step)
    return np.cumsum(acc.reshape(shp), axis=ax)


def _unsigned_distance(T: np.ndarray, lo: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Distance (m, clipped to CLIP) from the grid nodes to the nearest triangle of T (flat, C order)."""
    # dense samples of every triangle (barycentric lattice, level from its longest edge)
    e = np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2).max(1)
    lev = np.clip(np.ceil(e / SAMPLE_H), 1, 64).astype(np.int64)
    samp, tri = [], []
    for L in np.unique(lev):
        sel = np.nonzero(lev == L)[0]
        a, b = np.meshgrid(np.arange(L + 1), np.arange(L + 1), indexing="ij")
        ok = a + b <= L
        bw = np.stack([a[ok], b[ok], L - a[ok] - b[ok]], 1) / L            # (s, 3)
        samp.append(np.einsum("sk,tkc->tsc", bw, T[sel]).reshape(-1, 3))
        tri.append(np.repeat(sel, len(bw)))
    samp, tri = np.vstack(samp), np.concatenate(tri)
    u = _first_of_cells(samp, 1e-6)                                         # shared corners once
    samp, tri = samp[u], tri[u]
    # nearest sampled node of every node (Euclidean distance transform): band and far estimate
    shp = tuple(int(v) for v in dims)
    q = np.clip(np.round((samp - lo) / STEP).astype(np.int64), 0, np.asarray(shp) - 1)
    flat = np.ravel_multi_index(q.T, shp)
    occ = np.zeros(shp, bool)
    occ.flat[flat] = True
    rep = np.zeros(int(np.prod(shp)), np.int64)
    rep[flat] = np.arange(len(samp))                                        # one sample per occupied node
    edt, ind = distance_transform_edt(~occ, return_indices=True)
    gp = lo + np.stack(np.meshgrid(*[np.arange(d) for d in shp], indexing="ij"), -1).reshape(-1, 3) * STEP
    nearest = rep[np.ravel_multi_index(ind.reshape(3, -1), shp)]
    out = np.minimum(np.linalg.norm(gp - samp[nearest], axis=1), CLIP)     # within ~STEP of the truth
    # exact in a narrow band around the surface
    band = np.nonzero(edt.ravel() * STEP <= NARROW)[0]
    tree = cKDTree(samp)
    for c in range(0, len(band), 200000):
        b = band[c:c + 200000]
        _, j = tree.query(gp[b], k=K_CAND, workers=4)
        cand = tri[j]                                                       # (n, K)
        dd = _point_triangle_distance(np.repeat(gp[b], K_CAND, 0), T[cand.ravel()]).reshape(-1, K_CAND)
        out[b] = np.minimum(dd.min(1), CLIP)
    return out


def _first_of_cells(x: np.ndarray, h: float) -> np.ndarray:
    """Index of one point per occupied cube of side h."""
    q = np.floor((x - x.min(0)) / h).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]                      # < 2^21 cells per axis
    return np.unique(key, return_index=True)[1]


def _point_triangle_distance(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Exact distance from points p (n, 3) to triangles T (n, 3, 3), row by row."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    best = np.full(len(p), np.inf)
    for s, t in ((a, b), (b, c), (c, a)):                                   # edges
        e = t - s
        ee = np.maximum((e * e).sum(1), 1e-30)
        h = np.clip(((p - s) * e).sum(1) / ee, 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(p - s - h[:, None] * e, axis=1))
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1)
    ok = nn > 1e-14
    n = n / np.maximum(nn, 1e-30)[:, None]
    h = ((p - a) * n).sum(1)
    q = p - h[:, None] * n                                                  # projection on the plane
    inside = ok.copy()
    for s, t in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(t - s, q - s) * n).sum(1) >= 0
    return np.where(inside, np.minimum(best, np.abs(h)), best)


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
