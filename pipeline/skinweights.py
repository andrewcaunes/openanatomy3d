"""Volumetric (bone-heat) skinning weights around each joint: harmonic weights solved in a lattice
of the tissue inside the skin, with the arm/chest and thigh/thigh contacts cut, muscles kept to
their attachments, vessels smoothed along their length."""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import Part, vertex_normals
import rig as rigmod
from skinning import laplacian, smooth, smooth_geodesic, _distal_segments, weld, edges_of


CORNERS = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])


RADIUS = {"shoulder": 0.24, "elbow": 0.12, "wrist": 0.08, "hip": 0.17, "knee": 0.13, "ankle": 0.09}
AXILLA = {"shoulder": 0.085, "hip": 0.10}   # m along the limb past which limb and body are split
CELL = {"shoulder": 0.0075, "elbow": 0.005, "wrist": 0.004, "hip": 0.0075, "knee": 0.006, "ankle": 0.0045}


def _weights_matrix(sk: np.ndarray, nseg: int) -> np.ndarray:
    """Dense (n, nseg) weights from the packed skin (n, 8): 4 segments, 4 weights (u8, sum 255)."""
    W = np.zeros((len(sk), nseg))
    r = np.arange(len(sk))
    for i in range(4):
        np.add.at(W, (r, sk[:, i]), sk[:, 4 + i] / 255.0)
    return W


def _topk(W: np.ndarray, k: int = 4) -> np.ndarray:
    """Pack the k largest weights per row (renormalised, u8 summing exactly to 255)."""
    o = np.argsort(-W, 1)[:, :k]
    a = np.clip(np.take_along_axis(W, o, 1), 0, None)
    s_ = a.sum(1, keepdims=True)
    a = np.where(s_ > 0, a / np.maximum(s_, 1e-12), np.eye(k)[0])
    q = np.floor(a * 255).astype(np.int64)
    rem = 255 - q.sum(1)                      # hand the rounding remainder to the largest weights
    frac = a * 255 - q
    order = np.argsort(-frac, 1)
    for j in range(k):
        give = rem > j
        q[give, order[give, j]] += 1
    sk = np.zeros((len(W), 8), np.uint8)
    sk[:, :k] = o
    sk[:, 4:4 + k] = q
    sk[q[:, 0] == 255, 1:4] = sk[q[:, 0] == 255, 0:1]   # unused slots: same segment, weight 0
    return sk


class Lattice:
    """Rest-pose lattice of all tissue around one joint (cells inside the skin). Harmonic
    (volumetric bone-heat) weights for every segment: 1 on the segment's bones, 0 on the other
    bones, the existing weights on the rim, Laplace-smooth in between. Edges bridging a gap
    between two skin sheets (arm against chest, thigh against thigh) are cut."""

    def __init__(self, parts: list[Part], rig: dict, joint: dict, h: float | None = None, radius: float | None = None):
        kind = joint["id"].split(".")[0]
        radius = radius or RADIUS.get(kind, 0.13)
        h = h or CELL.get(kind, 0.005)
        self.h, self.radius = h, radius
        seg = joint["seg"]
        nseg = self.nseg = len(rig["segments"])
        self.seg, self.par = seg, rig["segments"][seg]["parent"]
        self.distal = np.array(sorted(_distal_segments(rig, seg)))
        self.piv = piv = np.asarray(rig["segments"][seg]["pivot"])
        self.near = {}
        for k, p in enumerate(parts):
            x = p.positions.astype(np.float64)
            if np.linalg.norm(x - piv, axis=1).min() < radius:
                self.near[k] = x
        kd = lambda k: "bone" if rigmod.bone_segment(parts[k]) is not None else ("skin" if parts[k].id == "MH_skin" else "soft")
        self.kind = {k: kd(k) for k in self.near}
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
        stree = cKDTree(sx)
        _, js = stree.query(cc, workers=-1)
        ci = ci[((cc - sx[js]) * sn[js]).sum(1) < 0.75 * h]
        cn = (ci[:, None, :] + CORNERS[None]).reshape(-1, 3)
        key = (cn[:, 0] * (nb + 1) + cn[:, 1]) * (nb + 1) + cn[:, 2]
        ukey, inv = np.unique(key, return_inverse=True)
        cell_nodes = inv.reshape(-1, 8)
        ijk = np.stack([ukey // ((nb + 1) ** 2), (ukey // (nb + 1)) % (nb + 1), ukey % (nb + 1)], 1)
        X = lo + ijk * h
        pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
        e = np.unique(np.sort(np.vstack([cell_nodes[:, [a, b]] for a, b in pairs]), 1), axis=0)
        # existing weights of the nearest tissue (for the rim and the gap test)
        tk = [k for k in self.near if self.kind[k] != "bone"]
        allx = np.vstack([self.near[k] for k in tk])
        allW = np.vstack([_weights_matrix(parts[k].info["_skin"], nseg) for k in tk])
        _, ja = cKDTree(allx).query(X, workers=-1)
        lab = allW[ja].argmax(1)
        ds, jsn = stree.query(X, workers=-1)
        nn = sn[jsn]
        gap = ((nn[e[:, 0]] * nn[e[:, 1]]).sum(1) < -0.3) & (ds[e[:, 0]] < 2 * h) & (ds[e[:, 1]] < 2 * h) & \
              (lab[e[:, 0]] != lab[e[:, 1]])
        # tissue under skin painted for segments that are not neighbours in the hierarchy (arm vs
        # chest wall, thigh vs thigh) must not be linked, near the surface
        e = e[~gap]
        # bones
        bx = np.vstack([self.near[k] for k in bone_k])
        bnrm = np.vstack([parts[k].normals for k in bone_k]).astype(np.float64)
        bseg = np.concatenate([np.full(len(self.near[k]), rigmod.bone_segment(parts[k])) for k in bone_k])
        db, jb = cKDTree(bx).query(X, workers=-1)
        in_bone = (db < 0.0025) | ((((X - bx[jb]) * bnrm[jb]).sum(1) < 0) & (db < 0.012))
        rim = np.linalg.norm(X - piv, axis=1) > radius - 2.5 * h
        self.ncells = len(ci)
        self.bone_x, self.bone_n, self.bone_seg = bx, bnrm, bseg
        self.skin_x = sx
        self.skin_W = np.vstack([_weights_matrix(parts[k].info["_skin"], nseg) for k in skin_k])
        self.skin_tree = stree
        self.btrees = {sg: cKDTree(bx[bseg == sg]) for sg in np.unique(bseg)}
        mask_all = self.mask(X)
        val_all = allW[ja].copy()
        val_all[in_bone] = np.eye(nseg)[bseg[jb][in_bone]]
        n0 = len(X)

        def harmonic(e):
            fixed = in_bone | rim
            # keep only the connected components that hold fixed nodes (others would be singular)
            A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n0, n0))
            ncomp, comp = csgraph.connected_components(A, directed=False)
            good = np.zeros(ncomp, bool)
            good[np.unique(comp[fixed])] = True
            keepn = good[comp]
            remap = np.full(n0, -1)
            remap[keepn] = np.arange(keepn.sum())
            el = remap[e]
            el = el[(el >= 0).all(1)]
            sel = np.nonzero(keepn)[0]
            val, fx = val_all[sel], fixed[sel]
            L = laplacian(len(sel), el).tocsr()
            free = ~fx
            Wn = val.copy()
            if free.any():
                solve = spla.factorized(L[free][:, free].tocsc())
                B = -(L[free][:, fx] @ val[fx])
                for c in range(nseg):
                    Wn[free, c] = solve(np.ascontiguousarray(B[:, c])) if np.abs(B[:, c]).max() > 0 else 0
            Wn = np.clip(Wn, 0, None)
            return sel, el, Wn / np.maximum(Wn.sum(1, keepdims=True), 1e-12)

        self._mask_n = mask_all
        sel, el, Wn = harmonic(e)
        # The fitted skin of the hanging arm is pressed into the chest wall (thigh against thigh):
        # no geometric gap, so the field runs straight across. Past the axilla / groin, split the
        # lattice where the (masked) weights change side between limb and body, after smoothing
        # that side label by neighbour vote, and solve again.
        tcut = AXILLA.get(kind)
        self.ncut = 0
        self.tcut = tcut
        if tcut is not None:
            child = [c for c, sg in enumerate(rig["segments"]) if sg["parent"] == seg]
            axis = np.asarray(rig["segments"][child[0]]["pivot"]) - piv
            axis /= np.linalg.norm(axis)
            self.cut_axis = axis
            tt = (X - piv) @ axis
            side = np.zeros(n0)
            side[sel] = Wn[:, self.distal].sum(1)
            A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                              shape=(n0, n0)).tocsr()
            deg = np.asarray(A.sum(1)).ravel() + 1
            sb = side > 0.5
            for _ in range(4):
                sb = ((A @ sb.astype(float) + sb) / deg) > 0.5
            cut = (sb[e[:, 0]] != sb[e[:, 1]]) & (tt[e[:, 0]] > tcut) & (tt[e[:, 1]] > tcut)
            self.ncut = int(cut.sum())
            beyond = tt > tcut
            limb_ok = np.zeros(nseg, bool)
            limb_ok[self.distal] = True
            limb_ok[self.par] = True
            m2 = mask_all.copy()
            m2[beyond & sb] = limb_ok
            m2[beyond & ~sb] = ~np.isin(np.arange(nseg), self.distal)
            self._mask_n = m2
            if self.ncut:
                e = e[~cut]
                sel, el, Wn = harmonic(e)
        self.X, self.e, self.n = X[sel], el, len(sel)
        self.ukey = ukey[sel]
        self.in_bone, self.rim = in_bone[sel], rim[sel]
        self.bseg = bseg[jb][sel]
        self.rest_dep = ((X - bx[jb]) * bnrm[jb]).sum(1)[sel]
        self.W = Wn
        self.side_n = self.beyond_n = None
        if tcut is not None:
            self.side_n, self.beyond_n = sb[sel], beyond[sel]
        self.f = self.W[:, self.distal].sum(1)

    def mask(self, x: np.ndarray) -> np.ndarray:
        """rig.region_mask for points x (bones outside the lattice sphere count as far)."""
        D = np.full((len(x), self.nseg), np.inf)
        for sg, t in self.btrees.items():
            D[:, sg] = t.query(x, workers=-1, distance_upper_bound=0.05)[0]
        return rigmod.region_mask(self.skin_W[self.skin_tree.query(x, workers=-1)[1]], D)

    def vertex_side(self, sk: np.ndarray) -> np.ndarray:
        """Limb side of tissue vertices, from their own weights."""
        return _weights_matrix(sk, self.nseg)[:, self.distal].sum(1) > 0.5

    def interp(self, x: np.ndarray, field: np.ndarray, side: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Trilinear interpolation of a node field at points x; returns (values, valid mask). With
        `side`, corners past the axilla cut on the other side are left out (no smearing across)."""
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
        if side is not None and self.side_n is not None:
            ci_ = np.maximum(idx, 0)
            okc = ~self.beyond_n[ci_] | (self.side_n[ci_] == side[:, None])
            w = w * okc
            sw = w.sum(1, keepdims=True)
            valid &= sw[:, 0] > 0.2
            w = w / np.maximum(sw, 1e-12)
        sh = (len(x),) + field.shape[1:]
        out = (field[np.maximum(idx, 0)] * w.reshape(len(x), 8, *([1] * (field.ndim - 1)))).sum(1).reshape(sh)
        return out, valid

    def rim_fade(self, x: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(x - self.piv, axis=1)
        return np.clip((self.radius - 4 * self.h - r) / (4 * self.h), 0, 1)


def lattice_weights(parts: list[Part], rig: dict, kinds=tuple(RADIUS), verbose=True) -> dict[str, Lattice]:
    """Volumetric bone-heat skinning weights around the given joints, for all soft tissue and the
    skin (bones stay rigid). Distal joints first, so the big proximal regions see final weights
    on their rim."""
    order = ["ankle", "wrist", "knee", "elbow", "hip", "shoulder"]
    lats = {}
    joints = sorted((j for j in rig["joints"] if j["id"].split(".")[0] in kinds),
                    key=lambda j: order.index(j["id"].split(".")[0]) if j["id"].split(".")[0] in order else 99)
    for j in joints:
        lat = Lattice(parts, rig, j)
        lats[j["id"]] = lat
        changed = 0
        pp = rig["segments"][lat.par]["parent"]
        up = [lat.par] + ([pp] if pp is not None else [])
        if pp is not None and rig["segments"][pp]["name"].startswith("clavicle"):
            up.append(rig["segments"][pp]["parent"])   # clavicle + scapula count as one level
        local = np.r_[lat.distal, up].astype(int)
        lmask = np.zeros(lat.nseg)
        lmask[local] = 1
        for k, x in lat.near.items():
            if lat.kind[k] == "bone" or (lat.kind[k] == "skin" and lat.side_n is not None):
                continue   # shoulder / hip skin keeps MakeHuman's painted weights (made for its topology)
            if parts[k].system in rigmod.TRUNK_ONLY:
                continue
            # muscles ignore the axilla cut (their attachment set keeps them off the wrong bone)
            side = None if parts[k].system == "muscular" else lat.vertex_side(parts[k].info["_skin"])
            if side is not None and parts[k].system in TUBES:
                # a vessel / nerve is wholly the limb's or the trunk's past the cut (the basilic
                # vein lies against the chest wall but runs with the arm)
                side = np.full(len(side), side.mean() > 0.5)
            Wv, ok = lat.interp(x, lat.W, side)
            fade = lat.rim_fade(x) * ok
            # only tissue of this joint's segments, and only toward them (the hanging elbow and
            # wrist sit beside the waist and thigh: those keep their own weights)
            Wo_all = _weights_matrix(parts[k].info["_skin"], lat.nseg)
            m = (fade > 0) & (Wo_all[:, local].sum(1) > 0.5)
            Wv = Wv * lmask
            Wv = Wv / np.maximum(Wv.sum(1, keepdims=True), 1e-12)
            if not m.any():
                continue
            sk = parts[k].info["_skin"].copy()
            Wo = _weights_matrix(sk[m], lat.nseg)
            Wb = fade[m, None] * Wv[m] + (1 - fade[m, None]) * Wo
            if "_segallow" in parts[k].info:
                Wa = Wb * parts[k].info["_segallow"][None, :]
                oka = Wa.sum(1) > 1e-9
                Wb[oka] = Wa[oka]
            sk[m] = _topk(Wb)
            parts[k].info["_skin"] = sk
            changed += int(m.sum())
        if verbose:
            print(f"  bone-heat weights {j['id']}: {lat.ncells} cells, {lat.n} nodes, {changed} vertices")
    # vessels, nerves and lymphatics run continuously from trunk into the limbs: smooth their
    # weights along their own mesh so they stretch through the axilla / groin instead of tearing
    nseg = len(rig["segments"])
    for p in parts:
        if p.system not in TUBES:
            continue
        W = _weights_matrix(p.info["_skin"], nseg)
        if (W.max(1) > 0.999).all() and len(np.unique(W.argmax(1))) == 1:
            continue
        X, inv, tris = weld(p)
        first = np.zeros(len(X), int)
        first[inv] = np.arange(len(inv))
        p.info["_skin"] = _topk(smooth_geodesic(X, tris, W[first], TUBE_SMOOTH)[inv])
    # Vessels and nerves of a limb carry no body weight past the axilla / groin: lying against
    # the chest wall (thigh), they pick some up from it, and smoothing along them spreads it.
    # The body weight fades out over 4 cm past the cut, then the tube is smoothed again along
    # its length (a step would tear it).
    for lat in lats.values():
        if lat.tcut is None:
            continue
        limb = np.zeros(nseg, bool)
        limb[lat.distal] = True
        limb[lat.par] = True
        for p in parts:
            if p.system not in TUBES or "_skin" not in p.info:
                continue
            tt = (p.positions - lat.piv) @ lat.cut_axis
            f = np.clip((tt - lat.tcut) / 0.04, 0, 1)
            if not (f > 0).any():
                continue
            W = _weights_matrix(p.info["_skin"], nseg)
            if W[f > 0.5][:, lat.distal].sum(1).mean() < 0.5:
                continue                     # a vessel / nerve of the body wall
            W[:, ~limb] *= (1 - f)[:, None]
            dead = W.sum(1) < 1e-6
            W[dead, lat.distal[0]] = 1
            W /= W.sum(1, keepdims=True)
            x, inv, tris = weld(p)
            first = np.unique(inv, return_index=True)[1]
            p.info["_skin"] = _topk(smooth_geodesic(x, tris, W[first], TUBE_SMOOTH)[inv])
    # Muscles that run through a cut contact (latissimus, teres major, serratus through the
    # armpit) pick nodes from either side of it: weight steps that tear them in pose. A muscle
    # moves as a whole along its length: every cross-section takes the mean weights of its
    # position between origin and insertion (the volume weights vary across it: the medial
    # edge of the gracilis lies by the perineum and stayed with the pelvis in abduction). Then
    # smoothed along its own (welded) surface, within the bones it attaches to.
    seg_trees = _bone_trees(parts, nseg)
    depth = _seg_depths(rig)
    cord = frozenset(i for i, sg in enumerate(rig["segments"]) if sg["name"].startswith("femur"))
    root = next(i for i, sg in enumerate(rig["segments"]) if sg["parent"] is None)
    for p in parts:
        if p.system not in ("muscular", "connective") or "_skin" not in p.info:
            continue                 # tendons, aponeuroses, ligaments move like muscles
        W = _weights_matrix(p.info["_skin"], nseg)
        if (W.max(1) > 0.999).all() and len(np.unique(W.argmax(1))) == 1:
            continue
        xs = p.positions[:, 0]
        if xs.min() < -0.005 and xs.max() > 0.005 and abs(float(np.median(xs))) < 0.015:
            # a midline structure (perineal body and membrane, linea alba) belongs to the trunk:
            # following either thigh stretches it across the perineum in abduction
            W = np.zeros_like(W)
            W[:, root] = 1.0
            p.info["_skin"] = _topk(W)
            continue
        X, inv, tris = weld(p)
        first = np.zeros(len(X), int)
        first[inv] = np.arange(len(inv))
        if p.system == "connective":
            Wa = along_muscle(X, tris, W[first], None, seg_trees, depth, cord=cord)
            if Wa is not None:
                p.info["_skin"] = _topk(smooth_geodesic(X, tris, Wa, MUSCLE_SMOOTH)[inv])
            continue
        if FAN.search(p.name):
            f = max(cord, key=lambda i: W[:, i].sum())
            Wf = fibre_weights(X, root, f, seg_trees, nseg)
            if Wf is not None:
                p.info["_skin"] = _topk(smooth_geodesic(X, tris, Wf, MUSCLE_SMOOTH)[inv])
                p.info["_lbs"] = True
                continue
        Wa = along_muscle(X, tris, W[first], p.info.get("_segallow"), seg_trees, depth, cord=cord)
        Ws = smooth_geodesic(X, tris, W[first] if Wa is None else Wa, MUSCLE_SMOOTH)
        al = p.info.get("_segallow")
        if al is not None:
            Ws = Ws * al[None, :]
        Ws /= np.maximum(Ws.sum(1, keepdims=True), 1e-9)
        p.info["_skin"] = _topk(Ws[inv])
    # The skin: the armpit / groin / elbow-pit weights change within millimetres (the field is
    # split between limb and body there), which concentrates all the stretch of a raised limb in a
    # few slivers. Spread it over a few centimetres of surface.
    for p in parts:
        if p.system != "integumentary" or "_skin" not in p.info:
            continue
        W = _weights_matrix(p.info["_skin"], nseg)
        if (W.max(1) > 0.999).all():
            continue
        X, inv, tris = weld(p)
        first = np.zeros(len(X), int)
        first[inv] = np.arange(len(inv))
        p.info["_skin"] = _topk(smooth_geodesic(X, tris, W[first], SKIN_SMOOTH)[inv])
    insert_via(parts, nseg, root, seg_trees)
    trunk_core(parts, nseg, root, seg_trees)
    # External genitalia, the spermatic cord and the testicular vessels hang from the pelvis: the
    # bone heat of the thighs reached them across the groin and warped the testes in abduction
    for p in parts:
        if "_skin" in p.info and PELVIC_HANGING.search(p.name):
            W = np.zeros((len(p.positions), nseg))
            W[:, root] = 1.0
            p.info["_skin"] = _topk(W)
    return lats


VISCERA = {"cardiac", "respiratory", "digestive", "urinary", "reproductive", "endocrine"}
# axial structures with no limb attachment (the intercostal nerves took scapula weights: they slid
# with it over the ribs)
TRUNK_ONLY = re.compile(r"intercostal|subcostal|vocal|cricothyroid|thyrohyoid|epiglott|conus elasticus|"
                        r"arytenoid|cricoid|thyroid cartilage|levator ani|coccygeus|puborectalis|"
                        r"pubococcygeus|iliococcygeus|perine|pyramidalis", re.I)
CORE_MARGIN = (0.005, 0.015)     # m inside the rib cage: limb weight fades to 0 over this band
LIMB_REACH = (0.05, 0.10)        # m from a limb's bones: its weight on vessels / nerves fades out


def trunk_core(parts: list[Part], nseg: int, root: int, seg_trees: dict) -> None:
    """The bone-heat field reaches far into the trunk: the heart, the lung vessels and the aortic
    arch took clavicle weights (a shrug moved the coronary arteries), the pelvic vessels femur
    weights. Viscera move with the trunk alone; any soft vertex inside the rib cage loses its limb
    weights (fading over CORE_MARGIN); vessels, nerves and lymphatics lose a limb's weight away from
    its bones (LIMB_REACH). The changed weights are smoothed along each part."""
    from scipy.spatial import ConvexHull
    cage = [p.positions for p in parts if p.system == "skeletal" and
            re.search(r"\brib\b|sternum|manubrium|xiphoid|thoracic vertebra|costal cartilage", p.name, re.I)]
    hull = ConvexHull(np.vstack(cage).astype(np.float64)) if cage else None
    for p in parts:
        if "_skin" not in p.info or p.system in ("skeletal", "integumentary"):
            continue
        W = _weights_matrix(p.info["_skin"], nseg)
        limb = np.ones(nseg, bool)
        limb[root] = False
        if not (W[:, limb] > 1e-4).any():
            continue
        if p.system in VISCERA or TRUNK_ONLY.search(p.name):
            keep = np.zeros(len(W))
            Wn = W * 0
        else:
            x = p.positions.astype(np.float64)
            keep = np.ones(len(W))
            if hull is not None:
                depth = -(x @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1)
                lo, hi = CORE_MARGIN
                keep = np.clip((hi - depth) / (hi - lo), 0, 1)
            Wn = W * keep[:, None]
            if p.system in TUBES and root in seg_trees:
                # only where the trunk skeleton is the nearer one (a limb's own vessels far from
                # its bones keep their weights)
                lo, hi = LIMB_REACH
                dt, _ = seg_trees[root].query(x, workers=-1)
                for g in np.nonzero(limb & (W > 1e-4).any(0))[0]:
                    if g in seg_trees:
                        d, _ = seg_trees[g].query(x, workers=-1)
                        Wn[:, g] *= np.where(dt < d, np.clip((hi - d) / (hi - lo), 0, 1), 1.0)
        Wn[:, root] = W[:, root]
        Wn[:, root] += 1 - Wn.sum(1)
        if np.abs(Wn - W).max() < 1e-3:
            continue
        if (Wn[:, root] > 0.999).all():
            Wn = np.zeros_like(W)
            Wn[:, root] = 1
        else:
            X, inv, tris = weld(p)
            first = np.zeros(len(X), int)
            first[inv] = np.arange(len(inv))
            Wn = smooth_geodesic(X, tris, Wn[first], TUBE_SMOOTH)[inv]
        p.info["_skin"] = _topk(Wn)


# Fan-shaped muscles from the pelvis along the whole femoral shaft: cross-section averages (along_muscle)
# moved their bulk with the femur, a bag hanging under the thigh in a split. Each point instead
# takes its place along its own fibre (fibre_weights) and blends its two bones linearly.
FAN = re.compile(r"\badductor (longus|brevis|magnus|minimus)$|\bpectineus$", re.I)


def fibre_weights(X: np.ndarray, a: int, b: int, seg_trees: dict, nseg: int, reach: float = 0.004):
    """Weights of a one-joint muscle between bones a and b by its fibres: t = dA / (dA + dB), with
    dA, dB the distances to the points attached to each bone (within `reach` of its closest
    approach), eased (smoothstep over t in 0.1..0.9: both ends held by their bone). With linear
    blending a straight fibre stays near the line between its posed ends. None when the muscle
    does not reach both bones (within 2 cm)."""
    if a not in seg_trees or b not in seg_trees:
        return None
    da, _ = seg_trees[a].query(X, workers=-1)
    db, _ = seg_trees[b].query(X, workers=-1)
    if da.min() > 0.02 or db.min() > 0.02:
        return None
    dA, _ = cKDTree(X[da < da.min() + reach]).query(X, workers=-1)
    dB, _ = cKDTree(X[db < db.min() + reach]).query(X, workers=-1)
    t = np.clip((dA / np.maximum(dA + dB, 1e-9) - 0.1) / 0.8, 0, 1)
    t = t * t * (3 - 2 * t)
    W = np.zeros((len(X), nseg))
    W[:, a], W[:, b] = 1 - t, t
    return W


# muscles that insert into a fascia, not onto a bone: the bone heat gave the tensor fasciae latae
# to the pelvis alone and it stayed vertical while the thigh went out to a split
VIA = [(re.compile(r"^(left|right) tensor fasciae latae$", re.I), "iliotibial tract")]


def insert_via(parts: list[Part], nseg: int, root: int, seg_trees: dict):
    """Such a muscle blends from the trunk at its origin (its end nearest the pelvis) to the weights
    of the fascia it inserts into, along its long axis (smoothstep), with linear blending."""
    for p in parts:
        for rx, via in VIA:
            if not rx.search(p.name) or "_skin" not in p.info or root not in seg_trees:
                continue
            side = p.name.split()[0].lower()
            tract = next((q for q in parts if q.name.lower() == f"{side} {via}" and "_skin" in q.info), None)
            if tract is None:
                continue
            X, inv, tris = weld(p)
            c = X.mean(0)
            ax = np.linalg.svd(X - c, full_matrices=False)[2][0]
            s_ = (X - c) @ ax
            dr, _ = seg_trees[root].query(X, workers=-1)
            if np.corrcoef(s_, dr)[0, 1] < 0:     # s grows away from the pelvis
                s_ = -s_
            t = np.clip(((s_ - s_.min()) / max(np.ptp(s_), 1e-6) - 0.1) / 0.8, 0, 1)
            t = t * t * (3 - 2 * t)
            Wt = _weights_matrix(tract.info["_skin"], nseg)
            _, j = cKDTree(tract.positions).query(X, workers=-1)
            W = t[:, None] * Wt[j]
            W[:, root] += 1 - t
            p.info["_skin"] = _topk(smooth_geodesic(X, tris, W, MUSCLE_SMOOTH)[inv])
            p.info["_lbs"] = True


# structures moved by the trunk alone, with no pose corrective either (posebake)
PELVIC_HANGING = re.compile(r"\btestis|testicular|scrot|epididym|spermatic|penis|penile|glans|"
                            r"cavernosum|spongiosum|deferens|pampiniform|cremaster|dartos|prepuce|"
                            r"external genitalia|genital branch|clitor|labi(um|a) (majus|minus|majora|minora)",
                            re.I)


MUSCLE_SMOOTH = 0.02   # m, along the surface
ALONG_BINS = 40


def _bone_trees(parts: list[Part], nseg: int) -> dict[int, cKDTree]:
    pts: dict[int, list] = {}
    for p in parts:
        s = rigmod.bone_segment(p)
        if s is not None:
            pts.setdefault(s, []).append(p.positions.astype(np.float64))
    return {s: cKDTree(np.vstack(v)) for s, v in pts.items()}


def _seg_depths(rig: dict) -> np.ndarray:
    segs = rig["segments"]
    d = np.zeros(len(segs), int)
    for i in range(len(segs)):
        k, j = 0, i
        while segs[j]["parent"] is not None:
            j = segs[j]["parent"]
            k += 1
        d[i] = k
    return d


def along_muscle(X: np.ndarray, tris: np.ndarray, W: np.ndarray, allow: np.ndarray | None,
                 seg_trees: dict, depth: np.ndarray, touch: float = 0.005, cord: frozenset = frozenset()) -> np.ndarray | None:
    """Weights made constant across the muscle: s = harmonic coordinate on the muscle surface,
    0 on the vertices touching the bones of its most proximal attachment, 1 on those of its most
    distal one; the weights become the mean weights of the vertices at the same s (40 bins, linear
    in between). None when the muscle does not attach to two levels of the hierarchy."""
    n = len(X)
    segs = [s for s in (np.nonzero(allow)[0] if allow is not None else np.nonzero(W.max(0) > 0.02)[0])
            if s in seg_trees]
    if len(segs) < 2 or n < 30:
        return None
    D = np.stack([seg_trees[s].query(X, workers=-1)[0] for s in segs], 1)
    near = D.argmin(1)
    tch = D.min(1) < touch
    # the two ends along the long axis count as touching their nearest bone within 2.5 cm (a
    # thin tendon, the sartorius on the tibia, can miss the touch test)
    c = X - X.mean(0)
    ax = np.linalg.svd(c[:: max(1, n // 4000)], full_matrices=False)[2][0]
    t = c @ ax
    for cap in (t <= np.quantile(t, 0.02), t >= np.quantile(t, 0.98)):
        tch |= cap & (D.min(1) < 0.025)
    touched = [i for i in range(len(segs)) if (tch & (near == i)).sum() >= 3]
    if len(touched) < 2:
        return None
    dp = np.array([depth[segs[i]] for i in touched])
    if dp.min() == dp.max():
        return None
    prox = tch & np.isin(near, [touched[i] for i in np.nonzero(dp == dp.min())[0]])
    dist = tch & np.isin(near, [touched[i] for i in np.nonzero(dp == dp.max())[0]])
    e = edges_of(tris)
    l = np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), 2e-4)
    A = sp.csr_matrix((1 / l, (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    fixed = prox | dist
    # pieces of the mesh with no attachment keep their weights
    nc, lab = csgraph.connected_components(A, directed=False)
    has0 = np.zeros(nc, bool); has0[lab[prox]] = True
    has1 = np.zeros(nc, bool); has1[lab[dist]] = True
    use = (has0 & has1)[lab]
    if use.sum() < 0.5 * n:
        return None
    sval = np.zeros(n)
    sval[dist] = 1.0
    free = use & ~fixed
    if free.any():
        Lff = L[free][:, free].tocsc()
        rhs = -L[free][:, fixed] @ sval[fixed]
        sval[free] = spla.spsolve(Lff + sp.identity(int(free.sum())) * 1e-12, rhs)
    sval = np.clip(sval, 0, 1)
    # vertex areas: a dense tendon end must not outweigh the belly
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
    va = np.zeros(n)
    for k in range(3):
        np.add.at(va, tris[:, k], ar)
    va = np.maximum(va, 1e-12) * use
    nb = ALONG_BINS
    pos = sval * (nb - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, nb - 2)
    f = pos - i0
    Wb = np.zeros((nb, W.shape[1]))
    wsum = np.zeros(nb)
    for idx, wt in ((i0, (1 - f) * va), (i0 + 1, f * va)):
        np.add.at(Wb, idx, W * wt[:, None])
        np.add.at(wsum, idx, wt)
    ok = wsum > 0
    if ok.sum() < 2:
        return None
    # empty bins: nearest filled bin
    kk = np.nonzero(ok)[0]
    fill = kk[np.abs(np.arange(nb)[:, None] - kk[None]).argmin(1)]
    Wb = Wb[fill] / wsum[fill][:, None]
    pseg = [segs[touched[i]] for i in np.nonzero(dp == dp.min())[0]]
    Wb = _cord_ramp(Wb, sval, prox & use, dist & use, pseg, cord)
    out = W.copy()
    out[use] = (1 - f[use, None]) * Wb[i0[use]] + f[use, None] * Wb[i0[use] + 1]
    return out
def _cord_ramp(Wb: np.ndarray, sval: np.ndarray, prox: np.ndarray, dist: np.ndarray, pseg: list[int],
               cord: frozenset) -> np.ndarray:
    """Between its attachments a two-joint muscle is a cord: the hand-over from its proximal bone
    to the middle one (which it does not attach to) runs from the end of the origin to where the
    hand-over at the next joint begins, linear in s. The bone-heat profile hands it
    over within a few centimetres of the origin instead, so the gracilis, which does not attach
    to the femur, kinked below the pubis in hip abduction instead of running straight."""
    nb = len(Wb)
    sb = np.arange(nb) / (nb - 1)
    if not prox.any() or not dist.any():
        return Wb
    wp = Wb[:, pseg].sum(1)
    s0 = float(np.quantile(sval[prox], 0.9))
    others = [k for k in np.nonzero(Wb.max(0) > 0.5)[0] if k not in pseg]
    if not others:
        return Wb
    # mid: the bone taking over from the proximal one; far: the one after it, if any
    half = int(np.argmax(wp < 0.5)) if (wp < 0.5).any() else nb - 1
    mid = max(others, key=lambda k: Wb[half, k])
    if mid not in cord:                             # only across the hip for now (the shoulder
        return Wb                                   # muscles are tuned with their own handling)
    far = [k for k in others if k != mid]
    if not far:                                     # one-joint muscles (glutei, short rotators,
        return Wb                                   # adductors) keep the bone-heat hand-over
    rise = np.nonzero(Wb[:, far].sum(1) > 0.05)[0]
    s1 = sb[rise[0]] if len(rise) else 1.0
    if s1 - s0 < 0.1:
        return Wb
    r = np.clip((s1 - sb) / (s1 - s0), 0.0, 1.0)
    out = Wb.copy()
    rest = np.maximum(1.0 - wp, 0.0)
    for k in pseg:                                  # proximal weights become the ramp
        out[:, k] = r * np.where(wp > 1e-9, Wb[:, k] / np.maximum(wp, 1e-9), 1.0 / len(pseg))
    # the remainder keeps the proportions of the other bones; the mid bone where there were none
    oth = np.where(rest[:, None] > 1e-6, Wb / np.maximum(rest, 1e-9)[:, None], 0.0)
    oth[:, pseg] = 0.0
    oth[rest <= 1e-6, mid] = 1.0
    out += (1.0 - r)[:, None] * oth
    return out / out.sum(1, keepdims=True)


SKIN_SMOOTH = 0.02
TUBE_SMOOTH = 0.03


TUBES = {"arterial", "venous", "nervous", "lymphatic"}
