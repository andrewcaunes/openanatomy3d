"""Shoulder complex kinematics: how the clavicle and the scapula follow the arm.

The scapula is not hinged anywhere: it glides on the back of the thorax, hanging from the
clavicle at the acromioclavicular (AC) joint, the clavicle pivoting on the sternum at the
sternoclavicular (SC) joint. Modelled the standard way (cf. the scapulothoracic models of van
der Helm 1994, Seth et al. 2016):

  * the scapula's orientation relative to the thorax follows the arm, from published 3D
    scapular kinematics (Ludewig et al. 2009, McClure et al. 2001, Inman's 2:1 rhythm): upward
    rotation, posterior tilt and internal rotation as functions of the humerothoracic elevation
    and its plane (abduction, flexion, extension, cross-body);
  * the clavicle rotates about the SC joint (elevation, protraction; posterior axial rotation
    from the same data), and carries the scapula at the AC joint;
  * the clavicle's elevation and protraction are solved so the scapula's medial border (the
    trigonum spinae and the inferior angle) keeps gliding on the thorax: a thoracic ellipsoid
    fitted to the ribs, at the rest distance (serratus anterior / subscapularis in between).

The result is tabulated on an (elevation, plane) grid and interpolated in the viewer, so both
sides of the twin (src/viewer/pose.ts, skinning.py) only do lookups.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

THETA = np.arange(0, 181, 10.0)          # humerothoracic elevation (deg)
PHI = np.arange(-180, 181, 15.0)         # plane of elevation (deg): 0 abduction, 90 flexion, -90 extension

# rhythm per degree of elevation, by plane (piecewise linear in the plane angle):
#   plane:        cross-body(behind) extension abduction  45    flexion  135   cross-body
_PN = np.array([-180, -90, 0, 45, 90, 135, 180.0])
_UR = np.array([0.55, -0.12, 1.0, 1.0, 0.95, 0.8, 0.55])     # x upward-rotation curve
_PT = np.array([0.05, -0.25, 0.12, 0.13, 0.15, 0.10, 0.05])  # posterior tilt (deg / deg)
_IR = np.array([0.30, -0.15, -0.08, 0.0, 0.07, 0.20, 0.30])  # internal rotation (deg / deg)
_CE = np.array([0.08, -0.05, 0.10, 0.10, 0.09, 0.09, 0.08])  # clavicle elevation (deg / deg)
_CP = np.array([0.20, -0.05, -0.13, -0.10, -0.06, 0.08, 0.20])  # clavicle protraction (- retraction)


def _plane(tab: np.ndarray, phi: float) -> float:
    return float(np.interp(phi, _PN, tab))


def clavicle_prior(theta: float, phi: float) -> tuple[float, float]:
    """Published clavicle elevation and protraction (degrees, relative to rest)."""
    s = float(np.clip((theta - 120) / 60, 0, 1))
    s = s * s * (3 - 2 * s)
    mix = lambda tab: (1 - s) * _plane(tab, phi) + s * 0.5 * (tab[2] + tab[4])
    return theta * mix(_CE), theta * mix(_CP)


def rhythm(theta: float, phi: float) -> tuple[float, float, float, float]:
    """(upward rotation, posterior tilt, internal rotation, clavicle posterior axial rotation)
    of the scapula / clavicle relative to rest, degrees, for an arm at humerothoracic elevation
    theta in plane phi. Near full elevation the plane loses meaning (the arm points up either
    way): the coefficients converge to the overhead values."""
    ur_curve = 0.1 * min(theta, 30) + 0.38 * max(theta - 30, 0)   # setting phase, then ~2:1
    s = float(np.clip((theta - 120) / 60, 0, 1))
    s = s * s * (3 - 2 * s)
    mix = lambda tab: (1 - s) * _plane(tab, phi) + s * 0.5 * (tab[2] + tab[4])
    ur = ur_curve * mix(_UR)
    pt = theta * mix(_PT)
    ir = theta * mix(_IR)
    cax = 0.2 * max(ur, 0.0)
    return ur, pt, ir, cax


# ------------------------------------------------------------------------------------------
# anatomy: landmarks and thorax
# ------------------------------------------------------------------------------------------

def landmarks(scap: np.ndarray, clav: np.ndarray, sx: float) -> dict[str, np.ndarray]:
    """ISB scapular landmarks and the clavicle's joint ends (x lateral for the left side; sx
    flips it for the right)."""
    lat = lambda p: p[..., 0] * sx
    AI = scap[np.argmin(scap[:, 1])]                                   # angulus inferior
    top = scap[:, 1].max()
    acr = scap[scap[:, 1] > top - 0.03]
    AA = acr[np.argmax(lat(acr) - acr[:, 2])]                         # acromial angle
    # medial border: the most medial points by height; trigonum spinae where the spine of the
    # scapula reaches it (the most posterior point of the upper medial border)
    ys = np.linspace(AI[1] + 0.01, top - 0.01, 40)
    border = []
    for y in ys:
        band = scap[np.abs(scap[:, 1] - y) < 0.004]
        if len(band):
            border.append(band[np.argmin(lat(band))])
    border = np.array(border)
    upper = border[border[:, 1] > AI[1] + 0.55 * (top - AI[1])]
    TS = upper[np.argmin(upper[:, 2])]
    SC = clav[np.argmin(lat(clav))]
    AC = clav[np.argmax(lat(clav))]
    return {"AI": AI, "AA": AA, "TS": TS, "SC": SC, "AC": AC, "border": border}


def thorax_ellipsoid(ribs: np.ndarray, y_lo: float, y_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned ellipsoid (centre, radii) fitted to the outer surface of the rib cage
    between two heights (where the scapula glides)."""
    pts = ribs[(ribs[:, 1] > y_lo) & (ribs[:, 1] < y_hi)]
    c0 = pts.mean(0)
    # outer shell: farthest point per direction bin in each horizontal slice
    ang = np.arctan2(pts[:, 2] - c0[2], pts[:, 0] - c0[0])
    rad = np.hypot(pts[:, 2] - c0[2], pts[:, 0] - c0[0])
    yb = np.floor((pts[:, 1] - y_lo) / 0.01).astype(int)
    ab = np.floor((ang + np.pi) / (2 * np.pi) * 72).astype(int)
    key = yb * 100 + ab
    order = np.lexsort((-rad, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    shell = pts[order[first]]

    def res(q):
        c, r = q[:3], q[3:]
        # geometric (metric) residual: radial distance to the surface along the centre ray
        k = np.linalg.norm((shell - c) / r, axis=1)
        return np.linalg.norm(shell - c, axis=1) * (1 - 1 / k)

    ext = shell.max(0) - shell.min(0)
    q0 = np.r_[c0, ext[0] / 2, 0.2, ext[2] / 2]
    lo = np.r_[c0 - [0.03, 0.15, 0.05], 0.05, 0.12, 0.05]
    hi = np.r_[c0 + [0.03, 0.15, 0.05], 0.25, 0.35, 0.25]
    q = least_squares(res, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), loss="soft_l1", f_scale=0.01).x
    return q[:3], q[3:]


def ell(x: np.ndarray, c: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.linalg.norm((x - c) / r, axis=-1)


# ------------------------------------------------------------------------------------------
# the table
# ------------------------------------------------------------------------------------------

def _axes(L: dict, sx: float) -> dict[str, np.ndarray]:
    """Rotation axes with signs fixed by their anatomical effect (valid for either side)."""
    unit = lambda v: v / np.linalg.norm(v)
    TS, AA, AI = L["TS"], L["AA"], L["AI"]
    Z = unit(AA - TS)                         # along the spine, lateral
    X = unit(np.cross(AI - TS, Z))            # scapular plane normal
    if X[2] < 0:
        X = -X                                # anterior
    Y = unit(np.cross(Z, X))
    if Y[1] < 0:
        Y = -Y
    lat_dir = np.array([sx, 0, 0.0])

    def oriented(axis, point, piv, want):
        """axis sign such that a small positive rotation moves `point` along `want`."""
        d = Rotation.from_rotvec(axis * 0.05).apply(point - piv) - (point - piv)
        return axis if d @ want > 0 else -axis

    ac = L["AC"]
    up_rot = oriented(X, AI, ac, lat_dir)                     # upward rotation: AI goes lateral
    post_tilt = oriented(Z, AI, ac, np.array([0, 0, 1.0]))    # posterior tilt: AI goes anterior
    int_rot = oriented(Y, AA, TS, np.array([0, 0, 1.0]))      # internal rotation: lateral end forward
    sc = L["SC"]
    cl = unit(ac - sc)
    c_elev = oriented(np.array([0, 0, 1.0]), ac, sc, np.array([0, 1.0, 0]))
    c_prot = oriented(np.array([0, 1.0, 0]), ac, sc, np.array([0, 0, 1.0]))
    # posterior axial rotation of the clavicle: its anterior (superior) surface turns up/back
    c_ax = oriented(cl, sc + np.array([0, 0, 0.01]), sc, np.array([0, 1.0, 0]))
    return {"ur": up_rot, "pt": post_tilt, "ir": int_rot, "elev": c_elev, "prot": c_prot, "cax": c_ax}


RIB_ALLOW = 0.002   # m the scapula may dip below the bare rib surface (ridged; it glides on muscle)
PRIOR_SD = np.array([5.0, 5.0, 2.5, 4.0, 5.0])   # deg: clavicle elev, prot; scapula UR, PT, IR


def scapula_rotation(ax: dict, ur: float, pt: float, ir: float) -> Rotation:
    """ISB order (internal rotation, then upward rotation, then tilt), about rest axes."""
    d = np.radians
    return (Rotation.from_rotvec(ax["ir"] * d(ir)) * Rotation.from_rotvec(ax["ur"] * d(ur)) *
            Rotation.from_rotvec(ax["pt"] * d(pt)))


def clavicle_rotation(ax: dict, elev: float, prot: float, cax: float) -> Rotation:
    d = np.radians
    return (Rotation.from_rotvec(ax["prot"] * d(prot)) * Rotation.from_rotvec(ax["elev"] * d(elev)) *
            Rotation.from_rotvec(ax["cax"] * d(cax)))


def solve(L: dict, ec: np.ndarray, er: np.ndarray, sx: float, theta=THETA, phi=PHI,
          verbose=False, ribs: tuple | None = None, scap: np.ndarray | None = None) -> dict:
    """For every grid cell: clavicle rotation about SC and scapula rotation (world) keeping the
    medial border on the thorax. Returns quaternions (x, y, z, w) of the clavicle's rotation and
    of the scapula's rotation relative to the clavicle (about the AC joint)."""
    ax = _axes(L, sx)
    SC, AC, TS, AI = L["SC"], L["AC"], L["TS"], L["AI"]
    e0 = ell(np.stack([TS, AI]), ec, er)
    # the costal surface of the scapula must not sink into the ribs (beyond RIB_ALLOW)
    if ribs is not None and scap is not None:
        from scipy.spatial import cKDTree
        rx, rn = ribs
        tree = cKDTree(rx)

        def rib_dist(x):
            d, j = tree.query(x)
            return d * np.sign(((x - rx[j]) * rn[j]).sum(1) + 1e-12)
        d_all = rib_dist(scap)
        near = scap[d_all < 0.015]
        near = near[np.random.default_rng(0).permutation(len(near))[:300]]
        d0 = np.minimum(rib_dist(near), 0.0) - RIB_ALLOW
    else:
        near = None
    qc = np.zeros((len(theta), len(phi), 4))
    qs = np.zeros((len(theta), len(phi), 4))
    info = np.zeros((len(theta), len(phi), 3))
    sol = np.zeros((len(theta), len(phi), 5))
    RSCALE = float(np.mean(er))
    for ip, ph in enumerate(phi):
        x0 = np.zeros(5)
        for it, th in enumerate(theta):
            ur, pt, ir, cax = rhythm(th, ph)
            ce, cp = clavicle_prior(th, ph)
            prior = np.array([ce, cp, ur, pt, ir])

            # unknowns: clavicle elevation, protraction; scapula upward rotation, tilt, internal
            # rotation. Contact of the medial border with the thorax is the strong term (per
            # mm); the published angles are soft priors (per a few degrees).
            def res(x):
                Rc = clavicle_rotation(ax, x[0], x[1], cax)
                Rs = scapula_rotation(ax, x[2], x[3], x[4])
                ac1 = Rc.apply(AC - SC) + SC
                pts = Rs.apply(np.stack([TS, AI]) - AC) + ac1
                r = [(ell(pts, ec, er) - e0) * RSCALE * 1000, (x - prior) / PRIOR_SD]
                if near is not None:
                    r.append(np.maximum(d0 - rib_dist(Rs.apply(near - AC) + ac1), 0) * 1000)
                return np.r_[tuple(r)]

            x = least_squares(res, prior).x
            x0 = x
            Rc = clavicle_rotation(ax, x[0], x[1], cax)
            Rs = scapula_rotation(ax, x[2], x[3], x[4])
            ql = (Rc.inv() * Rs).as_quat()
            qcq = Rc.as_quat()
            qc[it, ip] = qcq if qcq[3] >= 0 else -qcq
            qs[it, ip] = ql if ql[3] >= 0 else -ql
            info[it, ip] = (x[0], x[1], float(np.abs(res(x)[:2]).max() / 1000))
            sol[it, ip] = x
    if verbose:
        for ph in (0, 90, -90, 180):
            ip = int(np.argmin(np.abs(phi - ph)))
            for th in (60, 120, 180):
                it = int(np.argmin(np.abs(theta - th)))
                ur, pt, ir, cax = rhythm(theta[it], phi[ip])
                x = sol[it, ip]
                if near is not None:
                    Rc_ = clavicle_rotation(ax, x[0], x[1], rhythm(theta[it], phi[ip])[3])
                    Rs_ = scapula_rotation(ax, x[2], x[3], x[4])
                    pen = (d0 + RIB_ALLOW - rib_dist(Rs_.apply(near - AC) + Rc_.apply(AC - SC) + SC)).max() * 1000
                    print(f"      closest approach to ribs vs rest: {pen:.1f} mm")
                print(f"    plane {ph:4.0f} elev {th:3.0f}: scapula UR {x[2]:5.1f} ({ur:5.1f}) PT {x[3]:5.1f} ({pt:5.1f}) "
                      f"IR {x[4]:5.1f} ({ir:5.1f})  clavicle elev {x[0]:5.1f} prot {x[1]:5.1f}  "
                      f"off thorax {info[it, ip, 2]:.1f} mm")
    return {"qc": qc, "qs": qs, "info": info, "sol": sol}


def table_for(scap: np.ndarray, clav: np.ndarray, ribs: np.ndarray, sx: float, verbose=False,
              rib_normals: np.ndarray | None = None) -> dict:
    L = landmarks(scap, clav, sx)
    ec, er = thorax_ellipsoid(ribs, L["AI"][1] - 0.08, L["TS"][1] + 0.06)
    if verbose:
        print(f"    thorax ellipsoid centre {np.round(ec, 3)} radii {np.round(er, 3)}; "
              f"TS {np.round(L['TS'], 3)} AI {np.round(L['AI'], 3)} AA {np.round(L['AA'], 3)}")
    out = solve(L, ec, er, sx, verbose=verbose, scap=scap,
                ribs=None if rib_normals is None else (ribs, rib_normals))
    out["L"] = L
    out["ellipsoid"] = (ec, er)
    return out


RIB_RE = re.compile(r"\brib\b|sternum|manubrium|thoracic vertebra|costal cartilage", re.I)
