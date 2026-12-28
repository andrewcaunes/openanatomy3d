"""Pose realism audit: skins every part over a grid of angles of every degree of freedom and reports
the soft tissue that misbehaves, per pose:
  - lift: how much farther a vertex gets from the (posed) skeleton than it was at rest -- tissue
    ballooning away from the body (a muscle swinging around a joint it only partly follows);
  - gaps: extra length of mesh edges against rest, in mm (a weight discontinuity tears the mesh).
Usage: python posecheck.py rigged.pkl [joint ...]   (rigged.pkl = (parts, rig) after build.rigged)
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

import skinning
from skinning import edges_of, weld

import os
MODE = os.environ.get("SKIN", "dq")
SOFT = {"muscular", "connective", "fascia", "arterial", "venous", "nervous", "lymphatic", "integumentary"}


def prepare(parts, rig):
    bones = [p for p in parts if p.system == "skeletal" and "_skin" in p.info]
    bx = np.vstack([p.positions[::3] for p in bones]).astype(np.float64)
    bs = np.vstack([p.info["_skin"][::3] for p in bones])
    soft = []
    rest_tree = cKDTree(bx)
    for k, p in enumerate(parts):
        if p.system not in SOFT or "_skin" not in p.info or len(p.positions) < 4:
            continue
        x, inv, tris = weld(p)
        first = np.unique(inv, return_index=True)[1]
        e = edges_of(tris)
        if len(e) == 0:
            continue
        d0 = rest_tree.query(x, workers=-1)[0]
        sk = p.info["_skin"][first]
        soft.append(dict(k=k, x=x, skin=sk, e=e, d0=d0, cor=(p.info["_cor"][first] if "_cor" in p.info else np.zeros_like(x)),
                         l0=np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) + 1e-9))
    return dict(bx=bx, bs=bs, soft=soft)


def evaluate(parts, rig, prep, pose):
    Rm, T = skinning.segment_transforms(rig, pose)
    Rb, tb = skinning.vertex_transforms(prep["bs"], Rm, T)
    tree = cKDTree(skinning.apply(Rb, tb, prep["bx"]))
    out = []
    for s in prep["soft"]:
        Rv, tv = skinning.vertex_transforms(s["skin"], Rm, T, s["cor"] if MODE == "cor" else None, s["x"])
        y = skinning.apply(Rv, tv, s["x"])
        moved = np.linalg.norm(y - s["x"], axis=1).max()
        if moved < 1e-4:
            continue
        lift = tree.query(y, workers=-1)[0] - s["d0"]
        r = (np.linalg.norm(y[s["e"][:, 0]] - y[s["e"][:, 1]], axis=1) - s["l0"]) * 1000   # extra length, mm
        out.append((parts[s["k"]].name, parts[s["k"]].system, float(np.percentile(lift, 99)), float(lift.max()),
                    float(np.percentile(r, 99.9)), float(r.max())))
    return out


def grid(rig, joints=None):
    for j in rig["joints"]:
        if joints and not any(j["id"].startswith(q) for q in joints):
            continue
        if j["id"].endswith(".R"):
            continue                      # mirror of .L
        for d in j["dofs"]:
            for a in np.linspace(d["min"], d["max"], 7):
                if abs(a) > 1:
                    yield j["id"], d["id"], float(round(a))


def main():
    parts, rig = pickle.load(open(sys.argv[1], "rb"))
    joints = sys.argv[2:] or None
    prep = prepare(parts, rig)
    for jid, did, a in grid(rig, joints):
        res = evaluate(parts, rig, prep, {f"{jid}/{did}": a})
        lift = sorted(res, key=lambda r: -r[2])[:3]
        tear = sorted([r for r in res if r[5] > 4.0], key=lambda r: -r[5])
        print(f"{jid}/{did} {a:+5.0f}: lift " + ", ".join(f"{n[:28]} {l99*100:.1f}" for n, _, l99, *_ in lift) +
              f" | gaps>4mm: {len(tear)} " + ", ".join(f"{n[:24]} {mx:.0f}" for n, _, _, _, _, mx in tear[:3]))


if __name__ == "__main__":
    main()
