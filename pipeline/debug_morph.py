"""Dev helper: run the hypertrophy step on a model and print per-system morph statistics."""
import sys

import numpy as np

import hypertrophy
from build import MODELS

model = sys.argv[1] if len(sys.argv) > 1 else "male"
parts, _ = MODELS[model]["loader"]()
hypertrophy.compute(parts)
for p in parts:
    if p.delta is None or p.system not in ("integumentary",) and not (len(sys.argv) > 2 and sys.argv[2] in p.name.lower()):
        continue
    d = np.linalg.norm(p.delta, axis=1)
    dn = p.delta_normals
    print(
        f"{p.system:14s} {p.name[:40]:40s} n={len(d):6d} nan={int(np.isnan(p.delta).sum())} "
        f"|d| mean={np.nanmean(d)*100:.2f}cm max={np.nanmax(d)*100:.2f}cm "
        f"dn_nan={int(np.isnan(dn).sum())} dn_len_min={np.nanmin(np.linalg.norm(dn,axis=1)):.2f} "
        f"dot(n,dn)<0: {(np.einsum('ij,ij->i', p.normals, dn) < 0).mean()*100:.1f}%"
    )
