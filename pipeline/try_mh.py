import sys
import time

import numpy as np

from debug_render import render
from makehuman import build_body, tri_faces
from read_human_atlas import read_atlas

OUT = "/tmp/claude-1000/s/856369419884/scratchpad/"
sex = sys.argv[1] if len(sys.argv) > 1 else "male"
_, parts = read_atlas("atlas.json" if sex == "male" else "atlas-female.json")
skin = next(p for p in parts if p.name == "Skin")
bones = [p for p in parts if p.system == "skeletal"]
muscles = [p for p in parts if p.system == "muscular"]
t = time.time()
body = build_body(sex, parts, skin)
print("fit", time.time() - t)
tris = tri_faces(body.faces)
bp = np.vstack([p.positions for p in bones])
bt = np.vstack([p.indices.reshape(-1, 3) + o for p, o in zip(bones, np.cumsum([0] + [len(p.positions) for p in bones])[:-1])])
for name, pos in []:
    for view in ("front", "left"):
        render([(pos, tris, (0.9, 0.7, 0.6))], view=view, out=f"{OUT}mh_{sex}_{name}_{view}.png", size=900, n=1500000)
#render([(body.extra["posed"], tris, (0.9, 0.7, 0.6)), (bp, bt, (1, 1, 0.8))], view="front", out=f"{OUT}mh_{sex}_bones.png", size=700, n=1500000)
#render([(skin.positions, skin.indices.reshape(-1, 3), (0.6, 0.8, 0.9))], view="front", out=f"{OUT}bp_{sex}_skin.png", size=900, n=1500000)
np.savez(f"{OUT}body_{sex}.npz", pos=body.pos, posed=body.extra["posed"], morph=body.morph, tris=tris)
