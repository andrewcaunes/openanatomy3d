"""Reader for the encoded BodyParts3D / HRA atlases of the `human-atlas` project.

Format (see human-atlas scripts/encode-models.mjs): a JSON manifest with parts; each part's
vertex positions are uint16x4 normalised to the part bounds (cube of side = max extent),
normals int8x4, indices uint32, all meshopt-encoded inside gzipped chunks.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import meshoptimizer as mo
import numpy as np

from common import SOURCES, Part

DIR = SOURCES / "human-atlas" / "public" / "models"


def _concepts(items: list[tuple[int, str]], name: str) -> list[str]:
    own = {name.lower(), re.sub(r"\b(left|right) ", "", name.lower())}
    out = []
    for _, c in sorted(items):
        if c.lower() not in own and c not in out and not re.search(r"\b(left|right)\b", c, re.I):
            out.append(c)
    return out[:3]


def read_atlas(name: str) -> tuple[dict, list[Part]]:
    manifest = json.loads((DIR / name).read_text())
    chunks = [gzip.decompress((DIR / Path(c["url"]).name).read_bytes()) for c in manifest["chunks"]]
    # "part of" groupings, most specific first; skip huge generic classes ("anatomical entity")
    concept_of: dict[str, list[tuple[int, str]]] = {}
    for c in manifest.get("concepts", []):
        if len(c["elements"]) > 150:
            continue
        for e in c["elements"]:
            concept_of.setdefault(e, []).append((len(c["elements"]), c["name"]))
    parts: list[Part] = []
    for p in manifest["parts"]:
        buf = chunks[p["chunk"]]
        n, m = p["vertexCount"], p["indexCount"]

        def seg(off: int, size: int) -> bytes:
            return buf[off : off + size]

        q = np.frombuffer(
            mo.decode_vertex_buffer(n, 8, seg(p["positions"], p["positionsBytes"])).tobytes(), dtype=np.uint16
        ).reshape(n, 4)
        nn = np.frombuffer(
            mo.decode_vertex_buffer(n, 4, seg(p["normals"], p["normalsBytes"])).tobytes(), dtype=np.int8
        ).reshape(n, 4)
        idx = np.frombuffer(
            mo.decode_index_buffer(m, 4, seg(p["indices"], p["indicesBytes"])).tobytes(), dtype=np.uint32
        ).copy()
        lo, hi = np.array(p["bounds"][0]), np.array(p["bounds"][1])
        scale = (max(hi - lo) or 1.0) / 65535.0
        pos = (lo + q[:, :3].astype(np.float64) * scale).astype(np.float32)
        nrm = nn[:, :3].astype(np.float32) / 127.0
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        parts.append(
            Part(
                id=p["id"],
                name=p["name"],
                system=p["system"],
                positions=pos,
                normals=nrm,
                indices=idx,
                info={"fma": p.get("conceptId"), "concepts": _concepts(concept_of.get(p["id"], []), p["name"])},
            )
        )
    return manifest, parts


if __name__ == "__main__":
    import time

    t = time.time()
    man, parts = read_atlas("atlas.json")
    print(len(parts), "parts in", round(time.time() - t, 2), "s")
    allp = np.concatenate([p.positions for p in parts])
    print("bounds", allp.min(0), allp.max(0))
    print(sum(len(p.indices) for p in parts) // 3, "triangles", sum(len(p.positions) for p in parts), "vertices")
