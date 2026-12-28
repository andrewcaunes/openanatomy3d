# Model file format

Written by `pipeline/build.py`, read by `src/viewer/AnatomyModel.ts` + `decode.worker.ts`.

```
public/models/
  index.json                 list of models: id, title, icon, kind, triangles, bytes, muscularity
  <model>/manifest.json      everything except geometry (below)
  <model>/info.json          per-structure texts (Latin name, summary, key points, "part of"), lazy-loaded
  <model>/<system>.bin.gz    geometry of one system
  <model>/<system>.jpg       optional texture of one system (currently the human skin)
```

## manifest.json

```jsonc
{
  "id": "male", "title": "Human male", "kind": "human",
  "units": "m", "up": [0, 1, 0],
  "front": [0, 0, 1],                    // facing direction (+Y is always up, units are metres)
  "quant": { "lo": [x, y, z], "extent": 2.04 },   // position = lo + q * extent / 65535
  "bounds": [[...], [...]],
  "muscularity": true,                   // has the bodybuilder morph
  "systems": [{
    "id": "muscular", "label": "Muscles", "color": "#b3473d", "file": "muscular.bin.gz",
    "parts": [first, end],               // global structure indices in this file
    "visible": true,                     // visible when the model opens
    "vertexCount": 677942, "indexCount": 2712345,
    "streams": { "pos": [offset, bytes], "nrm": [...], "dlt": [...], "dnm": [...],
                 "dln": [...], "uv": [...], "skn": [...], "cor": [...], "cix": [...],
                 "idx": [...] },   // all but pos/nrm/idx optional
    "deltaScale": 0.031,                 // metres represented by int8 127 in "dlt"
    "deltaScaleNeg": 0.012,              // optional: same for "dln"
    "corScale": 0.21,                    // optional: metres represented by int16 32767 in "cor"
    "texture": "integumentary.jpg"       // optional: JPEG next to the manifest, sampled with "uv"
  }],
  "parts": [{ "id": "FJ1512", "name": "Short head of right biceps brachii", "sys": "muscular",
              "group": "Short head of biceps brachii", "side": "right", "region": "upper-limb",
              "c": [x, y, z], "r": 0.12, "color": "#b04a3f", "fma": "FMA37684", "src": 0,
              "a": 30 }],                // optional default opacity 0..255 (e.g. cornea)
  "sources": [{ "name": "...", "url": "...", "license": "CC BY 4.0" }]
}
```

## <system>.bin.gz

A gzip file. Once decompressed it holds meshoptimizer-encoded streams at the offsets given in
`streams` (each 4-byte aligned):

| stream | per vertex | meaning |
|---|---|---|
| `pos` | uint16 × 4 | x, y, z quantised to `quant`; **w = global structure index** |
| `nrm` | int8 × 4 | normal (normalised), w unused |
| `dlt` | int8 × 4 | optional: bodybuilder displacement at muscularity 1, × `deltaScale` |
| `dnm` | int8 × 4 | optional: normal of the displaced surface |
| `dln` | int8 × 4 | optional: displacement at muscularity −1, × `deltaScaleNeg` (without it, negative values use `−dlt`) |
| `uv` | uint16 × 2 | optional: texture coordinates normalised to 0..65534; (65535, 65535) = untextured vertex |
| `skn` | uint8 × 8 | optional (rigged models): 4 segment indices, then their 4 weights (0–255, summing to 255) |
| `cor` | int16 × 4 | optional: centre of rotation of the vertex minus its rest position, × `corScale` (normalised ÷32767); w unused |
| `cix` | uint32 | optional: index of the vertex's pose-corrective record in `corr.bin.gz` (0 = none) |
| `fib` | int8 × 4 | muscles (pipeline/tendons.py): rest-space fibre direction xyz (×127, rotated by the skinning in the shader) + tendon/aponeurosis weight w (0..127 → pale glossy tendon) |
| `idx` | uint32 | triangle list (meshopt index codec), indices local to this file |

Decode with `MeshoptDecoder.decodeVertexBuffer(target, vertexCount, stride, bytes)` (stride 8 for
`pos`, `skn` and `cor`, 4 for the others, including `uv`) and `decodeIndexBuffer(target, indexCount, 4, bytes)`.

The morph is linear on each side of 0: `position += dlt·deltaScale·m` for m ≥ 0 and
`position += dln·deltaScaleNeg·(−m)` for m < 0. Int8 streams are read as normalised (÷127).

Posing (after the morph and the pose correctives) is centre-of-rotation skinning (Le & Hodgins
2016): with the segments' rigid transforms Tᵢ (dual quaternions) and the vertex's centre
c = rest position + cor·corScale, `position = R·(p − c) + Σ wᵢ·Tᵢ(c)`, where R is the normalised
blend of the sign-aligned segment rotations. Without `cor` the viewer falls back to dual-quaternion
skinning. `pipeline/skinning.py` is the Python twin.
