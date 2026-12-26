# Architecture: why it is fast

Z-Anatomy runs as a Unity app or inside Blender: each of its thousands of structures is a separate
object with its own draw call and material, and everything is loaded up front. This project makes
the opposite choices at every layer.

## 1. Offline asset pipeline (Python)

All heavy work happens once, at build time, never in the browser:

| Step | What | Why |
|---|---|---|
| Read sources | BodyParts3D (via Human Atlas) and Vet Atlas GLBs, decoded with meshoptimizer | Reuse the best open, already-simplified meshes |
| Head muscles | `zanatomy.py` imports Z-Anatomy's head and neck muscles | BodyParts3D lacks them (masseter, temporalis, facial muscles...) |
| Skin | `makehuman.py` fits a MakeHuman body around the anatomy | BodyParts3D's own skin is a coarse, crumpled scan |
| Bodybuilder morph | `hypertrophy.py` computes a per-vertex displacement and morphed normal | The slider then costs one shader uniform, with no CPU work at runtime |
| Vertex cache + fetch reorder | meshoptimizer | Faster GPU vertex processing, better compression |
| Quantisation | positions → uint16 (≈ 40 µm steps), normals and morph → int8 | 3–4× less memory and bandwidth than float32 |
| Compression | meshopt codecs + gzip | ≈ 7 bytes per triangle on the wire; decodes at GB/s |

One file per (model, system): the browser downloads only the systems that are visible.
For example, the skin isn't downloaded until you turn it on.

Slow, deterministic stages (the skin fit, the Z-Anatomy import) go through `common.cached`: the
result is pickled to `.cache/build/<name>-<hash>.pkl`, keyed on the modification time and size of
the stage's code and input files, so a rebuild only redoes what changed.

### MakeHuman skin layer

The anatomy is never deformed to fit the skin; the skin is fitted around the untouched
BodyParts3D anatomy. `makehuman.py` loads the MakeHuman base mesh (CC0) with macro targets for sex
and build, poses it with the MakeHuman skeleton (linear blend skinning) so the limbs follow the
BodyParts3D bones, then runs a Laplacian-regularised non-rigid ICP onto the BodyParts3D outer
skin. The muscularity morph of the skin is MakeHuman's own muscle/weight target carried through the
same skinning, and one Catmull-Clark subdivision is applied to positions and morphs alike. The mesh
keeps MakeHuman's UVs and skin texture (shipped as `integumentary.jpg`).

### Z-Anatomy head muscles

Z-Anatomy's meshes also derive from BodyParts3D, so they nearly line up with our skeleton. They are
exported once from the Z-Anatomy Blender file (`zanatomy_export.py`), then a similarity transform
(rotation, translation, uniform scale) is fitted by ICP on the skull bones. Each muscle is oriented
away from the nearest bone and lifted off it (`lift_off_bone`: vertices too close to or inside the
outermost bone surface are pushed out radially from the skull centre), so no bone shows through
thin muscle sheets.

## 2. Loading (browser)

- `fetch` + gzip `DecompressionStream` + meshopt WASM decode all run in a **pool of web workers**,
  so the UI thread never stalls. Decoded buffers are *transferred* (zero-copy) back.
- Buffers are uploaded to the GPU, then the CPU copy is **released** (`onUpload` drops the array):
  the 2.3M-triangle male model takes ~60 MB of GPU memory and almost no JS heap.
- Systems arrive in priority order (muscles and skeleton first) and appear as they decode.

## 3. Rendering: one draw call per system

Instead of 2,300 meshes, each system is **one merged mesh**. Every vertex stores its structure id
(in `position.w`), and the vertex shader looks the structure's state up in two tiny textures:

- `uState` (RGBA8): colour and opacity (hidden / ghost / opaque)
- `uCenters` (RGBA32F): structure centre (for explode) and selected flag

So hiding, ghosting, selecting, recolouring or exploding any number of structures is a **~10 KB
texture upload**: no geometry is rebuilt and no new draw calls appear. Hidden vertices are
collapsed outside the clip volume in the vertex shader (zero fragment cost). X-ray "ghosts" are a
second, transparent pass of the same geometry, drawn only for systems that have ghosts.

Other choices:
- **Render on demand**: a frame is drawn only when the camera or the state changes. An idle tab
  costs ~0 % GPU, which matters on laptops.
- **GPU picking**: clicking renders structure ids into a 1×1 render target under the cursor.
  Exact, constant cost, with no CPU raycasting or BVH memory.
- **Cross-section**: one clip plane in the fragment shader; back faces are shaded as the cut surface.
- **Bodybuilder morph**: `position += delta * muscularity` and the normal is blended toward the
  precomputed morphed normal, all in the vertex shader. Systems with a separate skinny shape
  (the MakeHuman skin) use a second displacement (`dln`) for negative values.
- **Tissue shaders**: one GLSL shader family (`materials.ts`), specialised per system by a `MAT`
  define (muscle, bone, skin, vessel, nerve, organ, connective, fur, generic): striated muscle with
  pale glossy tendon ends, ivory bone, glossy vessels and organs, textured skin with soft
  subsurface light, fur for animals. The branch is resolved at compile time, so it costs nothing
  per fragment.

## 4. Why these technologies

- **Three.js + WebGL2** rather than a game engine (Unity/Godot web exports are 10–30 MB of runtime
  before any content). Three.js adds ~150 KB gzip, and we use raw GLSL shaders.
- **No UI framework** (no React): the UI is a few hundred lines of DOM code, the bundle is ~170 KB
  gzip, and nothing runs per frame outside the render.
- **Static hosting**: no server and no database. A CDN serves pre-compressed files, so it's free and
  scales to any number of users.
- **WebGPU** could come later (Three.js supports it), but WebGL2 runs everywhere and the merged-mesh
  design is not draw-call bound, so WebGPU would bring little here.

## 5. The bodybuilder morph (pipeline/hypertrophy.py)

1. **Own growth** of each muscle along its normals: `factor × mean thickness × belly profile`,
   zero on the face that touches bone (origins and insertions stay put) and tapering toward the
   tendons. The mean thickness is `2·volume/area`. Factors favour the "show" muscles (delts, traps,
   arms, lats, quads, calves) and keep the waist tight.
2. **Layering**: muscles are processed deep → superficial, and each is carried by the swelling of
   the tissue underneath, so superficial muscles ride on deep ones instead of intersecting them.
3. **Skin** moves along a smoothed outward normal by a smoothed height (so it can't fold), stays
   above the grown muscles (a collision pass treated as an obstacle problem), and is pulled toward
   them to simulate low body fat. BodyParts3D's skin is a thick shell (outer + inner surface); the
   inner one copies the outer's motion.
4. Interactions are limited to compatible **body segments** (nearest bones that touch), so a
   hanging forearm doesn't push the thigh skin.
5. Vessels, nerves and fascia near muscles follow them.

Everything is linear in the slider value, so values > 1 extrapolate and < 0 give a skinny build.
