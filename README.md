# Anatomy 3D

A fast, free 3D anatomy explorer in the browser.

- **Human male & female**: about 2,300 selectable structures each (bones, muscles, vessels, nerves, organs, skin), from BodyParts3D 4.0 and the Human Reference Atlas.
- **Bodybuilder morph**: one slider takes the body from *Skinny* to *Mr. Olympia*. Muscles grow procedurally on the GPU, the skin follows, and subcutaneous fat shrinks.
- **Animals**: cat, dog, horse and cow (skeleton, muscles, organs, skin).
- **Explore**: toggle or x-ray whole systems, click any structure to read about it, peel layers away (Alt+click), isolate, explode, cut cross-sections, search, and share the view through the URL.

It's built for speed. A model opens in a second or two, idles at ~0 % GPU, and stays smooth with 2.6M triangles on screen. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how that works.

## Quick start (local development)

Requirements: Node.js ≥ 20 and Python ≥ 3.11 (with [uv](https://docs.astral.sh/uv/), or plain pip).

```bash
# 1. JavaScript dependencies
npm install

# 2. Python env for the asset pipeline
uv venv .venv && uv pip install --python .venv/bin/python -r pipeline/requirements.txt

# 3. Fetch the source datasets (~150 MB, into .cache/, not committed)
./pipeline/fetch_sources.sh

# 4. Build the optimised models into public/models/ (~2 min)
npm run models            # or: .venv/bin/python pipeline/build.py male cat

# 5. Run the dev server, then open http://localhost:5173
npm run dev
```

> This machine ships Node 12, which is too old. A local Node 22 lives in `.tools/node`
> (not committed). Put it on your PATH for the session with `export PATH=$PWD/.tools/node/bin:$PATH`,
> or install Node properly with [nvm](https://github.com/nvm-sh/nvm): `nvm install 22`.

## Controls

| Input | Action |
|---|---|
| Click / Ctrl+click | Select / add to selection |
| Double-click | Focus a structure |
| Alt+click, or **Peel** mode | Hide the structure under the cursor |
| Drag · Right-drag · Wheel | Rotate · Pan · Zoom to cursor |
| H · Shift+H | Hide selection · Show everything |
| I · G · X | Isolate · X-ray others · X-ray toggle |
| F · 1–6 · / · Esc · Ctrl+Z | Focus · Views · Search · Deselect · Undo |

## Project layout

```
pipeline/            Python asset pipeline (runs offline, once)
  build.py           entry point: sources → public/models/<model>/
  read_human_atlas.py, read_glb.py   source readers (meshopt-compressed inputs)
  hypertrophy.py     the procedural bodybuilder morph
  encode.py          quantise + meshopt-encode + gzip into the viewer format
src/                 the web app (TypeScript, Three.js, no UI framework)
  viewer/            renderer, GPU picking, shaders, model loading (web workers)
  ui/                small DOM helpers, Wikipedia lookups
  app.ts             UI, interactions, URL state
public/models/       generated model files (committed so the site deploys without Python)
docs/                architecture, data format, deployment notes
```

## Deploying (later)

The app is a **static site**: HTML, JS and binary model files, with no server code. So it can be
hosted for free on GitHub Pages, Netlify, Cloudflare Pages, Vercel, etc. A ready-made GitHub
Actions workflow is in `.github/workflows/deploy.yml`, and [docs/DEPLOY.md](docs/DEPLOY.md)
explains it step by step.

## Credits & licences

- Code: MIT (see `LICENSE`).
- **Human models**: [BodyParts3D 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/) (DBCLS, CC BY 4.0), as optimised by
  [Human Atlas](https://github.com/ingibanezcarrasco/human-atlas) (CC BY 4.0 data). The female model combines BodyParts3D with the
  [Human Reference Atlas](https://humanatlas.io/) (HuBMAP/NIH, CC BY 4.0).
- **Animal models & texts**: assembled by [Vet Atlas](https://github.com/ketbome/vet-atlas). Source models are mostly CC BY 4.0
  (sculpts by *westerly*, *Lova Dahn*, RISD Nature Lab, Cornell and others); the per-model list is in the app's **?** dialog and in
  each `public/models/<model>/manifest.json`. Texts are CC BY-SA 4.0. **Note:** some dog parts come from
  CC BY-NC-ND 4.0 / CC BY-NC-SA 4.0 sources, so the dog model is for non-commercial use only.
- Human descriptions are fetched live from **Wikipedia** (CC BY-SA 4.0).
- Inspired by [Z-Anatomy](https://github.com/Z-Anatomy) (CC BY-SA 4.0).
- The bodybuilder morph is procedural: an artistic approximation, not scanned anatomy.

Educational use only, not for diagnosis.
