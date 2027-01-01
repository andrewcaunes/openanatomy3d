# OpenAnatomy3D

A fast, free, open-data 3D anatomy explorer in the browser.

- **Human male & female**: about 2,800 selectable structures each (bones, muscles, vessels, nerves, organs, skin), from BodyParts3D 4.0 and the Human Reference Atlas, plus the head and neck muscles (masseter, temporalis, facial expression muscles...), the nerves and the joints (about 240 ligaments, joint capsules, menisci, labra, intervertebral discs and bursae a side) from Z-Anatomy.
- **Textured skin**: a MakeHuman body surface with a CC0 skin texture, fitted around the anatomy.
- **Muscularity**: one slider makes the body leaner or more muscular. Every skeletal muscle grows (limbs, shoulders and back the most, the abs a little), procedurally on the GPU; the skin follows and subcutaneous fat shrinks.
- **Tissue shading**: each system has its own look (striated muscle with pale tendons, ivory bone, glossy vessels and organs, skin, fur for animals).
- **Animals**: cat, dog, horse and cow (skeleton, muscles, organs, skin).
- **Pose**: the human models move their shoulders (with the scapula gliding on the ribs), elbows, wrists, hips, knees and ankles, and bend the trunk and neck at the 25 joints of the spine (flexion, side bending, rotation), or forward at the hips. Bones stay rigid, muscles and skin follow, and bones running into each other are flagged.
- **Explore**: toggle or x-ray whole systems, click any structure to read about it, peel layers away (Alt+click), isolate, explode, cut cross-sections, search, and share the view through the URL.
- **Quiz**: name, pick or find structures, muscle origins, insertions, actions and innervation, with typo-tolerant answers.
- **Clinic** (human models): about 140 pathology cards and 165 clinical tests and assessments, covering what a physiotherapy course teaches (the French IFMK programme as a guide). Musculoskeletal: shoulder, elbow, wrist and hand, neck and thoracic spine, low back and pelvis, hip and thigh, knee, ankle and foot. Neurology: brain and spinal cord (stroke, Parkinson's, MS, spinal cord injury...), nerves and muscles. Heart and lungs: COPD, asthma, cystic fibrosis, bronchiolitis, heart failure, cardiac rehabilitation, arterial disease, DVT, lymphoedema... And more: pelvic floor, head and jaw (TMD, BPPV...), rheumatology and ageing (falls, osteoporosis, sarcopenia...). Each card has the causes, symptoms, examination, imaging, differential diagnosis, treatment, red flags, outlook and sources. The affected structures light up on the body, the bone landmarks are circled, and the limb plays the movement that brings on the pain or the posture of the condition. Each card links to its clinical tests (Jobe, Lachman, Lasègue, Phalen, FABER, Thompson...), which the body performs with the tested structures lit up, with how to do them, what a positive result is and how to read it. Everything has a level (Easy: the classics learned first; Medium: the standard syllabus; Hard: the rarer and specialist ones) and can be filtered by region, level or a search. Two games on the chosen region and level: a case quiz (a short patient story: pick the diagnosis, then click the injured structure) and "name the test" (the body does a test: which one?). The summaries are for students, not medical advice.
- **English and French** (picker in the header): every screen, all ~2,600 structure names (current Terminologia Anatomica French, with the traditional names as alternatives) and the 885 muscle facts. The quiz accepts answers in either language, and descriptions come from the French Wikipedia when it has the article.

It's built for speed. A model opens in a second or two, idles at ~0 % GPU, and stays smooth with 2.6M triangles on screen. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how that works.

## Quick start (local development)

Requirements: Node.js ≥ 20 and Python ≥ 3.11 (with [uv](https://docs.astral.sh/uv/), or plain pip).
The generated models are committed in `public/models/`, so steps 2–4 are only needed to rebuild them.

```bash
# 1. JavaScript dependencies
npm install

# 2. Python env for the asset pipeline (build.py also uses Pillow for the skin texture)
uv venv .venv && uv pip install --python .venv/bin/python -r pipeline/requirements.txt pillow

# 3. Fetch the source datasets (into .cache/, not committed; see "Source data" below)
./pipeline/fetch_sources.sh

# 4. Build the optimised models into public/models/
npm run models            # or: .venv/bin/python pipeline/build.py male cat

# 5. Run the dev server, then open http://localhost:5173
npm run dev
```

> This machine ships Node 12, which is too old. A local Node 22 lives in `.tools/node`
> (not committed). Put it on your PATH for the session with `export PATH=$PWD/.tools/node/bin:$PATH`,
> or install Node properly with [nvm](https://github.com/nvm-sh/nvm): `nvm install 22`.

### Source data

Everything lives under `.cache/` (git-ignored):

| Path | What | How |
|---|---|---|
| `.cache/sources/human-atlas` | BodyParts3D 4.0 + HRA female meshes | `pipeline/fetch_sources.sh` |
| `.cache/sources/vet-atlas` | cat, dog, horse, cow | `pipeline/fetch_sources.sh` |
| `.cache/sources/mh` | MakeHuman repo (`makehuman/data`: base mesh, targets, skeleton, weights) | `git clone --depth 1 https://github.com/makehumancommunity/makehuman.git .cache/sources/mh` |
| `.cache/dl/mh_assets` | MakeHuman system assets (skin textures) | unzip the MakeHuman assets archive there |
| `.cache/dl/zanat/*.npz` | Z-Anatomy muscles, bones, nerves, vessels, viscera, joints | exported once with Blender, below |

The Z-Anatomy export is the only step that needs **Blender** (a portable 4.2 build unpacked into
`.cache/dl/blender` is enough). Download `Z-Anatomy.zip` from
[Z-Anatomy/Models-of-human-anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy), unzip it
into `.cache/dl/zanat/`, then run once:

```bash
blender -b .cache/dl/zanat/Z-Anatomy/Startup.blend --python pipeline/zanatomy_export.py -- .cache/dl/zanat/muscles.npz
# and likewise: zanatomy_bones_export.py → bones.npz, zanatomy_nerves_export.py → nerves.npz,
# zanatomy_vessels_export.py → vessels.npz, zanatomy_viscera_export.py → viscera.npz,
# zanatomy_joints_export.py → joints.npz
```

If an export is missing the build still works, without those structures. Slow stages (the
skin fit, the Z-Anatomy import) are cached in `.cache/build/` and recomputed only when their code
or input files change.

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
  makehuman.py       MakeHuman skin: posed and fitted around the BodyParts3D anatomy
  zanatomy.py        Z-Anatomy head and neck muscles, aligned on the skull
  zanatomy_export.py Blender script: Z-Anatomy .blend → muscles.npz (run once; the other zanatomy_*_export.py likewise)
  zjoints.py         Z-Anatomy ligaments, capsules, menisci, bursae, carried by the bones they join
  rig.py, shoulder.py  the articulation rig: segments, joint centres and axes, skinning weights, scapular rhythm
  spine.py           the trunk bending at the 25 joints of the spine (run on a built model, in about a minute)
  hypertrophy.py     the procedural bodybuilder morph
  common.py          shared types and helpers (incl. the disk cache)
  encode.py          quantise + meshopt-encode + gzip into the viewer format
src/                 the web app (TypeScript, Three.js, no UI framework)
  viewer/            renderer, GPU picking, tissue shaders, model loading (web workers)
  ui/                small DOM helpers, Wikipedia lookups
  clinic/            pathology cards, clinical tests and their games (content in public/clinic/)
  quiz/              quiz modes, answer matching (match.ts: English and French), groups, muscle facts
  i18n.ts            language choice, t() for interface text, tn() for structure names
  i18n/fr-*.ts       French interface text (English text → French)
  app.ts             UI, interactions, URL state
public/i18n/fr/      names.json (structure names: {English: [French, gender, ...older names]}),
                     facts.json (muscle facts: {English label: [French label, French answer keys]})
public/clinic/       pathology cards, one file per region (format: docs/CLINIC.md, check: pipeline/clinic_check.py);
                     English and French side by side; structures by
                     their English group names, landmarks by their landmarks.json names, poses as rig dofs
public/models/       generated model files (committed so the site deploys without Python)
docs/                architecture, data format, deployment notes
```

### Adding or changing a translation

English is the source language: the code and the quiz data are in English, and `t('English text')`
looks the French up in `src/i18n/fr-*.ts` (the dev build logs any missing text in `window.i18nMissing`).
A structure's French name is in `public/i18n/fr/names.json`. Left and right structures are written once,
without the side (`"Femur": ["Fémur", "m"]`); the gender code (`m`, `f`, `mp`, `fp`) agrees the side word,
and `{s}` marks where it goes when it does not go at the end. Extra entries after the code are the
older names the quiz also accepts (`"Péroné|m"` gives an older name its own gender).

## Deploying (later)

The app is a **static site**: HTML, JS and binary model files, with no server code. So it can be
hosted for free on GitHub Pages, Netlify, Cloudflare Pages, Vercel, etc. A ready-made GitHub
Actions workflow is in `.github/workflows/deploy.yml`, and [docs/DEPLOY.md](docs/DEPLOY.md)
explains it step by step.

### Phones and tablets

The same site works on phones: below 760 px wide (or a phone held sideways) the layers become a
drawer, the body card folds to its title bar, the info panel becomes a bottom sheet, and touch
works as expected (tap to select, double-tap to focus, one finger to rotate, two to zoom and pan).
It is also an installable web app (PWA: `public/manifest.webmanifest` + `public/sw.js`): from the
browser menu, "Install app" / "Add to Home Screen" gives it its own icon and full-screen window,
and every model opened once keeps working offline. The service worker runs in production builds
only (`npm run build`, then `npm run preview` to try it). A Play Store listing, if wanted later,
can wrap the same site as a Trusted Web Activity (e.g. with Bubblewrap) with no code changes.

## Credits & licences

- Code: MIT (see `LICENSE`). The model data in `public/models/` keeps the licences of its sources:
- **Human anatomy**: [BodyParts3D 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/) (DBCLS, CC BY 4.0), as optimised by
  [Human Atlas](https://github.com/ingibanezcarrasco/human-atlas) (CC BY 4.0 data). The female model (`united-female`) combines
  BodyParts3D with the [Human Reference Atlas](https://humanatlas.io/) (HuBMAP/NIH, CC BY 4.0).
- **Skin**: [MakeHuman](http://www.makehumancommunity.org/) base mesh, shape targets, skeleton and skin textures (CC0 1.0).
- **Head and neck muscles, peripheral and cranial nerves, part of the vessels (external carotid tree, pelvic and limb
  arteries, head and neck veins, dural sinuses), lungs and thyroid gland**:
  [Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy) by Gauthier Kervyn and Marcin Zielinski
  (CC BY-SA 4.0). **Note:** share-alike applies to the model data derived from it: the human `muscular`, `connective`,
  `nervous`, `arterial`, `venous`, `respiratory` and `endocrine` system files.
- **Animal models & texts**: assembled by [Vet Atlas](https://github.com/ketbome/vet-atlas). Source models are mostly CC BY 4.0
  (sculpts by *westerly*, *Lova Dahn*, RISD Nature Lab, Cornell and others); the per-model list is in the app's **?** dialog and in
  each `public/models/<model>/manifest.json`. Texts are CC BY-SA 4.0. **Note:** some dog parts come from
  CC BY-NC-ND 4.0 / CC BY-NC-SA 4.0 sources, so the dog model is for non-commercial use only.
- Human descriptions are fetched live from **Wikipedia** (CC BY-SA 4.0).
- The bodybuilder morph is procedural: an artistic approximation, not scanned anatomy.

Educational use only, not for diagnosis.
