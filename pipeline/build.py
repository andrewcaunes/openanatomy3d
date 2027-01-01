"""Build the viewer's model files from the raw source datasets.

    .venv/bin/python pipeline/build.py                # all models
    .venv/bin/python pipeline/build.py male cat       # some models

Writes public/models/index.json and public/models/<model>/{manifest.json,<system>.bin.gz,info.json}.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import re
import sys
import os
import time
from pathlib import Path

import numpy as np

import hypertrophy
import layers
import tendons
import makehuman
import zanatomy
import zjoints
import zviscera
import zvessels
import collide
import skinning
import skinweights
import rig
import posebake
from common import fix_sides, fix_swapped_pairs, drop_duplicates, drop_wrong_side_pieces, orient_outward, cached, code_hash, parts_hash, OUT, SOURCES, Part, base_name, side_of, vertex_normals
from encode import encode_system, optimise_part, write_json
from read_glb import GLB
from read_human_atlas import read_atlas

# ---------------------------------------------------------------------------------------------
# Systems: display order, label, colour. Parts of unknown systems fall back to 'other'.
SYSTEMS: dict[str, tuple[str, str]] = {
    "integumentary": ("Skin", "#e3b293"),
    "muscular": ("Muscles", "#b3473d"),
    "skeletal": ("Skeleton", "#e9dfc9"),
    "connective": ("Ligaments & cartilage", "#c9d3cf"),
    "arterial": ("Arteries", "#c62a2f"),
    "venous": ("Veins", "#3a62b0"),
    "cardiac": ("Heart", "#a73238"),
    "nervous": ("Nervous system", "#e9c64d"),
    "sensory": ("Sense organs", "#d9a7a2"),
    "respiratory": ("Respiratory", "#dd9a9a"),
    "digestive": ("Digestive", "#c98e6c"),
    "urinary": ("Urinary", "#c8a650"),
    "reproductive": ("Reproductive", "#d68ea8"),
    "endocrine": ("Endocrine", "#a184c6"),
    "lymphatic": ("Lymphatic", "#82c070"),
    "pregnancy": ("Pregnancy", "#e7bccb"),
    "other": ("Other", "#bbbbbb"),
}
# systems hidden when a model is first opened
KEEP_SKIN = bool(os.environ.get("SKIN"))     # human skin layer shipped (off for now)
HIDDEN_BY_DEFAULT = {"integumentary", "pregnancy"}
ANIMAL_REGION_SYSTEM = {
    "digestive": "digestive",
    "cardiovascular": "cardiac",
    "urinary": "urinary",
    "respiratory": "respiratory",
    "nervous": "nervous",
    "endocrine-lymphatic": "endocrine",
    "genital": "reproductive",
}


def hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def part_color(system: str, key: str, override: str | None = None) -> str:
    """System colour with a small deterministic per-structure variation so neighbours differ."""
    rgb = hex_rgb(override or SYSTEMS.get(system, SYSTEMS["other"])[1])
    hh = hashlib.md5(base_name(key).encode()).digest()
    h, l, s = colorsys.rgb_to_hls(*rgb)
    l = float(np.clip(l + (hh[0] / 255 - 0.5) * 0.10, 0.08, 0.95))
    h = (h + (hh[1] / 255 - 0.5) * 0.025) % 1.0
    s = float(np.clip(s + (hh[2] / 255 - 0.5) * 0.12, 0, 1))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in (r, g, b))


def human_region(c: np.ndarray, H: float) -> str:
    x, y = abs(c[0]), c[1]
    if y > 0.82 * H:
        return "head"
    if (y > 0.55 * H and x > 0.105 * H) or (y > 0.38 * H and x > 0.16 * H):
        return "upper-limb"
    if y < 0.52 * H and not (x < 0.035 * H and y > 0.45 * H):
        return "lower-limb"
    return "trunk"


# ---------------------------------------------------------------------------------------------
# Loaders

# the HRA pregnancy layer (term placenta, amnion, umbilical cord, no fetus) was modelled for a
# pregnant body: it is 20 cm across and sits 15-20 cm in front of this non-pregnant abdomen, where
# no placement makes sense, so it is left out
DROP_SYSTEMS = {"pregnancy"}
# duplicates in the source: FJ1465 / FJ1465M (a copy and its mirror) repeat the native
# left / right tendinous arches of levator ani FJ2552 / FJ2553
DROP_IDS = {"FJ1465", "FJ1465M"}
# small structures the sources have on one side only: mirrored across the sagittal plane
MIRROR = re.compile(
    r"^(inferior oblique|superior oblique|vertical intermediate) part of left longus colli$|"
    r"^right intermediate tendon$|^tendon of right levator palpebrae superioris$|^left cochlear nerve$|"
    r"^right internal thoracic vein$|^medial proper palmar digital artery of right (middle|ring) finger$", re.I)


def _swap_side(name: str) -> str:
    sw = {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}
    return re.sub(r"\b(left|right|Left|Right)\b", lambda m: sw[m.group(1)], name)


def _with_side(name: str, side: str) -> str:
    return f"{side.capitalize()} {name[:1].lower()}{name[1:]}"


def clear_eyes(parts: list[Part], margin: float = 0.003) -> list[str]:
    """Nerve twigs lying in front of an eyeball (Z-Anatomy trees fitted onto the BodyParts3D head:
    maxillary and facial nerve branches crossed the pupils) are cut there: there is no place in
    the orbit to move them to. Spikes of the eye meshes (sliver triangles from the right cornea to
    the left eye) are dropped too. Returns the parts changed."""
    changed = []
    for p in parts:
        if not re.fullmatch(r"(left |right )?(cornea|sclera|lens|iris|retina|choroid)", p.name, re.I) or len(p.indices) < 3:
            continue
        x, t = p.positions, p.indices.reshape(-1, 3)
        L = np.linalg.norm(x[t] - x[t[:, [1, 2, 0]]], axis=2).max(1)
        # spikes, and stray pieces away from the part (a patch of the right cornea on the left eye)
        keep = (L < 0.02) & (np.linalg.norm(x[t].mean(1) - np.median(x[t].mean(1), 0), axis=1) < 0.02)
        if not keep.all():
            p.indices = t[keep].ravel().astype(p.indices.dtype)
            changed.append(p.name)
    eyes = [q for q in parts if re.fullmatch(r"(left|right) sclera", q.name, re.I)]
    for p in parts:
        if p.system != "nervous":
            continue
        x = p.positions.astype(np.float64)
        front = np.zeros(len(x), bool)
        for e in eyes:
            c = np.median(e.positions, 0).astype(np.float64)
            R0 = float(np.median(np.linalg.norm(e.positions - c, axis=1)))
            d = x - c
            # in front of the eyeball or through its front half (within its outline seen from the
            # front): not the optic nerve behind it nor the orbital nerves beside it
            front |= (np.hypot(d[:, 0], d[:, 1]) < R0 + margin) & (d[:, 2] > 0)
        if front.any():
            t = p.indices.reshape(-1, 3)
            keep = ~front[t].any(1)
            # crumbs the cut leaves by the eye (small pieces within 2 cm of an eye centre)
            from scipy.sparse import coo_matrix, csgraph
            tk = t[keep]
            n = len(x)
            g = coo_matrix((np.ones(2 * len(tk)), (np.r_[tk[:, 0], tk[:, 1]], np.r_[tk[:, 1], tk[:, 2]])), shape=(n, n))
            lab = csgraph.connected_components(g, directed=False)[1][tk[:, 0]]
            size = np.bincount(lab)
            near = np.zeros(len(tk), bool)
            for e in eyes:
                near |= np.linalg.norm(x[tk].mean(1) - np.median(e.positions, 0), axis=1) < 0.02
            crumbs = np.isin(lab, np.unique(lab[near & (size[lab] < 40)]))
            idx = np.nonzero(keep)[0]
            keep[idx[crumbs]] = False
            p.indices = t[keep].ravel().astype(p.indices.dtype)
            changed.append(f"{p.name} ({int((~keep).sum())} tris cut)")
    return changed


def fix_human_parts(parts: list[Part]) -> list[Part]:
    """Source data fixes: drop the pregnancy layer and duplicates, name unsided copies of paired
    structures by the side they lie on, mirror structures present on one side only, file the
    liver segments as liver."""
    parts = [p for p in parts if p.system not in DROP_SYSTEMS and p.id not in DROP_IDS]
    for p in parts:
        m = re.match(r"^hepatovenous segment (\w+)$", p.name, re.I)
        if m:
            p.name = f"Liver segment {m.group(1)} (hepatovenous)"
    # sagittal plane: midpoint of native (not mirrored) left / right pairs, by height
    by = {p.name.lower(): p for p in parts}
    mids = []
    for p in parts:
        q = by.get("right " + p.name[5:].lower()) if p.name.lower().startswith("left ") else None
        if q is not None and not p.id.endswith("M") and not q.id.endswith("M"):
            mids.append((float(p.positions[:, 1].mean()), (float(p.positions[:, 0].mean()) + float(q.positions[:, 0].mean())) / 2))
    mids = np.array(mids) if mids else np.zeros((1, 2))

    def plane_x(y: float) -> float:
        near = mids[np.abs(mids[:, 0] - y) < 0.1]
        return float(np.median(near[:, 1])) if len(near) else 0.0

    # unsided copy of a paired structure, named by the side it lies on: when its counterpart is
    # sided ("Stria terminalis" beside "Left stria terminalis"), or when exactly two copies lie
    # on opposite sides, off the midline (tendinous arches of levator ani, choroid plexuses; not
    # the halves of the pons or medulla)
    names = {p.name.lower() for p in parts}
    groups: dict[str, list[Part]] = {}
    for p in parts:
        if not side_of(p.name):
            groups.setdefault(p.name.lower(), []).append(p)

    def lateral(p: Part) -> tuple[float, float]:
        x = p.positions[:, 0] - plane_x(float(p.positions[:, 1].mean()))
        return float(x.mean()), float((x > 0).mean())
    sided: list[str] = []
    for n, ps in groups.items():
        lat = [lateral(p) for p in ps]
        if f"left {n}" in names or f"right {n}" in names:
            todo = [(p, "left" if f > 0.5 else "right") for p, (m, f) in zip(ps, lat) if abs(m) > 0.005 and (f > 0.9 or f < 0.1)]
        elif len(ps) == 2 and all(abs(m) > 0.01 and (f > 0.8 or f < 0.2) for m, f in lat) and lat[0][0] * lat[1][0] < 0:
            todo = [(p, "left" if m > 0 else "right") for p, (m, f) in zip(ps, lat)]     # +x is the body's left
        else:
            continue
        for p, side in todo:
            if f"{side} {n}" not in names:
                p.name = _with_side(p.name, side)
                names.add(p.name.lower())
                sided.append(p.name)
    mirrored = []
    for p in parts:
        if not MIRROR.search(p.name) or _swap_side(p.name).lower() in names:
            continue
        x0 = plane_x(float(p.positions[:, 1].mean()))
        pos = p.positions.copy()
        pos[:, 0] = 2 * x0 - pos[:, 0]
        nrm = p.normals.copy()
        nrm[:, 0] *= -1
        m = re.search(r"_(l|r)$", p.id)
        pid = p.id[:-1] + {"l": "r", "r": "l"}[m.group(1)] if m else p.id + "M"
        info = {k: v for k, v in p.info.items() if k != "fma"}       # the FMA id is the other side's
        mirrored.append(Part(id=pid, name=_swap_side(p.name), system=p.system, positions=pos, normals=nrm,
                             indices=p.indices.reshape(-1, 3)[:, [0, 2, 1]].ravel().copy(), color=p.color, info=info))
        names.add(_swap_side(p.name).lower())
    parts += mirrored
    if sided or mirrored:
        print(f"  {len(sided)} unsided copies of paired structures named by side ({', '.join(sided[:3])}...); "
              f"mirrored {len(mirrored)}: {', '.join(p.name for p in mirrored)}")
    return parts


def load_human(atlas: str) -> tuple[list[Part], dict]:
    manifest, parts = read_atlas(atlas)
    sex = "female" if "female" in atlas else "male"
    here = Path(__file__).resolve().parent
    from read_human_atlas import DIR as ATLAS_DIR
    atlas_file = ATLAS_DIR / atlas

    def _za():
        za_parts, za_src = zanatomy.add_head_muscles(parts)
        zanatomy.lift_off_bone(parts, za_parts)
        za_parts += zanatomy.add_body_muscles(parts + za_parts)
        return za_parts, za_src

    za_parts, za_src = cached(f"zanatomy-{sex}", [here / "zanatomy.py", zanatomy.NPZ, atlas_file], _za)
    for p in za_parts:
        if re.search(r"aponeurosis", p.name, re.I):
            p.system = "connective"
    parts += za_parts
    old_skin = next(p for p in parts if p.system == "integumentary" and p.name == "Skin")
    # the anatomy is never deformed to fit the skin: the skin (MakeHuman) is fitted around it
    body, eyes = cached(f"mhskin-{sex}", [here / "makehuman.py", atlas_file],
                        lambda: makehuman.make_skin_part(sex, parts, old_skin))
    gen = makehuman.genital_skin(parts, old_skin, body)
    eye_colors = {r"sclera": "#efebe6", r"iris": "#5b3a22", r"\blens\b": "#1a1414", r"cornea": "#ffffff",
                  r"anterior chamber": "#ffffff", r"choroid(?! plexus)": "#3a2020", r"retina": "#c96b5a"}
    for p in parts:
        for rx, col in eye_colors.items():
            if p.system == "sensory" and re.search(rx, p.name, re.I):
                p.color = col
                if rx in ("cornea", "anterior chamber"):
                    p.info["alpha"] = 30
    keep_integ = re.compile(r"labium majus", re.I)
    for p in parts:
        if p.system == "integumentary" and keep_integ.search(p.name):
            p.color = "#d9a38c"
    parts = [p for p in parts if p.system != "integumentary" or keep_integ.search(p.name)]
    parts += [body, eyes] + ([gen] if gen else [])
    for p in parts:
        # mammary gland internals are glandular tissue, not skin: keep the Skin layer clean
        if p.system == "integumentary" and re.search(r"mammary|lactiferous|suspensory ligament", p.name, re.I):
            p.system = "reproductive"
    meta = {
        "kind": "human",
        "front": [0, 0, 1],
        "sources": [
            {
                "name": "BodyParts3D 4.0, The Database Center for Life Science",
                "url": "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/",
                "license": "CC BY 4.0",
            },
            {
                "name": "Human Atlas (browser-optimised BodyParts3D / HRA meshes) by Ashe Magalhaes et al.",
                "url": "https://github.com/ingibanezcarrasco/human-atlas",
                "license": "CC BY 4.0 (data), MIT (code)",
            },
        ],
    }
    meta["sources"].append(
        {
            "name": "MakeHuman base mesh, shape targets, skeleton and skin textures",
            "url": "http://www.makehumancommunity.org/",
            "license": "CC0 1.0",
        }
    )
    body.info["src"] = len(meta["sources"]) - 1
    if za_src:
        meta["sources"].append(za_src)
        for p in za_parts:
            p.info["src"] = len(meta["sources"]) - 1
    nerves = cached(f"zanerves-{sex}", [here / "zanatomy.py", zanatomy.NPZ, zanatomy.NERVES, atlas_file]
                    + [f for f in (zanatomy.BONES,) if f.exists()],
                    lambda: zanatomy.add_nerves(parts))
    if nerves:
        meta["sources"].append(zanatomy.NERVE_SOURCE)
        for p in nerves:
            p.info["src"] = len(meta["sources"]) - 1
        parts += nerves
    vessels = cached(f"zvessels-{sex}", [here / "zvessels.py", here / "zanatomy.py", zanatomy.NPZ, zvessels.NPZ, atlas_file]
                     + [f for f in (zanatomy.BONES,) if f.exists()],
                     lambda: zvessels.add_vessels(parts, sex))
    if vessels:
        meta["sources"].append(zvessels.SOURCE)
        for p in vessels:
            p.info["src"] = len(meta["sources"]) - 1
        parts += vessels
    visc = cached(f"zviscera-{sex}", [here / "zviscera.py", here / "zanatomy.py", atlas_file]
                  + [f for f in (zviscera.NPZ, zanatomy.NPZ) if f.exists()],
                  lambda: zviscera.add_viscera(parts))
    if visc:
        meta["sources"].append(zviscera.SOURCE)
        for p in visc:
            p.info["src"] = len(meta["sources"]) - 1
        parts += visc
    joints = cached(f"zjoints-{sex}", [here / "zjoints.py", here / "zanatomy.py", atlas_file, zjoints.NPZ, zanatomy.BONES],
                    lambda: zjoints.add_joints(parts))
    if joints:
        meta["sources"].append(zjoints.SOURCE)
        for p in joints:
            p.info["src"] = len(meta["sources"]) - 1
        parts += joints
    parts = fix_human_parts(parts)
    if "female" in atlas:
        meta["sources"].append(
            {
                "name": "Human Reference Atlas, united-female v1.5 (HuBMAP / NIH)",
                "url": "https://humanatlas.io/",
                "license": "CC BY 4.0",
            }
        )
    return parts, meta


def frontmatter(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text()
    m = re.match(r"^---\n(.*?)\n---", text, re.S)
    out: dict = {}
    if not m:
        return out
    key = None
    for line in m.group(1).splitlines():
        km = re.match(r"^(\w+):\s*(.*)$", line)
        if km:
            key, val = km.group(1), km.group(2).strip()
            out[key] = val.strip("\"'") if val else []
        elif key and line.strip().startswith("- ") and isinstance(out.get(key), list):
            out[key].append(line.strip()[2:].strip())
    return out


def load_animal(species: str) -> tuple[list[Part], dict]:
    va = SOURCES / "vet-atlas"
    sources = {s["id"]: s for s in json.loads((va / "content/sources.json").read_text())}
    by_mesh: dict[str, dict] = {}
    for meta_path in sorted((va / f"content/species/{species}/structures").glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        fm = frontmatter(meta_path.parent / "en.mdx")
        for mesh in meta.get("meshes", []):
            by_mesh[mesh] = {**meta, "title": fm.get("title"), "summary": fm.get("summary"), "keyPoints": fm.get("keyPoints") or []}
    parts: list[Part] = []
    used_sources: dict[str, int] = {}
    for glb_path in sorted((va / f"public/models/{species}").glob("*.glb")):
        system_file = glb_path.stem
        for node_name, _mesh, pos, nrm, idx, _col in GLB(glb_path).mesh_nodes():
            mesh_id = node_name.replace("_", ".")
            meta = by_mesh.get(mesh_id, {})
            tokens = mesh_id.split(".")[2:]  # after species.system
            struct_tokens = meta.get("id", "").split(".")[2:]
            extra = [t for t in tokens[len(struct_tokens) :] if t not in ("L", "R")] if meta else tokens[1:]
            title = meta.get("title") or tokens[0].replace("-", " ").capitalize()
            name = title + (f" ({' '.join(extra).replace('-', ' ')})" if extra else "")
            side = {"L": "left", "R": "right"}.get(tokens[-1])
            if side:
                name = f"{name} ({side})"
            system = system_file
            if system_file == "visceral":
                system = ANIMAL_REGION_SYSTEM.get(meta.get("region", ""), "digestive")
            if nrm is None:
                nrm = vertex_normals(pos, idx)
            info = {}
            if meta:
                if meta.get("nav"):
                    info["latin"] = meta["nav"]
                if meta.get("summary"):
                    info["summary"] = meta["summary"]
                if meta.get("keyPoints"):
                    info["keyPoints"] = meta["keyPoints"]
                if meta.get("region"):
                    info["region"] = meta["region"]
                src = meta.get("source")
                if src in sources:
                    info["src"] = used_sources.setdefault(src, len(used_sources))
            p = Part(id=mesh_id, name=name, system=system, positions=pos, normals=nrm, indices=idx, info=info)
            if meta.get("color"):
                p.color = meta["color"]
            parts.append(p)
    # which way does the head point? (skull centre along the long axis)
    allp = np.concatenate([p.positions for p in parts])
    ctr = (allp.min(0) + allp.max(0)) / 2
    skull = [p for p in parts if p.system == "skeletal" and "skull" in p.id] or parts[:1]
    sc = skull[0].positions.mean(0) - ctr
    axis = int(np.argmax(np.abs(sc * np.array([1, 0, 1]))))
    front = [0, 0, 0]
    front[axis] = 1 if sc[axis] > 0 else -1
    meta = {
        "kind": "animal",
        "front": front,
        "sources": [
            {"name": sources[s]["name"], "url": sources[s].get("url"), "license": sources[s].get("license")}
            for s, _ in sorted(used_sources.items(), key=lambda kv: kv[1])
        ]
        + [
            {
                "name": "Vet Atlas (assembled models, structure texts)",
                "url": "https://github.com/ketbome/vet-atlas",
                "license": "MIT (code), CC BY-SA 4.0 (texts); models keep their source licence",
            }
        ],
    }
    return parts, meta


MODELS = {
    "male": dict(title="Human male", loader=lambda: load_human("atlas.json"), icon="♂"),
    "female": dict(title="Human female", loader=lambda: load_human("atlas-female.json"), icon="♀"),
    "cat": dict(title="Cat", loader=lambda: load_animal("cat"), icon="🐈"),
    "dog": dict(title="Dog", loader=lambda: load_animal("dog"), icon="🐕"),
    "horse": dict(title="Horse", loader=lambda: load_animal("horse"), icon="🐎"),
    "cow": dict(title="Cow", loader=lambda: load_animal("cow"), icon="🐄"),
}


# ---------------------------------------------------------------------------------------------


# animal coats: fur pattern (shader) and base colour
COATS = {"cat": ("tabby", "#8c7760"), "dog": ("plain", "#6f5843"), "horse": ("plain", "#5a3a26"),
         "cow": ("patches", "#efe9df")}

# dense connective tissue the sources file as muscle or sense organ: white, and follows the
# muscles' growth as a sheet (hypertrophy.stay_outside) instead of growing itself
CONNECTIVE = re.compile(r"\b(calcaneal tendon|intermediate tendon|iliotibial tract|retinaculum|"
                        r"common tendinous ring|aponeurosis)\b|^tendon of ", re.I)
MISFILED_MUSCLE = re.compile(
    r"\b(tibialis|fibularis|peroneus|tensor fasciae latae)\b|"
    r"\bmuscle\b(?!.*ligament)|\bsubscapularis\b|\blevator scapulae\b|pharyngeal constrictor|"
    r"\b(palato|salpingo|stylo)pharyngeus\b", re.I)
# structures the sources file under the wrong system, and organs whose system colour is not their
# tissue colour: (name, system or None to keep, base colour or None; a colour the loader set wins)
ANATOMY_FIXES = [(re.compile(rx, re.I), s, c) for rx, s, c in [
    # brain ventricles (CSF cavities) and choroid plexus: nervous system, not heart / sense organs
    (r"^(third|fourth) ventricle$|^(left |right )?lateral ventricle$|^interventricular foramen$", "nervous", "#8fb0d6"),
    (r"\bchoroid plexus\b", "nervous", "#b0565e"),
    (r"\blacrimal bone$", "skeletal", None),
    # dark reddish purple; blue kept above 0.6 x red so the vessel shader (lymphatic) does not
    # take it for an artery and paint it arterial red
    (r"^spleen$", None, "#5c2a44"),
    (r"\bkidney\b", None, "#93473a"),                    # reddish brown
    (r"^liver\b|^liver segment|^caudate lobe of liver$", "digestive", "#7c3626"),
    (r"\blobe of thymus$|^thymus$", None, "#d8b6a2"),
    (r"^thyroid gland$", None, "#a6484b"),
]]


def part_depths(parts: list[Part]) -> np.ndarray:
    """How deep each structure lies under the body surface (median distance of its vertices to the
    skin, metres): drives the deep-to-superficial layer sliders. Uses the skin when the model has
    one, else the convex hull of the whole model."""
    from scipy.spatial import ConvexHull, cKDTree
    skin = [p for p in parts if p.system == "integumentary"]
    if skin:
        tree = cKDTree(np.vstack([p.positions for p in skin]))
        dist = lambda x: tree.query(x, workers=-1)[0]
    else:
        allp = np.vstack([p.positions for p in parts])
        eq = ConvexHull(allp[:: max(1, len(allp) // 200000)]).equations
        dist = lambda x: np.maximum(-(x @ eq[:, :3].T + eq[:, 3]).max(1), 0)
    out = np.zeros(len(parts))
    for i, p in enumerate(parts):
        if p.system == "integumentary":
            continue
        x = p.positions[:: max(1, len(p.positions) // 400)].astype(np.float64)
        out[i] = float(np.median(dist(x)))
    return out


def rigged(parts: list[Part]) -> dict:
    """Rig + skinning weights (rig.py, then the volumetric weights of skinweights.py), cached on
    the geometry and the code."""
    here = Path(__file__).resolve().parent
    key = parts_hash(parts) + code_hash(here / "rig.py", here / "skinning.py", here / "skinweights.py")

    def compute():
        t = time.time()
        desc = rig.compute(parts)
        skinweights.lattice_weights(parts, desc)
        t1 = time.time()
        nseg = len(desc["segments"])
        fixed = rig.fixed_centres(parts, desc)
        cors = [fixed[i] if i in fixed else skinning.part_centres(q, nseg) for i, q in enumerate(parts)]
        print(f"  rig + skinning weights ({t1-t:.1f}s), centres of rotation ({time.time()-t1:.1f}s)")
        return desc, [(q.info.get("_skin"), q.info.get("_segallow"), c) for q, c in zip(parts, cors)]
    desc, per = cached(f"rig-{key}", [], compute)
    for q, (sk, al, cor) in zip(parts, per):
        if sk is not None:
            q.info["_skin"] = sk
        if al is not None:
            q.info["_segallow"] = al
        if cor is not None:
            q.info["_cor"] = cor
    return desc


def classify_parts(model_id: str, parts: list[Part]) -> None:
    """Final system and base colour of every part (coats, misfiled structures, organ colours)."""
    if model_id in COATS:
        for p in parts:
            if p.system == "integumentary":
                p.color = COATS[model_id][1]
    for p in parts:
        # the sources file some muscles and their tendons under connective tissue or bone
        if p.system in ("connective", "skeletal", "respiratory") and MISFILED_MUSCLE.search(p.name) \
                and not re.search(r"\bbursa\b", p.name, re.I):   # "bursa of piriformis muscle" stays a bursa
            p.system = "muscular"
        if CONNECTIVE.search(p.name) and p.system in ("muscular", "sensory", "skeletal"):
            p.system = "connective"
        for rx, system, color in ANATOMY_FIXES:
            if rx.search(p.name):
                p.system = system or p.system
                if color and p.color is None:
                    p.color = color


# source parts carrying another structure's name (found by the model audit: position, mirror twin)
RENAME_BY_ID = {  # id: (source name, true name); applied only while the source name (side aside) still matches
    "FJ2190": ("Left fibular vein", "Set of perforating veins"),              # at mid-thigh, twin of FJ2192
    "FJ3522": ("Left external iliac vein", "Left internal iliac vein"),       # beside L5, twins FJ3607-9
    "FJ3523": ("Left external iliac vein", "Left internal iliac vein"),
    "FJ3524": ("Left external iliac vein", "Left internal iliac vein"),
    "FJ2041": ("Right anterior segmental artery", "Anterior segmental branch of right renal artery"),  # the lung's name
    "FJ2044": ("Right anterior segmental artery", "Anterior segmental branch of right renal artery"),
}


def build_model(model_id: str) -> dict:
    spec = MODELS[model_id]
    t0 = time.time()
    parts, meta = spec["loader"]()
    parts = [p for p in parts if len(p.indices) >= 3 and len(p.positions) >= 3]
    print(f"[{model_id}] {len(parts)} parts loaded ({time.time()-t0:.1f}s)")
    renamed = [p for p in parts if p.id in RENAME_BY_ID and base_name(p.name) == base_name(RENAME_BY_ID[p.id][0])]
    for p in renamed:
        p.name = RENAME_BY_ID[p.id][1]
    if renamed:
        print(f"  {len(renamed)} mislabelled source parts renamed")
    swapped = fix_sides(parts)
    if swapped:
        print(f"  side fixed in the name of {len(swapped)} parts: {', '.join(swapped[:6])}")
    if meta["kind"] == "human":
        parts, gone = drop_duplicates(parts)
        if gone:
            print(f"  {len(gone)} duplicate parts dropped: {', '.join(gone)}")
        cut = drop_wrong_side_pieces(parts)
        if cut:
            print(f"  pieces lying over the other side's part cut: {', '.join(cut)}")
    classify_parts(model_id, parts)
    # source pieces wound inside-out shade inverted, shrink under the muscularity morph (slits)
    # and fool every inside/outside test
    nflip = sum(orient_outward(p) for p in parts if p.system not in ("integumentary", "skeletal"))
    if nflip:
        print(f"  {nflip} inside-out pieces turned outward")
    if meta["kind"] == "human" and os.environ.get("LAYERS", "1") != "0":
        # muscles poking through each other in the sources (Z-Anatomy imports fitted onto the
        # BodyParts3D body ignore its layers): the deeper one is pushed under, never into bone and
        # without folding a triangle (layers.py; LAYERS=0 skips it)
        def _resolve():
            layers.resolve_crossings(parts)
            return {p.id: (p.positions, p.normals) for p in parts if p.system == "muscular"}
        moved = cached(f"layers-{model_id}-{parts_hash(parts)}", [Path(__file__).resolve().parent / "layers.py"], _resolve)
        for p in parts:
            if p.id in moved and len(moved[p.id][0]) == len(p.positions):
                p.positions, p.normals = moved[p.id]
        print("  muscle layer crossings resolved")
        trimmed = layers.trim_embedded(parts)
        if trimmed:
            print(f"  aponeuroses inside the rectus trimmed: {'; '.join(trimmed)}")
    if meta["kind"] == "human":
        # after the layer step: its cache is keyed on the geometry before this
        fixed = clear_eyes(parts)
        if fixed:
            print(f"  eye region cleared: {', '.join(fixed)}")
    hypertrophy.compute(parts)
    print(f"  fibre directions and tendons: {tendons.compute(parts)} muscles")
    rig_desc = rigged(parts) if meta["kind"] == "human" else None
    corr = None
    if rig_desc and not os.environ.get("NOBAKE"):     # NOBAKE=1: quick preview build without correctives
        t1 = time.time()
        table = posebake.bake(parts, rig_desc)
        corr = posebake.CorrTexture()
        print(f"  pose correctives: {len(table)} dofs baked ({time.time()-t1:.1f}s)")
    if meta["kind"] == "human":
        # after the bake: names key its caches
        pairs = fix_swapped_pairs(parts)
        if pairs:
            print(f"  left/right names swapped back: {', '.join(pairs)}")

    allp = np.concatenate([p.positions for p in parts])
    lo, hi = allp.min(0).astype(np.float64), allp.max(0).astype(np.float64)
    # pad so the morph cannot leave the quantisation box
    pad = 0.06 * float(np.max(hi - lo))
    lo, hi = lo - pad, hi + pad
    extent = float(np.max(hi - lo))
    H = float(np.max(allp.max(0) - allp.min(0)))
    out = OUT / model_id
    out.mkdir(parents=True, exist_ok=True)
    for f in [*out.glob("*.bin.gz"), *out.glob("*.jpg")]:
        f.unlink()

    order = list(SYSTEMS)
    parts.sort(key=lambda p: (order.index(p.system) if p.system in order else len(order), base_name(p.name), p.name))
    systems_present = [s for s in order if any(p.system == s for p in parts)]
    for p in parts:
        if p.system not in SYSTEMS:
            p.system = "other"

    depth = part_depths(parts)
    if meta["kind"] == "human" and not KEEP_SKIN:
        # the skin layer is left out of the human models for now (SKIN=1 builds it): it is still
        # loaded and used above as the body surface (weights, layer depths)
        keep = [i for i, p in enumerate(parts) if p.system != "integumentary"]
        parts, depth = [parts[i] for i in keep], depth[keep]
        systems_present = [s for s in systems_present if any(p.system == s for p in parts)]
    manifest_parts = []
    for gi, p in enumerate(parts):
        c = p.positions.mean(0)
        r = float(np.sqrt(((p.positions - c) ** 2).sum(1).max()))
        entry = {
            "id": p.id,
            "name": p.name[:1].upper() + p.name[1:],
            "sys": p.system,
            "group": base_name(p.name),
            "c": [round(float(v), 4) for v in c],
            "r": round(r, 4),
            "color": part_color(p.system, p.name, p.color),
        }
        side = side_of(p.name)
        if side:
            entry["side"] = side
        region = p.info.get("region") if meta["kind"] == "animal" else human_region(c, H)
        if region:
            entry["region"] = region
        if p.info.get("fma"):
            entry["fma"] = p.info["fma"]
        if "src" in p.info:
            entry["src"] = p.info["src"]
        if "alpha" in p.info:
            entry["a"] = int(p.info["alpha"])
        entry["d"] = int(round(depth[gi] * 1000))
        manifest_parts.append(entry)

    systems = []
    total_gz = 0
    for s in systems_present:
        members = [(gi, optimise_part(p)) for gi, p in enumerate(parts) if p.system == s]
        with_delta = any(p.delta is not None for _, p in members)
        fname = f"{s}.bin.gz"
        enc = encode_system(members, lo, extent, out / fname, with_delta, corr)
        total_gz += enc["gzipBytes"]
        tex = next((p.texture for _, p in members if p.texture is not None), None)
        if tex is not None:
            from PIL import Image
            tname = f"{s}.jpg"
            Image.open(tex).convert("RGB").save(out / tname, quality=88, optimize=True, progressive=True)
            enc["texture"] = tname
            total_gz += (out / tname).stat().st_size
        systems.append(
            {
                "id": s,
                "label": SYSTEMS[s][0],
                "color": SYSTEMS[s][1],
                "file": fname,
                "parts": [members[0][0], members[-1][0] + 1],
                "visible": s not in HIDDEN_BY_DEFAULT,
                **enc,
            }
        )

    if rig_desc:
        import gzip
        cdata, cdesc = collide.build(parts, rig_desc)
        (out / "collide.bin.gz").write_bytes(gzip.compress(cdata, compresslevel=9, mtime=0))
        rig_desc["collide"] = {"file": "collide.bin.gz", **cdesc}
        total_gz += (out / "collide.bin.gz").stat().st_size
        print(f"  bone collision data: {cdesc['samples']} samples ({(out / 'collide.bin.gz').stat().st_size/1e6:.2f} MB gz)")
    if corr is not None and corr.size > 1:
        import gzip
        data, cw, ch = corr.finish()
        (out / "corr.bin.gz").write_bytes(gzip.compress(data.tobytes(), compresslevel=9, mtime=0))
        rig_desc["corr"] = {"file": "corr.bin.gz", "width": cw, "height": ch, "dofs": table}
        total_gz += (out / "corr.bin.gz").stat().st_size
        print(f"  corrective texture {cw}x{ch} ({(out / 'corr.bin.gz').stat().st_size/1e6:.1f} MB gz)")
    info = {}
    for p in parts:
        d = {k: v for k, v in p.info.items() if k in ("latin", "summary", "keyPoints", "concepts") and v}
        if d:
            info[p.id] = d

    manifest = {
        "id": model_id,
        "title": spec["title"],
        "kind": meta["kind"],
        **({"coat": COATS[model_id][0]} if model_id in COATS else {}),
        "units": "m",
        "up": [0, 1, 0],
        "front": meta["front"],
        **({"rig": rig_desc} if rig_desc else {}),
        "quant": {"lo": [round(float(v), 6) for v in lo], "extent": extent},
        "bounds": [allp.min(0).round(4).tolist(), allp.max(0).round(4).tolist()],
        "muscularity": any(s["deltaScale"] > 0 for s in systems),
        "triangles": int(sum(len(p.indices) for p in parts) // 3),
        "vertices": int(sum(len(p.positions) for p in parts)),
        "systems": systems,
        "parts": manifest_parts,
        "sources": meta["sources"],
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "info.json", info)
    print(
        f"[{model_id}] {manifest['triangles']:,} tris, {len(systems)} systems, "
        f"{total_gz/1e6:.1f} MB gz geometry, {time.time()-t0:.1f}s total"
    )
    return {
        "id": model_id,
        "title": spec["title"],
        "icon": spec["icon"],
        "kind": meta["kind"],
        "triangles": manifest["triangles"],
        "bytes": total_gz,
        "muscularity": manifest["muscularity"],
    }


def main(argv: list[str]) -> None:
    ids = argv or list(MODELS)
    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / "index.json"
    index = {m["id"]: m for m in json.loads(index_path.read_text())["models"]} if index_path.exists() else {}
    for mid in ids:
        index[mid] = build_model(mid)
        if mid in ("male", "female"):
            import landmarks   # bone landmarks for the quiz, from the built model
            print(f"  {landmarks.write(mid)} bone landmarks")
            import spine       # the trunk bending along the spine, from the built model
            print(f"  {spine.write(mid)} spine joints")
    ordered = [index[m] for m in MODELS if m in index]
    write_json(index_path, {"models": ordered})


if __name__ == "__main__":
    import os
    os.nice(10)   # low priority: the machine stays responsive during long builds
    main(sys.argv[1:])
