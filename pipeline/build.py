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
import makehuman
import zanatomy
import collide
import skinning
import skinweights
import rig
import posebake
from common import cached, code_hash, parts_hash, OUT, SOURCES, Part, base_name, side_of, vertex_normals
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
                  r"anterior chamber": "#ffffff", r"choroid": "#3a2020", r"retina": "#c96b5a"}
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
    nerves = cached(f"zanerves-{sex}", [here / "zanatomy.py", zanatomy.NPZ, zanatomy.NERVES, atlas_file],
                    lambda: zanatomy.add_nerves(parts))
    if nerves:
        meta["sources"].append(zanatomy.NERVE_SOURCE)
        for p in nerves:
            p.info["src"] = len(meta["sources"]) - 1
        parts += nerves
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
        cors = [skinning.part_centres(q, nseg) for q in parts]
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


def build_model(model_id: str) -> dict:
    spec = MODELS[model_id]
    t0 = time.time()
    parts, meta = spec["loader"]()
    parts = [p for p in parts if len(p.indices) >= 3 and len(p.positions) >= 3]
    print(f"[{model_id}] {len(parts)} parts loaded ({time.time()-t0:.1f}s)")
    if model_id in COATS:
        for p in parts:
            if p.system == "integumentary":
                p.color = COATS[model_id][1]
    for p in parts:
        # the sources file some muscles and their tendons under connective tissue or bone
        if p.system in ("connective", "skeletal", "respiratory") and MISFILED_MUSCLE.search(p.name):
            p.system = "muscular"
        if CONNECTIVE.search(p.name) and p.system in ("muscular", "sensory", "skeletal"):
            p.system = "connective"
    hypertrophy.compute(parts)
    rig_desc = rigged(parts) if meta["kind"] == "human" else None
    corr = None
    if rig_desc and not os.environ.get("NOBAKE"):     # NOBAKE=1: quick preview build without correctives
        t1 = time.time()
        table = posebake.bake(parts, rig_desc)
        corr = posebake.CorrTexture()
        print(f"  pose correctives: {len(table)} dofs baked ({time.time()-t1:.1f}s)")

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
    ordered = [index[m] for m in MODELS if m in index]
    write_json(index_path, {"models": ordered})


if __name__ == "__main__":
    import os
    os.nice(10)   # low priority: the machine stays responsive during long builds
    main(sys.argv[1:])
