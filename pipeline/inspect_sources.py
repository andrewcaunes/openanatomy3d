"""Quick look at the raw source datasets (dev helper)."""
import collections
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".cache" / "sources"


def glb_json(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    clen, ctype = struct.unpack_from("<II", data, 12)
    return json.loads(data[20 : 20 + clen])


def main() -> None:
    for name in ["atlas.json", "atlas-female.json"]:
        m = json.loads((SRC / "human-atlas/public/models" / name).read_text())
        systems = collections.Counter(p["system"] for p in m["parts"])
        print(name, len(m["parts"]), "parts", m["triangles"], "tris", dict(systems))
        print("  keys:", list(m["parts"][0].keys()))
        mus = [p["name"] for p in m["parts"] if p["system"] == "muscular"]
        print("  muscle sample:", mus[:: max(1, len(mus) // 40)])
        print("  chunks:", len(m["chunks"]), m["chunks"][0])
    for glb in sorted((SRC / "vet-atlas/public/models").glob("*/*.glb")):
        j = glb_json(glb)
        prims = sum(len(me["primitives"]) for me in j["meshes"])
        attrs = set()
        for me in j["meshes"]:
            for pr in me["primitives"]:
                attrs |= set(pr["attributes"])
        print(glb.relative_to(SRC), "ext:", j.get("extensionsUsed"), "nodes", len(j["nodes"]), "meshes", len(j["meshes"]), "prims", prims, attrs)
        if glb.parent.name == "cat":
            print("   names:", [n.get("name") for n in j["nodes"]][:12])
            print("   materials:", [m.get("name") for m in j.get("materials", [])][:8])


if __name__ == "__main__":
    sys.exit(main())
