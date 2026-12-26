"""Minimal glTF 2.0 binary reader supporting EXT_meshopt_compression + KHR_mesh_quantization.

Returns one entry per mesh node with world-space float32 positions/normals and uint32 indices.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import meshoptimizer as mo
import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NORM_DIV = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


class GLB:
    def __init__(self, path: Path):
        data = path.read_bytes()
        magic, _version, _length = struct.unpack_from("<III", data, 0)
        assert magic == 0x46546C67, "not a GLB"
        off = 12
        self.json: dict = {}
        self.bin = b""
        while off < len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8 : off + 8 + clen]
            if ctype == 0x4E4F534A:
                self.json = json.loads(chunk)
            elif ctype == 0x004E4942:
                self.bin = chunk
            off += 8 + clen
        self._views: dict[int, bytes] = {}

    def view(self, i: int) -> bytes:
        if i in self._views:
            return self._views[i]
        bv = self.json["bufferViews"][i]
        ext = bv.get("extensions", {}).get("EXT_meshopt_compression")
        if ext:
            src = self.bin[ext.get("byteOffset", 0) : ext.get("byteOffset", 0) + ext["byteLength"]]
            count, stride, mode = ext["count"], ext["byteStride"], ext.get("mode", "ATTRIBUTES")
            if mode == "ATTRIBUTES":
                out = mo.decode_vertex_buffer(count, stride, src)
            elif mode == "TRIANGLES":
                out = mo.decode_index_buffer(count, stride, src)
            else:
                out = mo.decode_index_sequence(count, stride, src)
            out = np.ascontiguousarray(out)
            flt = ext.get("filter", "NONE")
            if flt == "OCTAHEDRAL":
                out = mo.decode_filter_oct(out, count, stride)
            elif flt == "QUATERNION":
                out = mo.decode_filter_quat(out, count, stride)
            elif flt == "EXPONENTIAL":
                out = mo.decode_filter_exp(out, count, stride)
            raw = np.ascontiguousarray(out).tobytes()
        else:
            o = bv.get("byteOffset", 0)
            raw = self.bin[o : o + bv["byteLength"]]
        self._views[i] = raw
        return raw

    def accessor(self, i: int) -> np.ndarray:
        acc = self.json["accessors"][i]
        dtype = COMP[acc["componentType"]]
        nc = NCOMP[acc["type"]]
        count = acc["count"]
        bv = self.json["bufferViews"][acc["bufferView"]]
        raw = self.view(acc["bufferView"])
        item = np.dtype(dtype).itemsize
        stride = bv.get("byteStride") or bv.get("extensions", {}).get("EXT_meshopt_compression", {}).get(
            "byteStride"
        ) or nc * item
        off = acc.get("byteOffset", 0)
        arr = np.ndarray(
            shape=(count, nc), dtype=dtype, buffer=raw, offset=off, strides=(stride, item)
        ).astype(np.float64 if dtype != np.uint32 else np.uint32)
        if acc.get("normalized") and dtype in NORM_DIV:
            arr = np.maximum(arr / NORM_DIV[dtype], -1.0)
        return arr if nc > 1 else arr[:, 0]

    def mesh_nodes(self):
        """Yield (node_name, mesh_name, positions, normals, indices, colors) in world space."""
        nodes = self.json["nodes"]
        scene = self.json["scenes"][self.json.get("scene", 0)]
        stack = [(n, np.eye(4)) for n in scene["nodes"]]
        while stack:
            ni, parent = stack.pop()
            node = nodes[ni]
            world = parent @ _node_matrix(node)
            for c in node.get("children", []):
                stack.append((c, world))
            if "mesh" not in node:
                continue
            mesh = self.json["meshes"][node["mesh"]]
            nmat = np.linalg.inv(world[:3, :3]).T
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                a = prim["attributes"]
                pos = self.accessor(a["POSITION"])[:, :3]
                pos = pos @ world[:3, :3].T + world[:3, 3]
                if "NORMAL" in a:
                    nrm = self.accessor(a["NORMAL"])[:, :3] @ nmat.T
                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
                else:
                    nrm = None
                if "indices" in prim:
                    idx = self.accessor(prim["indices"]).astype(np.uint32)
                else:
                    idx = np.arange(len(pos), dtype=np.uint32)
                if np.linalg.det(world[:3, :3]) < 0:  # mirrored node: flip winding
                    idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy()
                col = None
                if "COLOR_0" in a:
                    col = self.accessor(a["COLOR_0"])[:, :3]
                yield node.get("name", f"node{ni}"), mesh.get("name"), pos.astype(np.float32), (
                    None if nrm is None else nrm.astype(np.float32)
                ), idx, col


if __name__ == "__main__":
    import sys

    g = GLB(Path(sys.argv[1]))
    allp = []
    for name, _m, p, n, i, c in g.mesh_nodes():
        allp.append(p)
        print(name, len(p), len(i) // 3, None if c is None else c.mean(0).round(2))
    allp = np.concatenate(allp)
    print("bounds", allp.min(0), allp.max(0))
