"""Encoder for the viewer's binary model format (see docs/FORMAT.md).

One gzip file per (model, system). Inside, meshopt-encoded streams:
  pos  uint16 x4 : x, y, z quantised to the model bounds (uniform scale), w = global part index
  nrm  int8   x4 : normal xyz, w unused
  dlt  int8   x4 : (optional) bodybuilder displacement, quantised to ±deltaScale
  dnm  int8   x4 : (optional) normal of the displaced surface
  dln  int8   x4 : (optional) displacement at muscularity -1, quantised to ±deltaScaleNeg
  uv   uint16 x2 : (optional) texture coordinates; (65535, 65535) = untextured vertex
  skn  uint8  x8 : (optional) articulation: 4 segments, then their 4 weights (0-255, sum 255)
  cor  int16  x4 : (optional) centre of rotation of the vertex (rest space) minus its rest
                   position, quantised to ±corScale; w unused
  cix  uint32    : (optional) index of the vertex's pose-corrective record in corr.bin.gz (0 = none)
  idx  uint32    : triangle list, indices relative to the system's vertex buffer
"""
from __future__ import annotations

import gzip
import json

import meshoptimizer as mo
import numpy as np

from common import Part


def _q_unit(v: np.ndarray, scale: float, dtype) -> np.ndarray:
    return np.clip(np.round(v * scale), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)


def optimise_part(p: Part) -> Part:
    """Vertex-cache order triangles, then fetch-order vertices (helps GPU + compression)."""
    idx = p.indices.astype(np.uint32)
    n = len(p.positions)
    if len(idx) == 0:
        return p
    opt = np.zeros_like(idx)
    mo.optimize_vertex_cache(opt, idx, len(idx), n)
    remap = np.zeros(n, dtype=np.uint32)
    unique = mo.optimize_vertex_fetch_remap(remap, opt, len(opt), n)
    used = remap != 0xFFFFFFFF
    order = np.empty(unique, dtype=np.int64)
    order[remap[used]] = np.nonzero(used)[0]

    def pick(a):
        return None if a is None else np.ascontiguousarray(a[order])

    p.positions, p.normals = pick(p.positions), pick(p.normals)
    p.delta, p.delta_normals = pick(p.delta), pick(p.delta_normals)
    p.delta_neg, p.uv = pick(p.delta_neg), pick(p.uv)
    for k in ("_weld", "_interior", "_nocollide", "_catw", "_pushmax", "_segw", "_skin", "_cor", "_fib"):
        if k in p.info:
            p.info[k] = p.info[k][order]
    if "_corr" in p.info:
        newpos = np.empty(len(order), np.int64)
        newpos[order] = np.arange(len(order))
        keep = remap != 0xFFFFFFFF
        out = {}
        for g, (idx, D) in p.info["_corr"].items():
            ok = keep[idx]
            ni = remap[idx[ok]].astype(np.int64)
            out[g] = (ni, D[:, ok])
        p.info["_corr"] = out
    p.indices = remap[opt].astype(np.uint32)
    return p


def encode_system(parts: list[tuple[int, Part]], lo: np.ndarray, extent: float, path, with_delta: bool, corr=None) -> dict:
    """parts: list of (global part index, Part). Returns the system's manifest entry fields."""
    pos_l, nrm_l, dlt_l, dnm_l, idx_l, dln_l, uv_l = [], [], [], [], [], [], []
    with_neg = with_delta and any(p.delta_neg is not None for _, p in parts)
    with_uv = any(p.uv is not None for _, p in parts)
    with_skin = any("_skin" in p.info for _, p in parts)
    skn_l, cor_l, fib_l = [], [], []
    with_fib = any("_fib" in p.info for _, p in parts)
    with_cor = with_skin and any("_cor" in p.info for _, p in parts)
    with_corr = corr is not None and any(p.info.get("_corr") for _, p in parts)
    cix_l = []
    base = 0
    for gi, p in parts:
        n = len(p.positions)
        q = np.empty((n, 4), dtype=np.uint16)
        q[:, :3] = np.clip(np.round((p.positions - lo) / extent * 65535.0), 0, 65535)
        q[:, 3] = gi
        pos_l.append(q)
        nn = np.zeros((n, 4), dtype=np.int8)
        nn[:, :3] = _q_unit(p.normals, 127.0, np.int8)
        nrm_l.append(nn)
        if with_delta:
            dlt_l.append(np.zeros((n, 3), np.float32) if p.delta is None else p.delta)
            dn = np.zeros((n, 4), dtype=np.int8)
            dn[:, :3] = _q_unit(p.normals if p.delta_normals is None else p.delta_normals, 127.0, np.int8)
            dnm_l.append(dn)
        if with_neg:
            if p.delta_neg is not None:
                dln_l.append(p.delta_neg)
            else:
                dln_l.append(np.zeros((n, 3), np.float32) if p.delta is None else -p.delta)
        if with_uv:
            uq = np.full((n, 2), 65535, np.uint16)          # (1, 1) = "not textured"
            if p.uv is not None:
                uq[:] = np.clip(np.round(p.uv * 65535.0), 0, 65534)
            uv_l.append(uq)
        if with_skin:
            sk = p.info.get("_skin")
            skn_l.append(np.tile(np.array([0, 0, 0, 0, 255, 0, 0, 0], np.uint8), (n, 1)) if sk is None else sk)
        if with_cor:
            c = p.info.get("_cor")
            cor_l.append(np.zeros((n, 3), np.float32) if c is None else c)
        if with_fib:
            f = p.info.get("_fib")
            fq = np.zeros((n, 4), np.int8)
            if f is None:
                fq[:, 1] = 127                         # no fibre data: world up, no tendon
            else:
                fq[:, :3] = _q_unit(f[:, :3], 127.0, np.int8)
                fq[:, 3] = np.clip(np.round(f[:, 3] * 127), 0, 127)
            fib_l.append(fq)
        if with_corr:
            cix_l.append(corr.add_part(p.info.get("_corr"), n))
        idx_l.append(p.indices.astype(np.uint32) + base)
        base += n
    pos = np.concatenate(pos_l)
    nrm = np.concatenate(nrm_l)
    idx = np.concatenate(idx_l)
    nv, ni = len(pos), len(idx)
    streams = {
        "pos": mo.encode_vertex_buffer(pos, nv, 8),
        "nrm": mo.encode_vertex_buffer(nrm, nv, 4),
    }
    delta_scale = 0.0
    if with_delta:
        d = np.concatenate(dlt_l)
        delta_scale = float(np.abs(d).max()) or 1e-6
        dq = np.zeros((nv, 4), dtype=np.int8)
        dq[:, :3] = _q_unit(d / delta_scale, 127.0, np.int8)
        streams["dlt"] = mo.encode_vertex_buffer(dq, nv, 4)
        streams["dnm"] = mo.encode_vertex_buffer(np.concatenate(dnm_l), nv, 4)
    delta_scale_neg = 0.0
    if with_neg:
        d = np.concatenate(dln_l)
        delta_scale_neg = float(np.abs(d).max()) or 1e-6
        dq = np.zeros((nv, 4), dtype=np.int8)
        dq[:, :3] = _q_unit(d / delta_scale_neg, 127.0, np.int8)
        streams["dln"] = mo.encode_vertex_buffer(dq, nv, 4)
    if with_uv:
        streams["uv"] = mo.encode_vertex_buffer(np.ascontiguousarray(np.concatenate(uv_l)), nv, 4)
    if with_skin:
        streams["skn"] = mo.encode_vertex_buffer(np.ascontiguousarray(np.concatenate(skn_l)), nv, 8)
    if with_fib:
        streams["fib"] = mo.encode_vertex_buffer(np.ascontiguousarray(np.concatenate(fib_l)), nv, 4)
    cor_scale = 0.0
    if with_cor:
        c = np.concatenate(cor_l)
        cor_scale = float(np.abs(c).max()) or 1e-6
        cq = np.zeros((nv, 4), np.int16)
        cq[:, :3] = np.round(c / cor_scale * 32767)
        streams["cor"] = mo.encode_vertex_buffer(cq, nv, 8)
    if with_corr:
        streams["cix"] = mo.encode_vertex_buffer(np.ascontiguousarray(np.concatenate(cix_l)), nv, 4)
    streams["idx"] = mo.encode_index_buffer(idx, ni, nv)
    layout, blob, off = {}, bytearray(), 0
    for k, b in streams.items():
        layout[k] = [off, len(b)]
        blob += b
        pad = (-len(blob)) % 4
        blob += b"\0" * pad
        off = len(blob)
    gz = gzip.compress(bytes(blob), compresslevel=9, mtime=0)
    path.write_bytes(gz)
    return {
        "vertexCount": nv,
        "indexCount": ni,
        "streams": layout,
        "bytes": len(blob),
        "gzipBytes": len(gz),
        "deltaScale": delta_scale,
        **({"deltaScaleNeg": delta_scale_neg} if with_neg else {}),
        **({"corScale": cor_scale} if with_cor else {}),
    }


def write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
