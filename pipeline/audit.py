"""Audit of a BUILT model, exactly as the viewer shows it: decodes public/models/<id>/ (geometry,
muscularity morph, pose correctives, skinning with centres of rotation -- the vertex shader's
math) and reports, per pose, the structures that misbehave:
  sink : soft tissue going into bone (depth in the segment bone distance grids of collide.bin.gz),
         counting only vertices that were outside the bone at rest
  lift : tissue moving away from the skeleton compared with rest (ballooning, flaps)
  tear : mesh edges stretched far more than the part's own typical stretch (weight steps)
Also a rest-pose check: structures lying inside bone in the data itself.

Usage: python audit.py <model> [--m 0|1] [joint ...]
"""
from __future__ import annotations

import ctypes
import gzip
import json
import sys
from pathlib import Path

import meshoptimizer as mo
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skinning  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "public" / "models"
SOFT = {"muscular", "connective", "arterial", "venous", "nervous", "lymphatic"}


class Model:
    def __init__(self, mid: str):
        d = ROOT / mid
        self.man = json.loads((d / "manifest.json").read_text())
        self.rig = self.man["rig"]
        q = self.man["quant"]
        lo, ext = np.asarray(q["lo"]), q["extent"]
        self.parts = self.man["parts"]
        corr = self.rig.get("corr")
        self.ctex = None
        if corr:
            raw = gzip.decompress((d / corr["file"]).read_bytes())
            self.ctex = np.frombuffer(raw, np.float16).reshape(-1, 4).astype(np.float64)
        self.sys = {}
        for s in self.man["systems"]:
            blob = gzip.decompress((d / s["file"]).read_bytes())
            st = s["streams"]
            n = s["vertexCount"]

            def dec(k, size, dt):
                o, l = st[k]
                raw = np.zeros(n * size, np.uint8)
                src = np.frombuffer(blob[o:o + l], np.uint8)
                rc = mo.decoder.lib.meshopt_decodeVertexBuffer(
                    raw.ctypes.data_as(ctypes.c_void_p), n, size,
                    src.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), len(src))
                assert rc == 0, f"decode {k}: {rc}"
                return raw.view(dt).reshape(n, -1)
            pos = dec("pos", 8, np.uint16)
            out = {"x": lo + pos[:, :3].astype(np.float64) * ext / 65535.0, "pid": pos[:, 3].astype(int)}
            o, l = st["idx"]
            out["idx"] = mo.decode_index_buffer(s["indexCount"], 4, blob[o:o + l]).reshape(-1, 3).astype(np.int64)
            if "dlt" in st:
                out["dlt"] = dec("dlt", 4, np.int8)[:, :3] / 127.0 * s["deltaScale"]
            if "skn" in st:
                out["skn"] = dec("skn", 8, np.uint8)
            if "cor" in st:
                out["cor"] = dec("cor", 8, np.int16)[:, :3] / 32767.0 * s["corScale"]
            if "cix" in st:
                out["cix"] = dec("cix", 4, np.uint32)[:, 0].astype(np.int64)
            self.sys[s["id"]] = out
        self._bone_grids(d)

    # --- bone distance grids (collide.bin.gz): per segment, rest frame, inside < 0
    def _bone_grids(self, d: Path):
        c = self.rig.get("collide")
        self.grids = []
        if not c:
            return
        data = gzip.decompress((d / c["file"]).read_bytes())
        g = np.frombuffer(data[:c["gridBytes"]], np.int8)
        for gd in c["grids"]:
            dims = np.asarray(gd["dims"])
            arr = g[gd["offset"]:gd["offset"] + dims.prod()].reshape(dims).astype(np.float64) * c["unit"]
            self.grids.append((gd["seg"], np.asarray(gd["origin"]), c["step"], arr))

    def bone_depth(self, y: np.ndarray, Rm, T) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (m) to the nearest posed bone (trilinear in the grids), and its segment."""
        best = np.full(len(y), 1.0)
        seg = np.full(len(y), -1)
        for s, org, step, arr in self.grids:
            loc = np.einsum("ji,nj->ni", Rm[s], y - T[s])          # R^T (y - T)
            f = (loc - org) / step
            dims = np.asarray(arr.shape)
            ok = ((f >= 0) & (f < dims - 1)).all(1)
            if not ok.any():
                continue
            ff = f[ok]
            i0 = np.floor(ff).astype(int)
            t = ff - i0
            v = 0.0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                        v = v + w * arr[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
            idx = np.nonzero(ok)[0]
            better = v < best[idx]
            best[idx[better]] = v[better]
            seg[idx[better]] = s
        return np.minimum(best, 0.03), seg            # the grids only reach 3 cm out

    def dof_state(self, pose: dict) -> dict[int, tuple[int, int, float]]:
        out = {}
        for d in self.rig.get("corr", {}).get("dofs", []):
            deg = pose.get(f"{d['joint']}/{d['dof']}", 0.0)
            pts = sorted([(0.0, 0)] + [(a, i + 1) for i, a in enumerate(d["angles"])])
            lo = hi = pts[0]
            f = 0.0
            if deg >= pts[-1][0]:
                lo = hi = pts[-1]
            elif deg > pts[0][0]:
                for a, b in zip(pts, pts[1:]):
                    if a[0] <= deg <= b[0]:
                        lo, hi, f = a, b, (deg - a[0]) / max(b[0] - a[0], 1e-6)
                        break
            out[d["g"]] = (lo[1], hi[1], f)
        return out

    def posed(self, sid: str, pose: dict, m: float = 0.0) -> np.ndarray:
        s = self.sys[sid]
        x0 = s["x"]
        p = x0.copy()
        if m and "dlt" in s:
            p += s["dlt"] * m
        if "cix" in s and self.ctex is not None and pose:
            st = self.dof_state(pose)
            C = self.ctex
            v = np.nonzero(s["cix"])[0]
            ptr = s["cix"][v].copy()
            nb = (C[ptr, 0] + 0.5).astype(int)
            ptr += 1
            LO = np.zeros(4096, int); HI = np.zeros(4096, int); F = np.zeros(4096)
            for g, (lo, hi, f) in st.items():
                LO[g], HI[g], F[g] = lo, hi, f
            for b_ in range(4):
                act = nb > b_
                if not act.any():
                    break
                pa = ptr[act]
                g = (C[pa, 0] + 0.5).astype(int)
                K = (C[pa, 1] + 0.5).astype(int)
                lo, hi, f = LO[g], HI[g], F[g][:, None]
                dl = np.where((lo > 0)[:, None], C[pa + lo, :3], 0.0)
                dh = np.where((hi > 0)[:, None], C[pa + hi, :3], 0.0)
                p[v[act]] += (1 - f) * dl + f * dh
                ptr[act] = pa + 1 + K
        if "skn" not in s or not pose:
            return p
        Rm, T = skinning.segment_transforms(self.rig, pose)
        # the shader: the centre is taken from the rest position (before morph and correctives)
        Rv, tv = skinning.vertex_transforms(s["skn"], Rm, T, s.get("cor"), x0)
        return skinning.apply(Rv, tv, p)


def part_slices(model: Model):
    """{part index: (system id, vertex indices, triangles local)}"""
    out = {}
    for sid, s in model.sys.items():
        pid = s["pid"]
        order = np.argsort(pid, kind="stable")
        bounds = np.searchsorted(pid[order], np.arange(pid.max() + 2))
        tri_pid = pid[s["idx"][:, 0]]
        torder = np.argsort(tri_pid, kind="stable")
        tb = np.searchsorted(tri_pid[torder], np.arange(pid.max() + 2))
        for k in np.unique(pid):
            v = order[bounds[k]:bounds[k + 1]]
            t = s["idx"][torder[tb[k]:tb[k + 1]]]
            out[int(k)] = (sid, v, t)
    return out


def main():
    args = sys.argv[1:]
    mid = args.pop(0)
    m = 0.0
    if "--m" in args:
        i = args.index("--m")
        m = float(args[i + 1])
        del args[i:i + 2]
    if "--json" in args:
        i = args.index("--json")
        del args[i:i + 2]
    joints = args or None
    model = Model(mid)
    parts = model.parts
    sl = part_slices(model)
    soft_sys = [s for s in model.sys if s in SOFT]
    # rest pose: tissue inside bone in the data (or after the morph)
    print(f"== {mid}  muscularity {m}")
    Rm0, T0 = skinning.segment_transforms(model.rig, {})
    rest = {}
    for sid in soft_sys:
        y = model.posed(sid, {}, m)
        rest[sid] = (y, *model.bone_depth(y, Rm0, T0))
    print("-- rest pose: structures with > 15% of vertices > 2 mm inside bone")
    for k, (sid, v, t) in sorted(sl.items()):
        if sid not in rest or len(v) < 10:
            continue
        dep = rest[sid][1][v]
        frac = (dep < -0.002).mean()
        if frac > 0.15:
            print(f"   {parts[k]['name'][:50]:50s} {sid:10s} {frac:4.0%} inside, deepest {-dep.min()*1000:.0f} mm")
    # poses
    record: dict = {}
    for j in model.rig["joints"]:
        if j["id"].endswith(".R") or (joints and not any(j["id"].startswith(q) for q in joints)):
            continue
        for d in j["dofs"]:
            for a in sorted({d["min"], d["max"], *np.round(np.linspace(d["min"], d["max"], 6))}):
                if abs(a) < 1:
                    continue
                pose = {f"{j['id']}/{d['id']}": float(a)}
                Rm, T = skinning.segment_transforms(model.rig, pose)
                rows = []
                for sid in soft_sys:
                    y = model.posed(sid, pose, m)
                    y0, dep0, _ = rest[sid]
                    dep, seg = model.bone_depth(y, Rm, T)
                    moved = np.linalg.norm(y - y0, axis=1) > 1e-4
                    if not moved.any():
                        continue
                    for k in np.unique(model.sys[sid]["pid"][moved]):
                        sid_, v, t = sl[int(k)]
                        sink = np.where(dep0[v] > -0.001, -dep[v], 0)       # new depth into bone
                        lift = (dep[v] - dep0[v]) * (dep0[v] < 0.03)           # m, near-bone tissue only
                        if len(t):
                            e = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]
                            l0 = np.linalg.norm(y0[e[:, 0]] - y0[e[:, 1]], axis=1)
                            l1 = np.linalg.norm(y[e[:, 0]] - y[e[:, 1]], axis=1)
                            r = l1 / np.maximum(l0, 1.5e-3)
                            tear = float(np.percentile(r, 99.9) / max(np.median(l1 / np.maximum(l0, 1e-6)), 0.5))
                        else:
                            tear = 1.0
                        s99 = float(np.percentile(sink, 98)) * 1000
                        l99 = float(np.percentile(lift, 99)) * 1000
                        n3 = int((r > 3).sum()) if len(t) else 0
                        record.setdefault(f"{j['id']}/{d['id']} {a:+.0f}", {})[parts[int(k)]["name"]] = \
                            [round(s99, 1), round(l99, 1), round(tear, 2), n3]
                        if s99 > 3 or l99 > 25 or tear > 4:
                            rows.append((max(s99 / 3, l99 / 25, tear / 4), parts[int(k)]["name"], s99, l99, tear))
                rows.sort(reverse=True)
                print(f"{j['id']}/{d['id']} {a:+4.0f}: {len(rows)} flagged" +
                      "".join(f"\n     {n[:44]:44s} sink {s:4.0f}mm  lift {l:4.0f}mm  tear {tr:4.1f}" for _, n, s, l, tr in rows[:8]),
                      flush=True)
    if "--json" in sys.argv:
        import json
        out = sys.argv[sys.argv.index("--json") + 1]
        Path(out).write_text(json.dumps(record))
        print("metrics (sink p98 mm, lift p99 mm, tear ratio, edges > 3x) per pose and structure:", out)


if __name__ == "__main__":
    main()
