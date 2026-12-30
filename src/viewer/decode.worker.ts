/// <reference lib="webworker" />
// Fetch + gunzip + meshopt-decode one system file off the main thread.
// The decoded typed arrays are transferred (zero-copy) back to the main thread.
import { MeshoptDecoder } from 'meshoptimizer/decoder';
import type { DecodedSystem, SystemEntry } from '../types';

interface Job {
  jobId: number;
  url: string;
  system: SystemEntry;
}

self.onmessage = async (ev: MessageEvent<Job>) => {
  const { jobId, url, system } = ev.data;
  try {
    await MeshoptDecoder.ready;
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status} for ${url}`);
    // read it in chunks, telling the page how far the download is (a phone can take a while)
    // a server may send the file gzip-encoded: the browser then unzips it and we count unzipped bytes
    const encoded = !!res.headers.get('content-encoding');
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    let last = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      const now = performance.now();
      if (now - last > 100) {
        last = now;
        (self as unknown as Worker).postMessage({ jobId, progress: loaded, encoded });
      }
    }
    (self as unknown as Worker).postMessage({ jobId, progress: loaded, encoded });
    const raw = new Uint8Array(loaded);
    let at = 0;
    for (const c of chunks) {
      raw.set(c, at);
      at += c.length;
    }
    // Some servers transparently decompress; detect by gzip magic bytes.
    const bytes =
      raw[0] === 0x1f && raw[1] === 0x8b
        ? new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
        : raw;
    const n = system.vertexCount;
    const seg = (k: keyof SystemEntry['streams']) => {
      const s = system.streams[k]!;
      return bytes.subarray(s[0], s[0] + s[1]);
    };
    const pos = new Uint16Array(n * 4);
    MeshoptDecoder.decodeVertexBuffer(new Uint8Array(pos.buffer), n, 8, seg('pos'));
    const nrm = new Int8Array(n * 4);
    MeshoptDecoder.decodeVertexBuffer(new Uint8Array(nrm.buffer), n, 4, seg('nrm'));
    const idx = new Uint32Array(system.indexCount);
    MeshoptDecoder.decodeIndexBuffer(new Uint8Array(idx.buffer), system.indexCount, 4, seg('idx'));
    const out: DecodedSystem = { pos, nrm, idx };
    const transfer: ArrayBuffer[] = [pos.buffer, nrm.buffer, idx.buffer];
    if (system.streams.dlt && system.streams.dnm) {
      const dlt = new Int8Array(n * 4);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(dlt.buffer), n, 4, seg('dlt'));
      const dnm = new Int8Array(n * 4);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(dnm.buffer), n, 4, seg('dnm'));
      out.dlt = dlt;
      out.dnm = dnm;
      transfer.push(dlt.buffer, dnm.buffer);
    }
    for (const k of ['dln', 'fib'] as const) {
      if (!system.streams[k]) continue;
      const a = new Int8Array(n * 4);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(a.buffer), n, 4, seg(k));
      out[k] = a;
      transfer.push(a.buffer);
    }
    if (system.streams.skn) {
      const a = new Uint8Array(n * 8);
      MeshoptDecoder.decodeVertexBuffer(a, n, 8, seg('skn'));
      out.skn = a;
      transfer.push(a.buffer);
    }
    if (system.streams.cor) {
      const a = new Int16Array(n * 4);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(a.buffer), n, 8, seg('cor'));
      out.cor = a;
      transfer.push(a.buffer);
    }
    if (system.streams.cix) {
      const a = new Uint32Array(n);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(a.buffer), n, 4, seg('cix'));
      out.cix = a;
      transfer.push(a.buffer);
    }
    if (system.streams.uv) {
      const a = new Uint16Array(n * 2);
      MeshoptDecoder.decodeVertexBuffer(new Uint8Array(a.buffer), n, 4, seg('uv'));
      out.uv = a;
      transfer.push(a.buffer);
    }
    (self as unknown as Worker).postMessage({ jobId, ok: true, data: out }, transfer);
  } catch (e) {
    (self as unknown as Worker).postMessage({ jobId, ok: false, error: String(e) });
  }
};
