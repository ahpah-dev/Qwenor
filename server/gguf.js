// Minimal GGUF header reader: metadata + exact per-tensor byte sizes (from offsets).
import fs from 'node:fs';

const SCALAR = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

function parse(buf, fileSize) {
  let p = 0;
  const u32 = () => ((p += 4), buf.readUInt32LE(p - 4));
  const u64 = () => ((p += 8), Number(buf.readBigUInt64LE(p - 8)));
  const str = () => {
    const n = u64();
    if (p + n > buf.length) throw new RangeError('short');
    return buf.toString('utf8', p, (p += n));
  };
  const value = (t) => {
    if (t === 8) return str();
    if (t === 9) {
      const et = u32(), n = u64();
      if (et !== 8 && SCALAR[et]) { p += SCALAR[et] * n; if (p > buf.length) throw new RangeError('short'); return null; }
      const out = [];
      for (let i = 0; i < n; i++) { const v = value(et); if (n <= 64) out.push(v); }
      return n <= 64 ? out : null;
    }
    const s = SCALAR[t];
    if (!s) throw new Error(`bad gguf type ${t}`);
    const v = t === 6 ? buf.readFloatLE(p) : t === 12 ? buf.readDoubleLE(p) : s === 8 ? Number(buf.readBigUInt64LE(p)) : s === 4 ? buf.readUInt32LE(p) : s === 2 ? buf.readUInt16LE(p) : buf[p];
    p += s;
    return v;
  };
  if (buf.toString('latin1', 0, 4) !== 'GGUF') throw new Error('not a GGUF file');
  p = 4;
  u32(); // version
  const nTensors = u64(), nKv = u64();
  const meta = {};
  for (let i = 0; i < nKv; i++) { const k = str(); meta[k] = value(u32()); }
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(), nd = u32(), dims = [];
    for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(), offset = u64();
    tensors.push({ name, dims, type, offset });
  }
  const align = meta['general.alignment'] || 32;
  const dataStart = Math.ceil(p / align) * align;
  const sorted = [...tensors].sort((a, b) => a.offset - b.offset);
  sorted.forEach((t, i) => { t.bytes = (i + 1 < sorted.length ? sorted[i + 1].offset : fileSize - dataStart) - t.offset; });
  return { meta, tensors };
}

/** Read header of one GGUF file; grows the read window until the header fits. */
export function readGguf(file) {
  const size = fs.statSync(file).size;
  const fd = fs.openSync(file, 'r');
  try {
    for (let win = 16 << 20; ; win *= 2) {
      const buf = Buffer.alloc(Math.min(win, size));
      fs.readSync(fd, buf, 0, buf.length, 0);
      try { return { ...parse(buf, size), size }; }
      catch (e) { if (!(e instanceof RangeError) || buf.length >= size) throw e; }
    }
  } finally { fs.closeSync(fd); }
}

/** All shards of a split model (`-00001-of-00003.gguf`), or just the file. */
export function shardsOf(file) {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(file);
  if (!m) return [file];
  return Array.from({ length: +m[3] }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf`);
}
