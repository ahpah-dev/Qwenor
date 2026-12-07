// Minimal GGUF header reader: metadata + exact per-tensor byte sizes (from offsets).
import fs from 'node:fs';

const SCALAR = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

function parse(fd, fileSize) {
  const window = Buffer.allocUnsafe(Math.min(fileSize, 256 * 1024));
  let buf = window, start = 0, end = 0, p = 0;
  // Keep one header window. Large skipped arrays can jump straight to the next field.
  const take = (n) => {
    if (n > fileSize - p) throw new RangeError('Truncated GGUF header');
    if (p + n > end) {
      start = p;
      buf = n > window.length ? Buffer.allocUnsafe(n) : window;
      const length = Math.min(buf.length, fileSize - start);
      let read = 0;
      while (read < length) {
        const bytes = fs.readSync(fd, buf, read, length - read, start + read);
        if (!bytes) throw new RangeError('Truncated GGUF header');
        read += bytes;
      }
      end = start + read;
    }
    const offset = p - start;
    p += n;
    return offset;
  };
  const u32 = () => { const at = take(4); return buf.readUInt32LE(at); };
  const u64 = () => {
    const at = take(8);
    return buf.readUInt32LE(at) + buf.readUInt32LE(at + 4) * 2 ** 32;
  };
  const skip = (n) => {
    if (n > fileSize - p) throw new RangeError('Truncated GGUF header');
    p += n;
  };
  const str = () => {
    const n = u64(), at = take(n);
    return buf.toString('utf8', at, at + n);
  };
  const value = (t) => {
    if (t === 8) return str();
    if (t === 9) {
      const et = u32(), n = u64();
      if (SCALAR[et]) { skip(SCALAR[et] * n); return null; }
      if (et === 8 && n > 64) {
        for (let i = 0; i < n; i++) skip(u64());
        return null;
      }
      const out = [];
      for (let i = 0; i < n; i++) { const v = value(et); if (n <= 64) out.push(v); }
      return n <= 64 ? out : null;
    }
    const s = SCALAR[t];
    if (!s) throw new Error(`bad gguf type ${t}`);
    const at = take(s);
    return t === 6 ? buf.readFloatLE(at) : t === 12 ? buf.readDoubleLE(at) : s === 8 ? Number(buf.readBigUInt64LE(at)) : s === 4 ? buf.readUInt32LE(at) : s === 2 ? buf.readUInt16LE(at) : buf[at];
  };
  if (u32() !== 0x46554747) throw new Error('not a GGUF file');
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

/** Read one shard's metadata and tensor directory without loading its weights. */
export function readGguf(file) {
  const fd = fs.openSync(file, 'r');
  try {
    const size = fs.fstatSync(fd).size;
    return { ...parse(fd, size), size };
  } finally { fs.closeSync(fd); }
}

/** All shards of a split model (`-00001-of-00003.gguf`), or just the file. */
export function shardsOf(file) {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(file);
  if (!m) return [file];
  return Array.from({ length: +m[3] }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf`);
}
