import fs from 'node:fs';

const str = (s) => { const b = Buffer.from(s); const l = Buffer.alloc(8); l.writeBigUInt64LE(BigInt(b.length)); return Buffer.concat([l, b]); };
const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };

/** Synthetic GGUF: 8 layers, 1000-byte experts/layer, attn on layers 3 and 7 (kv dims 4+4). */
export function makeGguf(file, { vocabulary } = {}) {
  const t = [];
  let off = 0;
  const add = (name, dims, bytes) => { t.push({ name, dims, off, bytes }); off += Math.ceil(bytes / 32) * 32; };
  add('token_embd.weight', [8, 10], 320);
  for (let i = 0; i < 8; i++) {
    add(`blk.${i}.ffn_down_exps.weight`, [4, 4, 4], 1024);
    if (i % 4 === 3) { add(`blk.${i}.attn_k.weight`, [8, 4], 64); add(`blk.${i}.attn_v.weight`, [8, 4], 64); }
  }
  add('per_layer_token_embd.weight', [8, 100], 4096);
  const kv = [['general.architecture', 8, str('qwen4')], ['qwen4.block_count', 4, u32(8)]];
  if (vocabulary) kv.unshift(['tokenizer.ggml.tokens', 9, Buffer.concat([u32(8), u64(vocabulary.length), ...vocabulary.map(str)])]);
  const head = [Buffer.from('GGUF'), u32(3), u64(t.length), u64(kv.length)];
  for (const [k, ty, v] of kv) head.push(str(k), u32(ty), v);
  for (const x of t) head.push(str(x.name), u32(x.dims.length), ...x.dims.map(u64), u32(0), u64(x.off));
  const h = Buffer.concat(head);
  const start = Math.ceil(h.length / 32) * 32;
  fs.writeFileSync(file, Buffer.concat([h, Buffer.alloc(start - h.length), Buffer.alloc(off)]));
}

