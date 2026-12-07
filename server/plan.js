// VRAM planner: decides how many MoE layers keep experts on the GPU, and builds llama-server args.
import os from 'node:os';
import { readGguf, shardsOf } from './gguf.js';

const MiB = 1 << 20;
export const KV_BYTES = { f16: 2, q8_0: 34 / 32, q4_0: 18 / 32 };
const EXPERT = /^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps\./;
const ENGRAM = /per_layer_token_embd|engram|ngram/;

/** Sum tensor bytes by role across all shards of a model. */
export function inspectModel(file) {
  const m = { blocks: 0, expertByLayer: new Map(), dense: 0, engram: 0, kvPerToken: 0, arch: '', ctxMax: 0 };
  shardsOf(file).forEach((f, i) => {
    const g = readGguf(f);
    if (i === 0) {
      m.arch = g.meta['general.architecture'];
      m.blocks = g.meta[`${m.arch}.block_count`] || 0;
      m.ctxMax = g.meta[`${m.arch}.context_length`] || 0;
    }
    for (const t of g.tensors) {
      const e = EXPERT.exec(t.name);
      if (e) m.expertByLayer.set(+e[1], (m.expertByLayer.get(+e[1]) || 0) + t.bytes);
      else if (ENGRAM.test(t.name)) m.engram += t.bytes;
      else m.dense += t.bytes;
      if (/^blk\.\d+\.attn_[kv]\.weight$/.test(t.name)) m.kvPerToken += t.dims[1]; // elements per token per layer
    }
  });
  if (!m.kvPerToken) m.kvPerToken = 1024 * 10; // fused-QKV fallback: assume Qwen4's 10 attention layers
  return m;
}

/** @param s settings {ctx, kvType, margin, ubatch, cpuMoeOverride} @param gpu {free,total} bytes */
export function plan(model, s, gpu, ram = os.totalmem()) {
  const experts = [...model.expertByLayer.values()];
  const L = model.blocks || experts.length;
  const perLayer = experts.length ? experts.reduce((a, b) => a + b, 0) / experts.length : 0;
  const kv = Math.ceil(model.kvPerToken * KV_BYTES[s.kvType] * s.ctx * 1.1) + 160 * MiB; // +10% indexer, +recurrent state
  const compute = (150 + (s.ubatch / 512) * 250) * MiB;
  const budget = gpu.free - s.margin * MiB - compute - model.dense - kv;
  const auto = perLayer ? Math.min(L, Math.max(0, L - Math.floor(budget / perLayer))) : 0;
  const nCpuMoe = s.cpuMoeOverride ?? auto;
  const gpuLayers = L - nCpuMoe;
  const vram = model.dense + kv + compute + gpuLayers * perLayer;
  const cpuBytes = nCpuMoe * perLayer;
  const warnings = [];
  if (budget < 0) warnings.push('Dense weights + KV cache alone exceed free VRAM. Lower the context or close GPU apps.');
  if (cpuBytes > ram * 0.8) warnings.push(`CPU-side experts (${(cpuBytes / 2 ** 30).toFixed(1)} GB) exceed ~80% of RAM; expect SSD paging. Use a smaller quant.`);
  return { layers: L, nCpuMoe, gpuLayers, perLayer, kv, vram, cpuBytes, dense: model.dense, engram: model.engram, warnings };
}

/** Physical-core estimate (assumes SMT) used for -t. */
export const defaultThreads = () => Math.max(1, Math.floor(os.cpus().length / 2));

export function buildArgs(file, s, p, port) {
  const a = ['-m', file, '--host', '127.0.0.1', '--port', String(port), '-c', String(s.ctx), '-ngl', '99',
    '--n-cpu-moe', String(p.nCpuMoe), '-fa', 'on', '-ctk', s.kvType, '-ctv', s.kvType, '-b', '2048', '-ub', String(s.ubatch),
    '-t', String(s.threads || defaultThreads()), '-np', '1', '--jinja', '--no-webui',
    '--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU'];
  if (s.mtp) a.push('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2');
  return a;
}
