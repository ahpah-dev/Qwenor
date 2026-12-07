// Hugging Face GGUF downloads with resume and progress.
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { MODELS } from './engine.js';

export const REPO = 'unsloth/Qwen4-35B-A3B-GGUF';
export const QUANTS = ['UD-IQ3_S', 'UD-Q3_K_XL', 'UD-Q4_K_M', 'UD-Q4_K_XL', 'UD-Q5_K_M'];
const hdrs = () => (process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {});
const jobs = new Map();
let cache;

async function files(quant) {
  const r = await fetch(`https://huggingface.co/api/models/${REPO}/tree/main/${quant}`, { headers: hdrs() });
  if (!r.ok) throw new Error(`HF tree ${quant}: ${r.status}`);
  return (await r.json()).filter((f) => f.type === 'file' && f.path.endsWith('.gguf'));
}

/** Quant list with sizes. Last shard is the SSD-resident engram table (not counted as "core"). */
export async function catalog() {
  if (cache) return cache;
  const out = [];
  for (const q of QUANTS) {
    try {
      const fs_ = await files(q);
      const size = fs_.reduce((a, f) => a + f.size, 0);
      const core = fs_.slice(0, -1).reduce((a, f) => a + f.size, 0) || size;
      out.push({ quant: q, size, core });
    } catch { out.push({ quant: q, size: 0, core: 0 }); }
  }
  if (out.some((o) => o.size)) cache = out;
  return out;
}

export function download(quant) {
  if (!QUANTS.includes(quant)) throw new Error('Unknown quant');
  if (jobs.get(quant)?.state === 'running') return;
  const job = { quant, state: 'running', done: 0, total: 0, error: '', path: '' };
  jobs.set(quant, job);
  (async () => {
    const list = await files(quant);
    job.total = list.reduce((a, f) => a + f.size, 0);
    const dir = path.join(MODELS, 'Qwen4-35B-A3B-GGUF', quant);
    fs.mkdirSync(dir, { recursive: true });
    for (const f of list) {
      const dest = path.join(dir, path.basename(f.path));
      const have = fs.existsSync(dest) ? fs.statSync(dest).size : 0;
      if (have === f.size) { job.done += f.size; continue; }
      const r = await fetch(`https://huggingface.co/${REPO}/resolve/main/${f.path}`, { headers: { ...hdrs(), ...(have ? { Range: `bytes=${have}-` } : {}) } });
      if (!r.ok && r.status !== 206) throw new Error(`HTTP ${r.status} for ${f.path}`);
      const resumed = r.status === 206;
      job.done += resumed ? have : 0;
      const body = Readable.fromWeb(r.body);
      body.on('data', (c) => { job.done += c.length; });
      await pipeline(body, fs.createWriteStream(dest, { flags: resumed ? 'a' : 'w' }));
      if (!/-0000[2-9]-of-/.test(dest)) job.path = dest;
    }
    job.state = 'done';
  })().catch((e) => { job.state = 'error'; job.error = e.message; });
}

export const downloads = () => [...jobs.values()];
