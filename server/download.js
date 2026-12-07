// Hugging Face GGUF downloads with resume and progress.
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { MODELS } from './engine.js';

export const VARIANTS = {
  standard: { label: 'Qwen4-35B-A3B', repo: 'unsloth/Qwen4-35B-A3B-GGUF', quants: ['UD-IQ3_S', 'UD-Q3_K_XL', 'UD-Q4_K_M', 'UD-Q4_K_XL', 'UD-Q5_K_M'] },
  uncensored: { label: 'Qwen4-35B-A3B Uncensored', repo: 'SC117/Qwen4-35B-A3B-abliterated-UD-GGUF', quants: ['UD-Q2_K_XL', 'UD-Q3_K_XL', 'UD-IQ4_XS', 'UD-Q4_K_M'] },
};
const variant = (v) => VARIANTS[v] || VARIANTS.standard;
const hdrs = () => (process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {});
const jobs = new Map();
const cache = {};

async function files(repo, quant) {
  const r = await fetch(`https://huggingface.co/api/models/${repo}/tree/main/${quant}`, { headers: hdrs() });
  if (!r.ok) throw new Error(`HF tree ${quant}: ${r.status}`);
  return (await r.json()).filter((f) => f.type === 'file' && f.path.endsWith('.gguf'));
}

/** Quant list with sizes. Last shard is the SSD-resident engram table (not counted as "core"). */
export async function catalog(v) {
  const { repo, quants } = variant(v);
  if (cache[repo]) return cache[repo];
  const out = [];
  for (const q of quants) {
    try {
      const fs_ = await files(repo, q);
      const size = fs_.reduce((a, f) => a + f.size, 0);
      const core = fs_.slice(0, -1).reduce((a, f) => a + f.size, 0) || size;
      out.push({ quant: q, size, core });
    } catch { out.push({ quant: q, size: 0, core: 0 }); }
  }
  if (out.some((o) => o.size)) cache[repo] = out;
  return out;
}

export function download(v, quant) {
  const { repo, quants } = variant(v);
  if (!quants.includes(quant)) throw new Error('Unknown quant');
  const key = `${repo}:${quant}`;
  if (jobs.get(key)?.state === 'running') return;
  const job = { repo, quant, state: 'running', done: 0, total: 0, error: '', path: '' };
  jobs.set(key, job);
  (async () => {
    const list = await files(repo, quant);
    job.total = list.reduce((a, f) => a + f.size, 0);
    const dir = path.join(MODELS, repo.split("/")[1], quant);
    fs.mkdirSync(dir, { recursive: true });
    for (const f of list) {
      const dest = path.join(dir, path.basename(f.path));
      const have = fs.existsSync(dest) ? fs.statSync(dest).size : 0;
      if (have === f.size) { job.done += f.size; continue; }
      const r = await fetch(`https://huggingface.co/${repo}/resolve/main/${f.path}`, { headers: { ...hdrs(), ...(have ? { Range: `bytes=${have}-` } : {}) } });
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
