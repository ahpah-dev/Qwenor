// llama-server lifecycle, GPU stats, settings and model discovery.
import { spawn, execFile } from 'node:child_process';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inspectModel, plan, buildArgs } from './plan.js';

export const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
export const DATA = process.env.QWENOR_DATA || path.join(ROOT, 'data');
export const MODELS = process.env.QWENOR_MODELS || path.join(ROOT, 'models');
export const ENGINE = path.join(ROOT, 'engine');
export const LLAMA_PORT = +process.env.LLAMA_PORT || 8181;
fs.mkdirSync(DATA, { recursive: true });

const SETTINGS_FILE = path.join(DATA, 'settings.json');
const DEFAULTS = { llamaServer: process.env.LLAMA_SERVER || '', model: '', ctx: 32768, kvType: 'q8_0', ubatch: 512,
  margin: 768, threads: 0, mtp: false, cpuMoeOverride: null };

export const getSettings = () => {
  try { return { ...DEFAULTS, ...JSON.parse(fs.readFileSync(SETTINGS_FILE, 'utf8')) }; } catch { return { ...DEFAULTS }; }
};
export const saveSettings = (patch) => {
  const s = { ...getSettings(), ...patch };
  fs.writeFileSync(SETTINGS_FILE, JSON.stringify(s, null, 2));
  return s;
};

const run = (cmd, args) => new Promise((res) => execFile(cmd, args, { windowsHide: true, timeout: 8000 }, (e, out) => res(e ? '' : out)));

/** llama-server installed by Qwenor (./engine/<tag>/**). */
function installedBinary() {
  let tag; try { tag = fs.readFileSync(path.join(ENGINE, 'current'), 'utf8').trim(); } catch { return null; }
  const exe = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';
  const walk = (d, depth) => {
    let ents; try { ents = fs.readdirSync(d, { withFileTypes: true }); } catch { return null; }
    for (const x of ents) if (x.isFile() && x.name === exe) return path.join(d, x.name);
    for (const x of ents) if (x.isDirectory() && depth < 3) { const r = walk(path.join(d, x.name), depth + 1); if (r) return r; }
    return null;
  };
  return walk(path.join(ENGINE, tag), 0);
}

/** Resolve llama-server: explicit setting/env, then Qwenor's own install, then PATH. */
export async function findBinary(s = getSettings()) {
  if (s.llamaServer) return fs.existsSync(s.llamaServer) ? s.llamaServer : null;
  const own = installedBinary();
  if (own) return own;
  const out = await run(process.platform === 'win32' ? 'where' : 'which', ['llama-server']);
  return out.split(/\r?\n/)[0].trim() || null;
}

export async function gpuInfo() {
  const out = await run('nvidia-smi', ['--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits']);
  const r = out.split(/\r?\n/)[0]?.split(',').map((x) => x.trim());
  if (!r || r.length < 6) return null;
  const MiB = 1 << 20;
  return { name: r[0], total: +r[1] * MiB, used: +r[2] * MiB, free: +r[3] * MiB, util: +r[4], temp: +r[5] };
}

/** .gguf models (first shard only) under ./models and any QWENOR_MODELS dirs. */
export function listModels() {
  const out = [];
  const walk = (dir, depth) => {
    let ents; try { ents = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const e of ents) {
      const f = path.join(dir, e.name);
      if (e.isDirectory() && depth < 4) walk(f, depth + 1);
      else if (/\.gguf$/i.test(e.name) && !/mmproj|-0000[2-9]-of-|-000[1-9]\d-of-/i.test(e.name)) {
        const m = /^(.*)-00001-of-(\d{5})\.gguf$/i.exec(f);
        const size = m ? Array.from({ length: +m[2] }, (_, i) => { try { return fs.statSync(`${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[2]}.gguf`).size; } catch { return 0; } }).reduce((a, b) => a + b, 0) : fs.statSync(f).size;
        out.push({ path: f, name: e.name, size });
      }
    }
  };
  for (const d of [MODELS, ...(process.env.QWENOR_MODEL_DIRS || '').split(path.delimiter).filter(Boolean)]) walk(d, 0);
  return out;
}

export async function makePlan(s = getSettings()) {
  if (!s.model || !fs.existsSync(s.model)) return null;
  const gpu = (await gpuInfo()) || { free: 12 << 30, total: 12 << 30 };
  if (engine.status === 'ready' || engine.status === 'starting') gpu.free = gpu.total; // our own process holds VRAM: plan against the whole card
  const model = inspectModel(s.model);
  const p = plan(model, s, gpu);
  return { ...p, args: buildArgs(s.model, s, p, LLAMA_PORT), arch: model.arch };
}

class Engine extends EventEmitter {
  status = 'stopped'; error = ''; logs = []; proc = null; args = []; startedAt = 0;
  log(line) { this.logs.push(line); if (this.logs.length > 600) this.logs.shift(); this.emit('log', line); }
  set(status, error = '') { this.status = status; this.error = error; this.emit('status'); }

  async start() {
    if (this.proc) return;
    const s = getSettings();
    const bin = await findBinary(s);
    if (!bin) return this.set('error', 'llama-server not found. Set its path in Engine settings or add it to PATH.');
    let p;
    try { p = await makePlan(s); } catch (e) { return this.set('error', `Cannot read model: ${e.message}`); }
    if (!p) return this.set('error', 'Select a model first.');
    this.args = p.args; this.logs = []; this.startedAt = Date.now();
    this.set('starting');
    this.log(`$ ${bin} ${p.args.join(' ')}`);
    let proc;
    try { proc = this.proc = spawn(bin, p.args, { windowsHide: true, cwd: path.dirname(bin), env: { ...process.env, LD_LIBRARY_PATH: path.dirname(bin) }, shell: /\.(cmd|bat)$/i.test(bin) }); }
    catch (e) { return this.set('error', e.message); }
    const feed = (b) => b.toString().split(/\r?\n/).filter(Boolean).forEach((l) => this.log(l));
    proc.stdout.on('data', feed); proc.stderr.on('data', feed);
    proc.on('error', (e) => { this.proc = null; this.set('error', e.message); });
    proc.on('exit', (code) => {
      this.proc = null; clearInterval(this.poll);
      if (this.status !== 'stopped') this.set(this.status === 'stopping' ? 'stopped' : 'error', this.status === 'stopping' ? '' : `llama-server exited (code ${code}). See logs.`);
    });
    this.poll = setInterval(async () => {
      try {
        const r = await fetch(`http://127.0.0.1:${LLAMA_PORT}/health`);
        if (r.ok && this.status === 'starting') { clearInterval(this.poll); this.set('ready'); }
      } catch { /* still loading */ }
    }, 1000);
  }

  stop() {
    if (!this.proc) return this.set('stopped');
    clearInterval(this.poll); this.set('stopping');
    this.proc.kill();
  }

  snapshot() { return { status: this.status, error: this.error, args: this.args, startedAt: this.startedAt, pid: this.proc?.pid ?? null }; }
}
export const engine = new Engine();
process.on('exit', () => engine.proc?.kill());
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => process.exit(0));
export const hw = () => ({ ram: os.totalmem(), cpus: os.cpus().length });
