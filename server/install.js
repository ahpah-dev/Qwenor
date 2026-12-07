// Installs a prebuilt llama.cpp (CUDA on NVIDIA) into ./engine from the newest GitHub release.
import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { ENGINE, engine, gpuInfo } from './engine.js';

export const job = { state: 'idle', step: '', done: 0, total: 0, error: '', version: '' };
const API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8';
const headers = { 'User-Agent': 'Qwenor', ...(process.env.GITHUB_TOKEN && { Authorization: `Bearer ${process.env.GITHUB_TOKEN}` }) };

/** Asset names (one release) to fetch for this machine: [main archive, optional CUDA runtime archive]. */
export function pickAssets(names, { platform = process.platform, arch = process.arch, nvidia = false } = {}) {
  const find = (re) => names.find((n) => re.test(n));
  let main, rt;
  if (platform === 'win32' && arch === 'x64') {
    main = find(nvidia ? /^llama-.*-bin-win-cuda-13\.5-x64\.zip$/ : /^llama-.*-bin-win-vulkan-x64\.zip$/);
    rt = nvidia && find(/^cudart-llama-bin-win-cuda-13\.5-x64\.zip$/);
  } else if (platform === 'linux' && arch === 'x64') {
    main = find(nvidia ? /^llama-.*-bin-ubuntu-cuda-13\.5-x64\.tar\.gz$/ : /^llama-.*-bin-ubuntu-vulkan-x64\.tar\.gz$/);
    rt = nvidia && find(/^cudart-llama-.*-bin-ubuntu-cuda-13\.5-x64\.tar\.gz$/);
  } else if (platform === 'darwin') main = find(new RegExp(`^llama-.*-bin-macos-${arch === 'arm64' ? 'arm64' : 'x64'}\\.tar\\.gz$`));
  return [main, rt].filter(Boolean);
}

// Windows ships bsdtar (reads .zip); Git-for-Windows' GNU tar on PATH does not.
const TAR = process.platform === 'win32' ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar';
const untar = (file, dir) => new Promise((res, rej) => execFile(TAR, ['-xf', file, '-C', dir], { windowsHide: true }, (e, _o, err) => (e ? rej(new Error(`extract failed: ${err || e.message}`)) : res())));

export function install() {
  if (job.state === 'running') return;
  if (engine.proc) { job.error = 'Stop the engine before updating it.'; return; }
  Object.assign(job, { state: 'running', step: 'Finding latest llama.cpp release', done: 0, total: 0, error: '' });
  (async () => {
    const r = await fetch(API, { headers });
    if (!r.ok) throw new Error(`GitHub API ${r.status}`);
    const nvidia = !!(await gpuInfo());
    let pick;
    for (const rel of await r.json()) {
      const assets = pickAssets(rel.assets.map((a) => a.name), { nvidia });
      if (assets.length) { pick = { tag: rel.tag_name, list: assets.map((n) => rel.assets.find((a) => a.name === n)) }; break; }
    }
    if (!pick) throw new Error('No prebuilt llama.cpp for this platform. Build it from source and set the llama-server path.');
    job.total = pick.list.reduce((a, f) => a + f.size, 0);
    const dir = path.join(ENGINE, pick.tag), tmp = path.join(ENGINE, '.download');
    fs.mkdirSync(tmp, { recursive: true }); fs.mkdirSync(dir, { recursive: true });
    for (const a of pick.list) {
      job.step = `Downloading ${a.name}`;
      const dl = await fetch(a.browser_download_url, { headers });
      if (!dl.ok) throw new Error(`HTTP ${dl.status} for ${a.name}`);
      const body = Readable.fromWeb(dl.body);
      body.on('data', (c) => { job.done += c.length; });
      const file = path.join(tmp, a.name);
      await pipeline(body, fs.createWriteStream(file));
      job.step = `Extracting ${a.name}`;
      await untar(file, dir);
    }
    fs.writeFileSync(path.join(ENGINE, 'current'), pick.tag);
    for (const d of fs.readdirSync(ENGINE)) if (d !== pick.tag && d !== 'current') fs.rmSync(path.join(ENGINE, d), { recursive: true, force: true });
    Object.assign(job, { state: 'done', step: '', version: pick.tag });
  })().catch((e) => Object.assign(job, { state: 'error', error: e.message, step: '' }));
}
