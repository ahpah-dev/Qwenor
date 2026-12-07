// Engine panel: setup, VRAM plan, start/stop, benchmark, logs, downloads.
export const st = { engine: null, settings: null, gpu: null, hw: null, binary: null, models: [], downloads: [], plan: null };
const $ = (s) => document.querySelector(s);
const GB = (n) => (n / 2 ** 30).toFixed(1);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const subs = [];
export const onEngine = (fn) => subs.push(fn);
const emit = () => subs.forEach((f) => f());
let fast = false, open = false, logs = [], catalog = null, bench = '';

export async function api(url, method = 'GET', body) {
  const r = await fetch(url, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body && JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

export async function refresh() {
  try { Object.assign(st, await api('/api/state')); } catch { return; }
  emit();
  if (open && !['INPUT', 'SELECT'].includes(document.activeElement?.tagName)) draw();
  if (!fast && (st.downloads?.some((d) => d.state === 'running') || st.install?.state === 'running')) { fast = true; setTimeout(() => { fast = false; refresh(); }, 1500); }
}

const es = new EventSource('/api/engine/events');
es.addEventListener('init', (e) => { const j = JSON.parse(e.data); logs = j.logs; st.engine = { ...st.engine, ...j }; emit(); });
es.addEventListener('log', (e) => { logs.push(JSON.parse(e.data)); if (logs.length > 600) logs.shift(); const el = $('#logs'); if (el) { el.textContent = logs.slice(-200).join('\n'); el.scrollTop = 1e9; } });
es.addEventListener('status', (e) => { st.engine = { ...st.engine, ...JSON.parse(e.data) }; emit(); if (open) { draw(); refresh(); } });

export function openEngine() { open = true; $('#scrim').hidden = $('#drawer').hidden = false; draw(); refresh(); }
const close = () => { open = false; $('#scrim').hidden = $('#drawer').hidden = true; };
$('#scrim').onclick = close;
document.addEventListener('keydown', (e) => e.key === 'Escape' && close());

async function save(patch) {
  const r = await api('/api/settings', 'PUT', patch);
  st.settings = r.settings; st.plan = r.plan; draw();
}

const sel = (key, opts, cur) => `<select data-k="${key}">${opts.map(([v, l]) => `<option value="${v}" ${String(v) === String(cur) ? 'selected' : ''}>${l}</option>`).join('')}</select>`;

function draw() {
  const { engine: e, settings: s, gpu, plan: p, models } = st;
  if (!e || !s) return;
  const busy = e.status === 'starting' || e.status === 'stopping', ready = e.status === 'ready';
  const gUsed = gpu ? (gpu.used / gpu.total) * 100 : 0;
  const planOk = p && !p.error;
  const layers = planOk ? Array.from({ length: p.layers }, (_, i) => `<i class="${i >= p.nCpuMoe ? 'g' : ''}" title="Layer ${i + 1}: experts on ${i >= p.nCpuMoe ? 'GPU' : 'CPU'}"></i>`).join('') : '';
  $('#drawer').innerHTML = `
  <h2>Engine <button class="icon-btn" id="dClose"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></h2>
  <div class="card">
    <div class="row"><b>${gpu ? esc(gpu.name) : 'No NVIDIA GPU detected'}</b><span><span class="dot ${e.status}" style="display:inline-block"></span> ${e.status}</span></div>
    ${gpu ? `<div class="bar"><i style="width:${gUsed}%"></i></div><div class="row"><small>${GB(gpu.used)} / ${GB(gpu.total)} GB VRAM · ${gpu.util}% util · ${gpu.temp}°C</small><small>${GB(st.hw.ram)} GB RAM</small></div>` : ''}
    ${e.error ? `<div class="err-box">${esc(e.error)}</div>` : ''}
    <div class="btns">
      ${ready || busy ? `<button class="primary danger" id="stop" ${e.status === 'stopping' ? 'disabled' : ''}>Stop engine</button>` : `<button class="primary" id="start" ${!st.binary || !s.model ? 'disabled' : ''}>Start engine</button>`}
      ${ready ? '<button class="ghost" id="bench">Benchmark</button>' : ''}
    </div>
    ${bench ? `<div class="row"><small>${bench}</small></div>` : ''}
  </div>

  <h3>Setup</h3>
  <div class="card">
    <div class="row"><label>llama-server</label></div>
    <input type="text" id="bin" placeholder="auto (installed engine, then PATH)" value="${esc(s.llamaServer)}">
    ${installHtml()}
    <div class="row"><label>Model</label>${models.length ? sel('model', models.map((m) => [m.path, `${m.name} (${GB(m.size)} GB)`]), s.model) : '<small>No .gguf found in ./models</small>'}</div>
    <div class="btns">${Object.entries(st.variants || {}).map(([k, l]) => `<button class="ghost" data-v="${k}">Download ${l}…</button>`).join('')}</div>
    <div id="dlBox">${dlBox()}</div>
  </div>

  <h3>Performance</h3>
  <div class="card">
    <div class="row"><label>Context window</label>${sel('ctx', [8192, 16384, 32768, 65536, 131072, 262144].map((v) => [v, `${v / 1024}K`]), s.ctx)}</div>
    <div class="row"><label>KV cache type</label>${sel('kvType', [['f16', 'f16 (best quality)'], ['q8_0', 'q8_0 (recommended)'], ['q4_0', 'q4_0 (smallest)']], s.kvType)}</div>
    <div class="row"><label>MTP speculative decoding</label><input type="checkbox" data-k="mtp" ${s.mtp ? 'checked' : ''}></div>
    <div class="row"><small>MTP helps when experts sit on the GPU; with CPU offload it can be slower. Use Benchmark to compare.</small></div>
    <div class="row"><label>CPU threads <small>(0 = auto)</small></label><input type="number" data-k="threads" min="0" value="${s.threads}"></div>
    <div class="row"><label>VRAM safety margin (MiB)</label><input type="number" data-k="margin" min="0" step="64" value="${s.margin}"></div>
    <div class="row"><label>Experts on CPU (layers) <small>blank = auto</small></label><input type="number" data-k="cpuMoeOverride" min="0" value="${s.cpuMoeOverride ?? ''}"></div>
  </div>

  <h3>VRAM plan</h3>
  <div class="card">${!p ? '<small>Select a model to see the plan.</small>' : p.error ? `<div class="err-box">${esc(p.error)}</div>` : `
    <div class="layers">${layers}</div>
    <div class="legend"><span><b style="background:var(--brand)"></b>Experts on GPU: ${p.gpuLayers}</span><span><b style="background:var(--cpu)"></b>On CPU: ${p.nCpuMoe}</span></div>
    <div class="row"><small>GPU: ${GB(p.vram)} GB (dense ${GB(p.dense)} + KV ${GB(p.kv)} + experts ${GB(p.gpuLayers * p.perLayer)})</small><small>RAM: ${GB(p.cpuBytes)} GB</small></div>
    <div class="row"><small>Engram table ${GB(p.engram)} GB stays on SSD (lazy mmap).</small></div>
    ${p.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join('')}
    <details><summary style="cursor:pointer;color:var(--muted);font-size:13px">Command line</summary><div class="cmd">llama-server ${esc(p.args.join(' '))}</div></details>`}
  </div>

  <h3>Logs</h3>
  <div class="logs" id="logs">${esc(logs.slice(-200).join('\n'))}</div>`;
  $('#dClose').onclick = close;
  $('#start') && ($('#start').onclick = () => { logs = []; api('/api/engine/start', 'POST'); });
  $('#stop') && ($('#stop').onclick = () => api('/api/engine/stop', 'POST'));
  $('#bench') && ($('#bench').onclick = runBench);
  $('#install').onclick = () => api('/api/engine/install', 'POST').then(refresh);
  $('#bin').onchange = (ev) => save({ llamaServer: ev.target.value.trim() }).then(refresh);
  $('#dlBox').onclick = async (ev) => { const q = ev.target.dataset.q; if (q) { await api('/api/download', 'POST', { variant: catalog.variant, quant: q }); refresh(); } };
  $('#drawer').querySelectorAll('[data-v]').forEach((b) => (b.onclick = () => showCatalog(b.dataset.v)));
  $('#drawer').querySelectorAll('[data-k]').forEach((el) => (el.onchange = () => {
    const k = el.dataset.k, v = el.type === 'checkbox' ? el.checked : el.type === 'number' ? (el.value === '' ? null : +el.value) : el.value;
    save({ [k]: ['ctx', 'ubatch'].includes(k) ? +v : k === 'cpuMoeOverride' ? v : v ?? 0 });
  }));
  const L = $('#logs'); L.scrollTop = 1e9;
}

const installHtml = () => {
  const j = st.install || {}, running = j.state === 'running';
  const msg = running ? `${esc(j.step)}  ${GB(j.done)} / ${GB(j.total)} GB` : st.binary ? `Found: ${esc(st.binary)}` : '<span class="err">Not installed.</span>';
  return `<div class="row"><small>${msg}</small></div>${running ? `<div class="bar"><i style="width:${j.total ? (j.done / j.total) * 100 : 0}%"></i></div>` : ''}${j.error ? `<div class="err-box">${esc(j.error)}</div>` : ''}
    <div class="btns"><button class="ghost" id="install" ${running || e_busy() ? 'disabled' : ''}>${st.binary ? 'Update' : 'Install'} llama.cpp engine</button></div>`;
};
const e_busy = () => ['starting', 'ready', 'stopping'].includes(st.engine?.status);

const dlHtml = (dl) => dl.map((d) => `<div class="row"><small>${esc(d.repo.split('/')[1])} ${esc(d.quant)}: ${GB(d.done)} / ${GB(d.total)} GB</small></div><div class="bar"><i style="width:${d.total ? (d.done / d.total) * 100 : 0}%"></i></div>`).join('')
  + st.downloads.filter((d) => d.state === 'error').map((d) => `<div class="err-box">${esc(d.quant)}: ${esc(d.error)}</div>`).join('');

async function showCatalog(variant) {
  catalog = { loading: true };
  draw();
  try { catalog = { ...(await api(`/api/catalog?variant=${variant}`)), variant }; } catch (e) { catalog = { error: e.message }; }
  draw();
}

/** Catalog rows (with live progress) or plain active-download bars. State lives in module vars so the periodic redraw can't wipe it. */
function dlBox() {
  if (!catalog) return dlHtml(st.downloads.filter((d) => d.state === 'running'));
  if (catalog.loading) return '<small>Loading quants…</small>';
  if (catalog.error) return `<div class="err-box">${esc(catalog.error)}</div>`;
  // Recommend the largest quant whose CPU-side share fits ~80% of RAM.
  const vram = st.gpu?.total || 12 * 2 ** 30;
  const rec = catalog.quants.filter((q) => q.core && q.core - 0.8 * vram <= st.hw.ram * 0.65).sort((x, y) => y.core - x.core)[0]?.quant;
  return catalog.quants.map((q) => {
    const d = st.downloads.find((x) => x.quant === q.quant && x.repo === catalog.repo);
    const act = d?.state === 'running' ? dlHtml([d]) : d?.state === 'done' ? '<small>Downloaded</small>' : `<button class="ghost" data-q="${q.quant}">Download</button>`;
    return `<div class="row"><span>${esc(q.quant)} ${q.quant === rec ? '<b style="color:var(--ok)">· recommended</b>' : ''}<br><small>${q.size ? `${GB(q.core)} GB weights + ${GB(q.size - q.core)} GB SSD engram` : 'size unavailable'}</small></span><span style="min-width:150px">${act}</span></div>`;
  }).join('') + st.downloads.filter((d) => d.state === 'error').map((d) => `<div class="err-box">${esc(d.quant)}: ${esc(d.error)}</div>`).join('');
}

// Select a model as soon as its download finishes.
const applied = new Set();
onEngine(() => st.downloads.filter((d) => d.state === 'done' && d.path && !applied.has(d.path)).forEach((d) => { applied.add(d.path); save({ model: d.path }).then(refresh); }));

async function runBench() {
  bench = 'Running…'; draw();
  const r = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ effort: 'off', max_tokens: 200, messages: [{ role: 'user', content: 'Write a 150-word story about a robot learning to paint.' }] }) });
  const txt = await r.text();
  const line = txt.split('\n').reverse().find((l) => l.includes('"timings"'));
  const t = line && JSON.parse(line.slice(6)).timings;
  bench = t ? `Generation ${t.predicted_per_second.toFixed(1)} tok/s · Prompt ${t.prompt_per_second.toFixed(0)} tok/s` : 'Benchmark failed.';
  draw();
}
