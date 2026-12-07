import express from 'express';
import path from 'node:path';
import { Readable } from 'node:stream';
import { ROOT, LLAMA_PORT, engine, getSettings, saveSettings, findBinary, gpuInfo, listModels, makePlan, hw } from './engine.js';
import { install, job as installJob } from './install.js';
import { catalog, download, downloads, VARIANTS } from './download.js';
import { listChats, getChat, saveChat, deleteChat } from './store.js';

const PORT = +process.env.PORT || 3000;
const app = express();
app.use(express.json({ limit: '25mb' }));

// The API can spawn processes: only answer our own origin (blocks DNS-rebinding and cross-site POSTs).
app.use((req, res, next) => {
  const host = req.headers.host || '';
  const ok = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(host) && (!req.headers.origin || new URL(req.headers.origin).host === host);
  ok ? next() : res.status(403).json({ error: 'forbidden origin' });
});

const wrap = (fn) => async (req, res) => {
  try { res.json(await fn(req)); } catch (e) { res.status(500).json({ error: e.message }); }
};
const safePlan = async (s) => { try { return await makePlan(s); } catch (e) { return { error: e.message }; } };

app.get('/api/state', wrap(async () => {
  const s = getSettings();
  const models = listModels();
  if (!models.some((m) => m.path === s.model) && models.length) saveSettings({ model: (s.model = models[0].path) });
  return { engine: engine.snapshot(), settings: s, gpu: await gpuInfo(), hw: hw(), binary: await findBinary(s), models, downloads: downloads(), install: installJob, plan: await safePlan(s), variants: Object.fromEntries(Object.entries(VARIANTS).map(([k, v]) => [k, v.label])) };
}));
app.put('/api/settings', wrap(async (req) => {
  const s = saveSettings(req.body);
  return { settings: s, plan: await safePlan(s) };
}));
app.post('/api/engine/start', wrap(async () => { engine.start(); return {}; }));
app.post('/api/engine/install', wrap(async () => { install(); return {}; }));
app.post('/api/engine/stop', wrap(async () => { engine.stop(); return {}; }));
app.get('/api/engine/events', (req, res) => {
  res.set({ 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
  const send = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);
  send('init', { logs: engine.logs, ...engine.snapshot() });
  const onLog = (l) => send('log', l), onStatus = () => send('status', engine.snapshot());
  engine.on('log', onLog); engine.on('status', onStatus);
  req.on('close', () => { engine.off('log', onLog); engine.off('status', onStatus); });
});

app.get('/api/catalog', wrap(async (req) => ({ repo: (VARIANTS[req.query.variant] || VARIANTS.standard).repo, quants: await catalog(req.query.variant) })));
app.post('/api/download', wrap(async (req) => { download(req.body.variant, req.body.quant); return {}; }));

app.get('/api/chats', wrap(async () => listChats()));
app.get('/api/chats/:id', wrap(async (req) => getChat(req.params.id)));
app.put('/api/chats/:id', wrap(async (req) => { saveChat(req.params.id, req.body); return {}; }));
app.delete('/api/chats/:id', wrap(async (req) => { deleteChat(req.params.id); return {}; }));

// Qwen4 recommended sampling: thinking vs non-thinking.
const SAMPLING = {
  think: { temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0, presence_penalty: 0 },
  fast: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0, presence_penalty: 1.5 },
};

app.post('/api/chat', async (req, res) => {
  if (engine.status !== 'ready') return res.status(409).json({ error: 'Engine is not running. Start it from the Engine panel.' });
  const { messages, effort = 'high', max_tokens } = req.body;
  const think = effort !== 'off';
  const body = {
    model: 'qwen4-35b-a3b', messages, stream: true, stream_options: { include_usage: true }, max_tokens,
    ...(think ? SAMPLING.think : SAMPLING.fast),
    chat_template_kwargs: { enable_thinking: think, ...(think && { reasoning_effort: effort }) },
  };
  const ac = new AbortController();
  res.on('close', () => ac.abort());
  try {
    const up = await fetch(`http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ac.signal });
    res.status(up.status).set('Content-Type', up.headers.get('content-type') || 'text/event-stream');
    Readable.fromWeb(up.body).on('error', () => res.end()).pipe(res);
  } catch (e) {
    if (!res.headersSent) res.status(502).json({ error: e.message });
  }
});

app.use('/vendor/marked.js', express.static(path.join(ROOT, 'node_modules/marked/lib/marked.esm.js')));
app.use('/vendor/purify.js', express.static(path.join(ROOT, 'node_modules/dompurify/dist/purify.es.mjs')));
app.use('/vendor/hljs.js', express.static(path.join(ROOT, 'node_modules/@highlightjs/cdn-assets/es/highlight.min.js')));
app.use('/assets', express.static(path.join(ROOT, 'assets')));
app.use(express.static(path.join(ROOT, 'web')));

app.listen(PORT, '127.0.0.1', () => {
  console.log(`Qwenor running at http://localhost:${PORT}`);
  findBinary().then((b) => { if (!b) { console.log('llama-server not found: installing llama.cpp into ./engine ...'); install(); } });
});
