import { setTimeout as delay } from 'node:timers/promises';
import { engine, getSettings, LLAMA_PORT, makePlan, saveSettings } from './engine.js';
import { defaultThreads } from './plan.js';

export const tuning = { running: false, step: '', results: [], message: '' };
let controller;
const prompts = [
  'Write a practical explanation of how a hash table handles collisions. Include a short example.',
  'Write a JavaScript function that groups a list of books by author. Explain how to handle missing authors.',
  'Explain how an operating system decides which memory pages to keep. Use an example.',
  'Sketch a test plan for a text editor with multi-level undo and autosave. Include edge cases.',
];
const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];

// Each trial processes the same four documents, with a different prefix per sample.
const documents = prompts.map((question, i) => question + '\n' + Array.from({ length: 48 }, (_, j) =>
  `Section ${i * 48 + j + 1}. ${prompts[(i + j) % prompts.length]}`).join('\n'));

async function measurePrompt(prompt, signal, tokens) {
  const request = new AbortController();
  const cancel = () => request.abort(signal.reason);
  signal.throwIfAborted();
  signal.addEventListener('abort', cancel, { once: true });
  const timer = setTimeout(() => request.abort(new Error('Benchmark request timed out.')), 180000);
  try {
    const res = await fetch(`http://127.0.0.1:${LLAMA_PORT}/completion`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, n_predict: tokens, ignore_eos: true, temperature: 0, seed: 42, cache_prompt: false }),
      signal: request.signal,
    });
    if (!res.ok) throw Error(`llama-server benchmark returned HTTP ${res.status}.`);
    const { timings: t } = await res.json();
    if (t?.predicted_n !== tokens || !(t.predicted_per_second > 0) || !(t.prompt_per_second > 0)) throw Error('Engine returned incomplete benchmark timings.');
    return t;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
  }
}

export async function benchmark(signal, metric = 'decode', ctx = 32768) {
  const samples = [];
  const prefill = metric === 'prompt';
  // These documents are ASCII. One byte per token is a conservative context bound.
  const inputs = prefill ? documents.map(doc => doc.slice(0, Math.max(1, ctx - 16))) : prompts;
  for (const [i, prompt] of inputs.entries()) {
    const timings = await measurePrompt(prompt, signal, prefill ? 8 : 64);
    if (i) samples.push(timings);
  }
  return { decode: median(samples.map(t => t.predicted_per_second)), prompt: median(samples.map(t => t.prompt_per_second)) };
}

export function candidates(s, plan, metric = 'decode') {
  if (metric === 'prompt') {
    const sizes = [s.ubatch, ...[32, 128, 512, 1024].filter(n => n <= s.ctx)];
    return [...new Set(sizes)].map(ubatch => ({ ubatch }));
  }
  const threads = s.threads || defaultThreads();
  const base = { threads: s.threads, moeCacheMiB: s.moeCacheMiB || 0, mtp: s.mtp };
  const choices = [base, { ...base, threads: Math.max(1, Math.floor(threads / 2)) }];
  if (plan.cpuBytes > 0) {
    if (base.moeCacheMiB) choices.push({ threads: 0, moeCacheMiB: 0, mtp: false });
    const available = plan.cacheCapacityMiB;
    for (const size of [1024, 3072, 6144, Math.floor(available / 256) * 256]) {
      if (size > 0 && size <= available)
        choices.push({ ...base, threads: Math.min(8, threads), moeCacheMiB: size, mtp: false });
    }
  }
  choices.push({ ...base, mtp: !s.mtp });
  return choices.filter((v, i) => choices.findIndex(c => JSON.stringify(c) === JSON.stringify(v)) === i);
}

async function waitUntil(predicate, ms, signal) {
  const until = Date.now() + ms;
  while (!predicate()) {
    if (Date.now() >= until) throw Error('Timed out waiting for llama-server.');
    await delay(200, undefined, { signal });
  }
}

async function tune(s, signal, metric) {
  const initial = await makePlan(s);
  if (!initial) throw Error('Select a model first.');
  const trials = candidates(s, initial, metric);
  const firstPass = trials.length;
  let best, bestCached;
  for (const [i, patch] of trials.entries()) {
    signal.throwIfAborted();
    const label = metric === 'prompt' ? `Microbatch ${patch.ubatch}` :
      `${patch.threads || defaultThreads()} threads · ${patch.moeCacheMiB} MiB cache · MTP ${patch.mtp ? 'on' : 'off'}`;
    tuning.step = `Trial ${i + 1}/${trials.length} · ${label}`;
    try {
      await engine.start({ ...s, ...patch });
      await waitUntil(() => engine.status !== 'starting', 300000, signal);
      if (engine.status !== 'ready') throw Error(engine.error || 'Engine did not start.');
      const result = { label, ...await benchmark(signal, metric, s.ctx) };
      tuning.results.push(result);
      if (!best || result[metric] > best[metric]) best = { ...result, patch };
      if (patch.moeCacheMiB && (!bestCached || result.decode > bestCached.decode)) bestCached = { ...result, patch };
    } catch (err) {
      signal.throwIfAborted();
      tuning.results.push({ label, error: err.message });
      if (i === 0) throw err;
    } finally {
      engine.stop();
      await waitUntil(() => !engine.proc, 30000);
    }
    if (i + 1 === firstPass && bestCached) {
      const combined = { ...bestCached.patch, mtp: !bestCached.patch.mtp };
      if (!trials.some(c => JSON.stringify(c) === JSON.stringify(combined))) trials.push(combined);
    }
  }
  signal.throwIfAborted();
  const base = tuning.results[0][metric];
  const name = metric === 'prompt' ? 'Prompt processing' : 'Generation';
  if (best[metric] > base * 1.03) {
    saveSettings(best.patch);
    tuning.message = `Saved ${best.label}. ${name} improved from ${base.toFixed(1)} to ${best[metric].toFixed(1)} tok/s.`;
  } else tuning.message = `Kept current settings. ${name} baseline ${base.toFixed(1)} tok/s. No trial improved it by over 3%.`;
}

export function startTuning(metric = 'decode') {
  if (tuning.running || engine.proc || engine.status === 'starting') throw Error('Stop the engine before tuning.');
  controller = new AbortController();
  const { signal } = controller;
  Object.assign(tuning, { running: true, step: 'Planning trials…', results: [], message: '' });
  tune(getSettings(), signal, metric).catch(err => { tuning.message = signal.aborted ? 'Tuning cancelled.' : err.message; })
    .finally(() => { tuning.running = false; tuning.step = ''; });
}

export function cancelTuning() { controller?.abort(); }
