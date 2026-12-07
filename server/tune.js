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

async function measurePrompt(prompt, signal) {
  const request = new AbortController();
  const cancel = () => request.abort(signal.reason);
  signal.throwIfAborted();
  signal.addEventListener('abort', cancel, { once: true });
  const timer = setTimeout(() => request.abort(new Error('Benchmark request timed out.')), 180000);
  try {
    const res = await fetch(`http://127.0.0.1:${LLAMA_PORT}/completion`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, n_predict: 64, ignore_eos: true, temperature: 0, seed: 42, cache_prompt: false }),
      signal: request.signal,
    });
    if (!res.ok) throw Error(`llama-server benchmark returned HTTP ${res.status}.`);
    const { timings: t } = await res.json();
    if (t?.predicted_n !== 64 || !(t.predicted_per_second > 0) || !(t.prompt_per_second > 0)) throw Error('Engine returned incomplete benchmark timings.');
    return t;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
  }
}

export async function benchmark(signal) {
  const samples = [];
  for (const [i, prompt] of prompts.entries()) {
    const timings = await measurePrompt(prompt, signal);
    if (i) samples.push(timings);
  }
  return { decode: median(samples.map(t => t.predicted_per_second)), prompt: median(samples.map(t => t.prompt_per_second)) };
}

export function candidates(s, plan) {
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

async function tune(s, signal) {
  const initial = await makePlan(s);
  if (!initial) throw Error('Select a model first.');
  const trials = candidates(s, initial);
  const firstPass = trials.length;
  let best, bestCached;
  for (const [i, patch] of trials.entries()) {
    signal.throwIfAborted();
    const label = `${patch.threads || defaultThreads()} threads · ${patch.moeCacheMiB} MiB cache · MTP ${patch.mtp ? 'on' : 'off'}`;
    tuning.step = `Trial ${i + 1}/${trials.length} · ${label}`;
    try {
      await engine.start({ ...s, ...patch });
      await waitUntil(() => engine.status !== 'starting', 300000, signal);
      if (engine.status !== 'ready') throw Error(engine.error || 'Engine did not start.');
      const result = { label, ...await benchmark(signal) };
      tuning.results.push(result);
      if (!best || result.decode > best.decode) best = { ...result, patch };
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
  const base = tuning.results[0].decode;
  if (best.decode > base * 1.03) {
    saveSettings(best.patch);
    tuning.message = `Saved ${best.label}. Generation improved from ${base.toFixed(1)} to ${best.decode.toFixed(1)} tok/s.`;
  } else tuning.message = `Kept current settings. Baseline ${base.toFixed(1)} tok/s. No trial improved it by over 3%.`;
}

export function startTuning() {
  if (tuning.running || engine.proc || engine.status === 'starting') throw Error('Stop the engine before tuning.');
  controller = new AbortController();
  const { signal } = controller;
  Object.assign(tuning, { running: true, step: 'Planning trials…', results: [], message: '' });
  tune(getSettings(), signal).catch(err => { tuning.message = signal.aborted ? 'Tuning cancelled.' : err.message; })
    .finally(() => { tuning.running = false; tuning.step = ''; });
}

export function cancelTuning() { controller?.abort(); }
