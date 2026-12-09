import test from 'node:test';
import assert from 'node:assert/strict';
import { benchmark, candidates } from '../server/tune.js';

test('benchmark discards warm-up and takes medians for different uncached prompts', async t => {
  const prompts = new Set();
  const speeds = [100, 10, 30, 20];
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    const body = JSON.parse(options.body);
    prompts.add(body.prompt);
    assert.equal(body.cache_prompt, false);
    const speed = speeds.shift();
    return Response.json({ timings: { predicted_n: body.n_predict, predicted_per_second: speed, prompt_per_second: speed * 2 } });
  });
  assert.deepEqual(await benchmark(new AbortController().signal), { decode: 20, prompt: 40 });
  assert.equal(prompts.size, 4);
});

test('full-GPU models skip expert-cache trials and retain the baseline first', () => {
  const choices = candidates({ threads: 8, mtp: false }, { cpuBytes: 0 });
  assert.deepEqual(choices[0], { threads: 8, mtp: false, moeCacheMiB: 0 });
  assert.ok(choices.every(c => !c.moeCacheMiB));
  assert.ok(choices.some(c => c.mtp));
});

test('prompt tuning compares unique microbatches against the current setting', () => {
  const choices = candidates({ ubatch: 128, ctx: 512 }, {}, 'prompt');
  assert.deepEqual(choices, [{ ubatch: 128 }, { ubatch: 32 }, { ubatch: 512 }]);
});

test('prompt trials measure uncached documents and leave room for the reply', async t => {
  const seen = new Set();
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    const { prompt, n_predict, cache_prompt } = JSON.parse(options.body);
    seen.add(prompt);
    assert.equal(cache_prompt, false);
    assert.equal(n_predict, 8);
    assert.ok(prompt.length > 512 && prompt.length + n_predict < 1024);
    return Response.json({ timings: { predicted_n: n_predict, predicted_per_second: 20, prompt_per_second: 100 } });
  });
  assert.deepEqual(await benchmark(new AbortController().signal, 'prompt', 1024), { decode: 20, prompt: 100 });
  assert.equal(seen.size, 4);
});

test('retuning a cached configuration also tries static layer placement', () => {
  const choices = candidates({ threads: 8, mtp: false, moeCacheMiB: 1024 }, { cpuBytes: 3 * 2 ** 30, cacheCapacityMiB: 1536 });
  assert.equal(choices[0].moeCacheMiB, 1024);
  assert.ok(choices.some(c => !c.moeCacheMiB && !c.mtp));
  assert.ok(choices.some(c => c.moeCacheMiB === 1536));
  assert.ok(choices.every(c => c.moeCacheMiB <= 1536));
});
