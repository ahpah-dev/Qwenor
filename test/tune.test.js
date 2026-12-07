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

test('retuning a cached configuration also tries static layer placement', () => {
  const choices = candidates({ threads: 8, mtp: false, moeCacheMiB: 1024 }, { cpuBytes: 3 * 2 ** 30, cacheCapacityMiB: 1536 });
  assert.equal(choices[0].moeCacheMiB, 1024);
  assert.ok(choices.some(c => !c.moeCacheMiB && !c.mtp));
  assert.ok(choices.some(c => c.moeCacheMiB === 1536));
  assert.ok(choices.every(c => c.moeCacheMiB <= 1536));
});
