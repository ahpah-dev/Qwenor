import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { readGguf } from '../server/gguf.js';
import { inspectModel, plan, buildArgs } from '../server/plan.js';
import { makeGguf } from './fixture.js';


const f = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'qwenor-')), 'm.gguf');
makeGguf(f);

test('reads metadata and exact tensor sizes', () => {
  const g = readGguf(f);
  assert.equal(g.meta['qwen4.block_count'], 8);
  assert.equal(g.tensors.find((x) => x.name === 'blk.0.ffn_down_exps.weight').bytes, 1024);
});

test('reads across GGUF header windows and skips large tokenizer arrays', () => {
  const file = path.join(path.dirname(f), 'vocab.gguf');
  const token = 'x'.repeat(300_000);
  makeGguf(file, { vocabulary: [token, 'end'] });
  assert.deepEqual(readGguf(file).meta['tokenizer.ggml.tokens'], [token, 'end']);
  makeGguf(file, { vocabulary: [token, ...Array(64).fill('end')] });
  const g = readGguf(file);
  assert.equal(g.meta['tokenizer.ggml.tokens'], null);
  assert.equal(g.meta['general.architecture'], 'qwen4');
  assert.deepEqual(g.tensors, readGguf(f).tensors);
  fs.truncateSync(file, 2048);
  assert.throws(() => readGguf(file), /Truncated GGUF header/);
});

test('classifies experts, dense, engram and KV', () => {
  const m = inspectModel(f);
  assert.equal(m.blocks, 8);
  assert.equal(m.expertByLayer.size, 8);
  assert.equal(m.engram, 4096);
  assert.equal(m.dense, 320 + 4 * 64);
  assert.equal(m.kvPerToken, 16);
});

test('planner offloads fewer experts as VRAM shrinks and honors overrides', () => {
  const m = inspectModel(f);
  const s = { ctx: 1024, kvType: 'q8_0', ubatch: 512, margin: 0, threads: 4, mtp: false, cpuMoeOverride: null };
  const MiB = 1 << 20;
  const big = plan(m, s, { free: 10000 * MiB, total: 10000 * MiB });
  const small = plan(m, s, { free: 400 * MiB + 4000, total: 10000 * MiB });
  assert.equal(big.nCpuMoe, 0);
  assert.ok(small.nCpuMoe > 0 && small.nCpuMoe <= 8);
  assert.equal(plan(m, { ...s, cpuMoeOverride: 5 }, { free: 1e12, total: 1e12 }).gpuLayers, 3);
  const args = buildArgs('m.gguf', s, small, 8181);
  assert.deepEqual(args.slice(args.indexOf('--n-cpu-moe'), args.indexOf('--n-cpu-moe') + 2), ['--n-cpu-moe', String(small.nCpuMoe)]);
  assert.ok(!args.includes('--spec-type'));
  assert.ok(buildArgs('m.gguf', { ...s, mtp: true }, small, 1).includes('draft-mtp'));
});

test('budgets the GPU expert cache after fitting the exact resident layers', () => {
  const MiB = 2 ** 20;
  const model = { blocks: 4, dense: 0, engram: 0, kvPerToken: 0, expertByLayer: new Map([[0, 120*MiB], [2, 60*MiB], [3, 80*MiB]]) };
  const settings = { ctx: 8192, margin: 0, ubatch: 512, kvType: 'q8_0', moeCacheMiB: 80 };
  const gpu = { free: (560 + 190) * MiB };
  const p = plan(model, settings, gpu);
  assert.equal(p.nCpuMoe, 3);
  assert.equal(p.gpuExpertBytes / MiB, 80);
  assert.equal(p.cpuBytes / MiB, 180);
  assert.equal(p.moeCacheMiB, 80);
  assert.ok(p.vram <= gpu.free);
  const args = buildArgs(f, settings, p, 8123);
  assert.equal(args[args.indexOf('--moe-cache-mib') + 1], '80');
  assert.equal(args[args.indexOf('--load-mode') + 1], 'auto');
  const full = plan(model, settings, { free: 4096 * MiB });
  assert.equal(full.nCpuMoe, 0);
  assert.equal(full.moeCacheMiB, 0);
  const forced = plan(model, { ...settings, cpuMoeOverride: 1 }, gpu);
  assert.equal(forced.moeCacheMiB, 50);
  assert.equal(forced.cacheCapacityMiB, 50);
  const cpuOnly = plan(model, { ...settings, cpuMoeOverride: 4, moeCacheMiB: 0 }, gpu);
  assert.equal(cpuOnly.cacheCapacityMiB, 190);
});

test('reuses GGUF metadata until the file changes', () => {
  const before = inspectModel(f);
  assert.equal(inspectModel(f), before);
  fs.appendFileSync(f, Buffer.alloc(32));
  assert.equal(inspectModel(f).engram, before.engram + 32);
});
