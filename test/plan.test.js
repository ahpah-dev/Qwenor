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
