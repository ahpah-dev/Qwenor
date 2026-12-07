import test from 'node:test';
import assert from 'node:assert/strict';
import { pickAssets } from '../server/install.js';

const names = ['cudart-llama-bin-win-cuda-12.4-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip', 'cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz',
  'llama-b1-bin-win-cuda-12.4-x64.zip', 'llama-b1-bin-win-cuda-13.5-x64.zip', 'llama-b1-bin-win-cuda-13.5-arm64.zip', 'llama-b1-bin-win-vulkan-x64.zip',
  'llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz', 'llama-b1-bin-ubuntu-vulkan-x64.tar.gz', 'llama-b1-bin-macos-arm64.tar.gz', 'llama-b1-ui.tar.gz'];

test('picks CUDA 13.5 + runtime for NVIDIA (Blackwell needs >= 12.8)', () => {
  assert.deepEqual(pickAssets(names, { platform: 'win32', arch: 'x64', nvidia: true }), ['llama-b1-bin-win-cuda-13.5-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip']);
  assert.deepEqual(pickAssets(names, { platform: 'linux', arch: 'x64', nvidia: true }), ['llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz', 'cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz']);
});
test('falls back to Vulkan without NVIDIA, Metal on Mac, nothing on unsupported', () => {
  assert.deepEqual(pickAssets(names, { platform: 'win32', arch: 'x64' }), ['llama-b1-bin-win-vulkan-x64.zip']);
  assert.deepEqual(pickAssets(names, { platform: 'darwin', arch: 'arm64' }), ['llama-b1-bin-macos-arm64.tar.gz']);
  assert.deepEqual(pickAssets(names, { platform: 'freebsd', arch: 'x64' }), []);
});
