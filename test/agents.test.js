import test from 'node:test';
import assert from 'node:assert/strict';
import { agentProfile } from '../server/agents.js';
import { buildArgs, MODEL_ALIAS } from '../server/plan.js';

test('agents select the running model and the configured loopback port', () => {
  const root = 'http://127.0.0.1:17171';
  const args = buildArgs('model.gguf', { ctx: 8192 }, {}, 17171);
  assert.equal(args[args.indexOf('--alias') + 1], MODEL_ALIAS);
  const claude = agentProfile('claude', 17171, 8192);
  assert.deepEqual(claude.args, ['--model', MODEL_ALIAS]);
  assert.equal(claude.env.ANTHROPIC_BASE_URL, root);
  assert.equal(claude.env.ANTHROPIC_DEFAULT_HAIKU_MODEL, MODEL_ALIAS);
  const qwen = agentProfile('qwen', 17171, 8192);
  assert.equal(qwen.args[qwen.args.indexOf('--openai-base-url') + 1], root + '/v1');
  assert.equal(qwen.args[qwen.args.indexOf('--model') + 1], MODEL_ALIAS);
  const pi = agentProfile('pi', 17171, 8192).config.providers.qwenor;
  assert.equal(pi.baseUrl, root + '/v1');
  assert.equal(pi.models[0].contextWindow, 8192);
  assert.equal(pi.models[0].id, MODEL_ALIAS);
  for (const major of [1, 2]) {
    const { config } = agentProfile('opencode', 17171, 8192, major);
    const p = (config.providers || config.provider).qwenor;
    assert.equal(config.model, 'qwenor/' + MODEL_ALIAS);
    assert.equal((p.settings || p.options).baseURL, root + '/v1');
    assert.equal(p.models[MODEL_ALIAS].limit.context, 8192);
  }
  assert.throws(() => agentProfile('../other', 17171, 8192), /Unknown agent/);
});
