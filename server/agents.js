import fs from 'node:fs';
import path from 'node:path';
import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { MODEL_ALIAS as model } from './plan.js';

const exec = promisify(execFile);
const windows = process.platform === 'win32';
const powershell = windows && path.join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
export const agents = new Map([['claude', 'Claude Code'], ['pi', 'Pi'], ['qwen', 'Qwen Code'], ['opencode', 'OpenCode']]);

function executable(name) {
  for (const dir of (process.env.PATH || '').split(path.delimiter)) {
    if (!path.isAbsolute(dir)) continue;
    for (const ext of windows ? ['.exe', '.cmd', '.bat', '.ps1'] : ['']) {
      const file = path.join(dir, name + ext);
      try {
        fs.accessSync(file, fs.constants.X_OK);
        if (fs.statSync(file).isFile()) return file;
      } catch { /* try the next PATH entry */ }
    }
  }
}

export function agentProfile(id, port, ctx, openCodeMajor = 2) {
  const root = `http://127.0.0.1:${port}`, url = root + '/v1', key = 'qwenor-local';
  const output = Math.min(8192, Math.floor(ctx / 4));
  if (id === 'claude') return { args: ['--model', model], dirVariable: 'CLAUDE_CONFIG_DIR', env: {
    ANTHROPIC_BASE_URL: root, ANTHROPIC_API_KEY: key, ANTHROPIC_AUTH_TOKEN: '',
    ANTHROPIC_DEFAULT_HAIKU_MODEL: model, ANTHROPIC_DEFAULT_SONNET_MODEL: model, ANTHROPIC_DEFAULT_OPUS_MODEL: model,
    CLAUDE_CODE_SUBAGENT_MODEL: model, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: '1',
    CLAUDE_CODE_USE_BEDROCK: '0', CLAUDE_CODE_USE_VERTEX: '0', CLAUDE_CODE_USE_FOUNDRY: '0',
    CLAUDE_CODE_MAX_OUTPUT_TOKENS: String(output), CLAUDE_CODE_AUTO_COMPACT_WINDOW: String(ctx),
  } };
  if (id === 'qwen') return { args: ['--auth-type', 'openai', '--model', model, '--openai-base-url', url, '--openai-api-key', key], dirVariable: 'QWEN_HOME', env: {} };
  if (id === 'pi') return { args: ['--provider', 'qwenor', '--model', model], env: {}, dirVariable: 'PI_CODING_AGENT_DIR',
    file: 'models.json', config: { providers: { qwenor: { baseUrl: url, apiKey: key, api: 'openai-completions',
      models: [{ id: model, name: 'Qwenor', contextWindow: ctx, maxTokens: output }] } } } };
  if (id !== 'opencode') throw Error('Unknown agent.');
  const models = { [model]: { name: 'Qwenor', limit: { context: ctx, output } } };
  const settings = { baseURL: url, apiKey: key };
  const selected = 'qwenor/' + model;
  return { args: openCodeMajor >= 2 ? ['mini', '--standalone', '--model', selected] : ['--model', selected], env: {}, dirVariable: 'OPENCODE_CONFIG_DIR',
    file: 'opencode.json', config: { model: selected, ...(openCodeMajor >= 2
      ? { providers: { qwenor: { package: '@opencode/ai/providers/openai-compatible', settings, models } } }
      : { small_model: selected, provider: { qwenor: { npm: '@ai-sdk/openai-compatible', options: settings, models } } }) } };
}

const psQuote = (s) => "'" + s.replaceAll("'", "''") + "'";
const shQuote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";

async function openTerminal(bin, args, env, cwd) {
  if (windows) {
    const command = '& ' + [bin, ...args].map(psQuote).join(' ');
    const encoded = Buffer.from(command, 'utf16le').toString('base64');
    await exec(powershell, ['-NoProfile', '-NonInteractive', '-Command',
      `Start-Process -ErrorAction Stop -WorkingDirectory (Get-Location).Path -FilePath ${psQuote(powershell)} -ArgumentList '-NoLogo -NoProfile -EncodedCommand ${encoded}'`],
    { cwd, env, windowsHide: true });
    return;
  }
  if (process.platform === 'darwin') {
    // Terminal.app launches a new login shell. Pass the command as data to AppleScript.
    const overrides = Object.entries(env).filter(([k, v]) => process.env[k] !== v);
    const command = ['env', ...overrides.map(([k, v]) => k + '=' + v), bin, ...args].map(shQuote).join(' ');
    const script = 'on run argv\ntell application "Terminal"\nactivate\ndo script (item 1 of argv)\nend tell\nend run';
    await exec('/usr/bin/osascript', ['-e', script, `cd ${shQuote(cwd)} && exec ${command}`]);
    return;
  }
  const terminal = ['x-terminal-emulator', 'gnome-terminal', 'konsole', 'xterm'].map(executable).find(Boolean);
  if (!terminal || !(process.env.DISPLAY || process.env.WAYLAND_DISPLAY)) throw Error('Opening an agent requires a graphical terminal on the Qwenor host.');
  const flag = path.basename(terminal) === 'gnome-terminal' ? '--' : '-e';
  const child = spawn(terminal, [flag, bin, ...args], { cwd, env, detached: true, stdio: 'ignore' });
  await new Promise((resolve, reject) => { child.once('error', reject); child.once('spawn', resolve); });
  child.unref();
}

export async function connectAgent(id, { port, ctx, data, cwd }) {
  if (!agents.has(id)) throw Error('Unknown agent.');
  const bin = executable(id);
  if (!bin) throw Error(`Install ${agents.get(id)} and put ${id} on PATH, then connect again.`);
  if (!path.isAbsolute(cwd) || !fs.statSync(cwd, { throwIfNoEntry: false })?.isDirectory()) throw Error('Enter the absolute path to an existing project folder.');
  let major;
  if (id === 'opencode') {
    const result = windows
      ? await exec(powershell, ['-NoProfile', '-Command', `& ${psQuote(bin)} --version`], { windowsHide: true, timeout: 15000 })
      : await exec(bin, ['--version'], { timeout: 15000 });
    const version = /\b(?:v)?(\d+)\.\d+\./.exec(result.stdout);
    if (!version) throw Error('Could not determine the installed OpenCode version.');
    major = Number(version[1]);
  }
  const profile = agentProfile(id, port, ctx, major);
  const dir = path.resolve(data, 'agents', id, `${port}-${ctx}${major ? '-v' + major : ''}`);
  fs.mkdirSync(dir, { recursive: true });
  const env = { ...process.env, ...profile.env };
  if (profile.dirVariable) env[profile.dirVariable] = dir;
  if (id === 'qwen') {
    // Qwen warns about missing configuration on a new QWEN_HOME. It owns subsequent edits.
    try { fs.writeFileSync(path.join(dir, 'settings.json'), '{}\n', { flag: 'wx' }); }
    catch (err) { if (err.code !== 'EEXIST') throw err; }
  }
  if (profile.file) {
    fs.writeFileSync(path.join(dir, profile.file), JSON.stringify(profile.config, null, 2));
  }
  await openTerminal(bin, profile.args, env, cwd);
  return { message: `Opened ${agents.get(id)} in ${cwd}.` };
}
