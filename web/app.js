import { marked } from 'marked';
import DOMPurify from 'dompurify';
import hljs from 'hljs';
import { api, st, refresh, openEngine, onEngine } from './engine.js';

const $ = (s) => document.querySelector(s);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const ICON = {
  copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
  redo: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 15-6.7L21 8M21 3v5h-5M21 12a9 9 0 0 1-15 6.7L3 16M3 21v-5h5"/></svg>',
  bulb: '<svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.4 1 2.5h6c0-1.1.3-1.8 1-2.5A6 6 0 0 0 12 3z"/></svg>',
  x: '<svg viewBox="0 0 24 24" style="width:15px"><path d="M6 6l12 12M18 6 6 18"/></svg>',
};

marked.use({ renderer: { code(a, b) {
  const text = typeof a === 'object' ? a.text : a, lang = (typeof a === 'object' ? a.lang : b) || '';
  const l = hljs.getLanguage(lang) ? lang : '';
  const html = l ? hljs.highlight(text, { language: l }).value : esc(text);
  return `<div class="codeblock"><div class="codehead"><span>${esc(lang || 'text')}</span><button data-copy>Copy</button></div><pre><code>${html}</code></pre></div>`;
} } });
const md = (s) => DOMPurify.sanitize(marked.parse(s || ''), { ADD_ATTR: ['data-copy'] });

// ---- state
const EFFORTS = [['off', 'Off', 'Fastest. No thinking.'], ['low', 'Low', 'Minimal thinking.'], ['high', 'High', 'Default for most tasks.'], ['xhigh', 'X-High', 'Hardest problems.']];
let effort = localStorage.effort || 'high';
let chat = { id: '', title: '', messages: [] };
let ctl = null;
const id = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

// ---- theme
const setTheme = (t) => { document.documentElement.dataset.theme = t; localStorage.theme = t; };
setTheme(localStorage.theme || (matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light'));
$('#themeBtn').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
$('#menuBtn').onclick = () => document.body.classList.toggle('nav');

// ---- sidebar history
async function loadHistory() {
  const list = await api('/api/chats');
  const day = 864e5, now = Date.now();
  const bucket = (t) => (now - t < day ? 'Today' : now - t < 2 * day ? 'Yesterday' : now - t < 7 * day ? 'Previous 7 days' : 'Older');
  let last = '', html = '';
  for (const c of list) {
    const b = bucket(c.updatedAt);
    if (b !== last) { html += `<div class="grp">${b}</div>`; last = b; }
    html += `<div class="item ${c.id === chat.id ? 'on' : ''}" data-id="${c.id}"><span>${esc(c.title || 'New chat')}</span><button class="del" data-del="${c.id}" title="Delete">${ICON.x}</button></div>`;
  }
  $('#history').innerHTML = html;
}
$('#history').onclick = async (e) => {
  const del = e.target.closest('[data-del]');
  if (del) { await api(`/api/chats/${del.dataset.del}`, 'DELETE'); if (del.dataset.del === chat.id) newChat(); return loadHistory(); }
  const it = e.target.closest('.item');
  if (it) { chat = await api(`/api/chats/${it.dataset.id}`); document.body.classList.remove('nav'); render(); loadHistory(); }
};
function newChat() { ctl?.abort(); chat = { id: id(), title: '', messages: [] }; render(); loadHistory(); $('#input').focus(); }
$('#newChat').onclick = newChat;

// ---- rendering
function msgEl(m, i) {
  const el = document.createElement('div');
  el.className = `msg ${m.role}`; el.dataset.i = i;
  if (m.role === 'user') { el.innerHTML = '<div class="body"></div>'; el.firstChild.textContent = m.content; return el; }
  el.innerHTML = `<img class="av" src="/assets/logo.svg" alt=""><div class="body"></div>`;
  paint(m, el, false);
  return el;
}
function paint(m, el, live) {
  const b = el.querySelector('.body');
  const t = m.thinkSecs != null ? `Thought for ${m.thinkSecs}s` : 'Thinking…';
  const think = m.reasoning ? `<details class="think ${live && m.content === '' ? 'live' : ''}" ${live && m.content === '' ? 'open' : ''}><summary>${ICON.bulb}${t}</summary><div class="tbody"></div></details>` : '';
  const open = b.querySelector('details')?.open;
  b.innerHTML = `${think}<div class="md ${live ? 'cursor' : ''}">${md(m.content)}</div>${m.error ? `<div class="err">${esc(m.error)}</div>` : ''}${live ? '' : acts(m)}`;
  if (m.reasoning) { b.querySelector('.tbody').textContent = m.reasoning; if (open != null) b.querySelector('details').open = open; }
}
const acts = (m) => `<div class="acts"><button data-act="copy">${ICON.copy}Copy</button><button data-act="redo">${ICON.redo}Regenerate</button>${m.stats ? `<span class="stat">${m.stats}</span>` : ''}</div>`;

function render() {
  document.body.classList.toggle('empty', !chat.messages.length);
  const th = $('#thread'); th.replaceChildren(...chat.messages.map(msgEl));
  $('#scroll').scrollTop = 1e9;
}
$('#thread').onclick = (e) => {
  const cp = e.target.closest('[data-copy]');
  if (cp) { navigator.clipboard.writeText(cp.closest('.codeblock').querySelector('code').innerText); cp.textContent = 'Copied'; setTimeout(() => (cp.textContent = 'Copy'), 1200); return; }
  const a = e.target.closest('[data-act]'); if (!a) return;
  const i = +a.closest('.msg').dataset.i;
  if (a.dataset.act === 'copy') navigator.clipboard.writeText(chat.messages[i].content);
  else { chat.messages.length = i; respond(); }
};

// ---- streaming
async function respond() {
  const m = { role: 'assistant', content: '', reasoning: '' };
  chat.messages.push(m); render();
  const el = $('#thread').lastChild;
  setBusy(true);
  ctl = new AbortController();
  let raf = 0, t0 = 0;
  const flush = () => { raf = 0; paint(m, el, true); $('#scroll').scrollTop = 1e9; };
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: ctl.signal,
      body: JSON.stringify({ effort, messages: chat.messages.slice(0, -1).map(({ role, content }) => ({ role, content })) }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n'); buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ') || ln.includes('[DONE]')) continue;
        const j = JSON.parse(ln.slice(6));
        const d = j.choices?.[0]?.delta;
        if (d?.reasoning_content) { t0 ||= Date.now(); m.reasoning += d.reasoning_content; }
        if (d?.content) { if (t0 && m.thinkSecs == null) m.thinkSecs = Math.max(1, Math.round((Date.now() - t0) / 1000)); m.content += d.content; }
        if (j.timings) m.stats = `${j.timings.predicted_per_second.toFixed(1)} tok/s · ${j.timings.predicted_n} tokens`;
      }
      raf ||= requestAnimationFrame(flush);
    }
  } catch (e) { if (e.name !== 'AbortError') m.error = e.message; }
  cancelAnimationFrame(raf);
  if (t0 && m.thinkSecs == null) m.thinkSecs = Math.max(1, Math.round((Date.now() - t0) / 1000));
  paint(m, el, false);
  setBusy(false); ctl = null;
  if (!m.content && !m.reasoning && !m.error) chat.messages.pop();
  if (!chat.title) chat.title = chat.messages[0].content.slice(0, 48);
  await api(`/api/chats/${chat.id}`, 'PUT', chat);
  loadHistory();
}

function setBusy(b) {
  const s = $('#send'); s.classList.toggle('stop', b); s.title = b ? 'Stop' : 'Send';
  s.innerHTML = b ? '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>' : '<svg viewBox="0 0 24 24"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
  s.disabled = false; s.dataset.busy = b ? '1' : '';
}

$('#composer').onsubmit = (e) => {
  e.preventDefault();
  if (ctl) return ctl.abort();
  const inp = $('#input'), text = inp.value.trim();
  if (!text) return;
  if (st.engine?.status !== 'ready') return openEngine();
  if (!chat.id) chat.id = id();
  chat.messages.push({ role: 'user', content: text });
  inp.value = ''; inp.style.height = 'auto';
  respond();
};
$('#input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('#composer').requestSubmit(); } });
$('#input').addEventListener('input', (e) => { e.target.style.height = 'auto'; e.target.style.height = `${e.target.scrollHeight}px`; });

// ---- effort menu + suggestions
const em = $('#effortMenu');
const drawEffort = () => {
  $('#effortLabel').textContent = `Thinking: ${EFFORTS.find((x) => x[0] === effort)[1]}`;
  em.innerHTML = EFFORTS.map(([k, n, d]) => `<button type="button" data-k="${k}" class="${k === effort ? 'on' : ''}">${n}<small>${d}</small></button>`).join('');
};
$('#effortBtn').onclick = (e) => { e.stopPropagation(); em.hidden = !em.hidden; };
em.onclick = (e) => { const k = e.target.closest('[data-k]')?.dataset.k; if (k) { effort = localStorage.effort = k; drawEffort(); em.hidden = true; } };
document.addEventListener('click', () => (em.hidden = true));
drawEffort();

$('#suggest').innerHTML = ['Explain mixture-of-experts simply', 'Write a Python script to rename files by date', 'Plan a 3-day trip to Kyoto', 'Debug: why is my async function returning undefined?']
  .map((s) => `<button type="button">${s}</button>`).join('');
$('#suggest').onclick = (e) => { if (e.target.tagName === 'BUTTON') { $('#input').value = e.target.textContent; $('#composer').requestSubmit(); } };

// ---- engine status in sidebar/header
onEngine(() => {
  const e = st.engine, g = st.gpu;
  $('#dot').className = `dot ${e.status}`;
  const T = { stopped: 'Engine stopped', starting: 'Loading model…', ready: 'Engine ready', stopping: 'Stopping…', error: 'Engine error' };
  $('#ecTitle').textContent = T[e.status];
  $('#ecSub').textContent = e.status === 'stopped' || e.status === 'error' ? 'Click to set up & start' : 'Qwen4-35B-A3B · local';
  $('#gpuPill').textContent = g ? `${g.name.replace('NVIDIA GeForce ', '')} · ${(g.used / 2 ** 30).toFixed(1)}/${(g.total / 2 ** 30).toFixed(0)} GB` : '';
});
$('#engineCard').onclick = $('#modelChip').onclick = openEngine;

newChat();
refresh();
setInterval(refresh, 4000);
