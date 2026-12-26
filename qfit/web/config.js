// Config view — every ollama setting, the file it comes from, and what to fix.
// Read-only: it shows the commands, the admin runs them.
import { esc } from './ui.js';

const $ = s => document.querySelector(s);
const STATE = {
  confirmed: ['in use', 'ok', 'the running server reports this value'],
  loaded: ['loaded', 'ok', 'the file has not changed since ollama started; ollama does not report this value itself'],
  restart: ['restart needed', 'warn', 'changed in the file, the running server still uses the old value'],
  changed: ['file is newer', 'warn', 'the file changed after ollama started; ollama does not report this value itself'],
  rejected: ['ignored', 'bad', 'ollama started with this setting but runs with another value'],
  stopped: ['not running', 'dim', 'ollama is not running'],
  default: ['default', 'dim', 'set nowhere, ollama uses its own default'],
};
const MARK = { bad: '✗', warn: '!', info: 'i' };
const FILES = ['#5eead4', '#fb923c', '#f472b6', '#facc15'];
const V = { q: '', all: false, src: '', open: new Set(), notes: false, key: '', ctx: null, timer: 0, seq: 0 };

export const mb = b => b == null ? '?' : b >= 2 ** 30 ? `${+(b / 2 ** 30).toFixed(1)} GiB` : `${Math.round(b / 2 ** 20)} MiB`;
export const srcOf = (cfg, id) => cfg?.sources.find(s => s.id === id);
export function srcColor(cfg, id) {
  const s = srcOf(cfg, id);
  if (!s || s.kind === 'default') return '#7d899f';
  if (s.kind === 'process') return '#4ade80';
  if (s.kind === 'envfile') return FILES[cfg.sources.filter(x => x.kind === 'envfile').indexOf(s) % FILES.length];
  return s.vendor ? '#60a5fa' : '#a78bfa';
}
export const srcChip = (cfg, id, line) =>
  `<span class="src" style="--c:${srcColor(cfg, id)}">${esc(srcOf(cfg, id)?.label || id)}${line ? `<em>:${line}</em>` : ''}</span>`;
export const winLine = v => v.defs.find(d => d.wins)?.line;
export const trouble = cfg => (cfg?.checks || []).filter(c => c.level !== 'info').length;
// plain-text origin for tooltips
export function originText(cfg, v) {
  if (!v.set) return 'set nowhere — ollama’s built-in default';
  const at = d => { const s = srcOf(cfg, d.source); return (s?.path || s?.label || d.source) + (d.line ? `:${d.line}` : ''); };
  const lost = v.defs.filter(d => !d.wins);
  return `set in ${at(v.defs.find(d => d.wins))}` + (lost.length ? `, overrides ${lost.map(d => `“${d.value}” in ${at(d)}`).join(' and ')}` : '');
}

const when = ts => {
  if (!ts) return '';
  const d = new Date(ts * 1000), hm = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date().toDateString() ? `today ${hm}` : `${d.toLocaleDateString()} ${hm}`;
};
const cmdBox = cmds => cmds.length ? `<div class="cmd"><code>${cmds.map(esc).join('\n')}</code><button data-copy="${esc(cmds.join('\n'))}">copy</button></div>` : '';

function checksHtml(c) {
  const row = x => `<div class="chk ${x.level}"><b aria-hidden="true">${MARK[x.level]}</b><div>
    <div class="chk-t">${esc(x.title)}</div><div class="chk-d">${esc(x.detail)}
      ${x.vars.map(n => `<a href="#/config/${esc(n)}">${x.vars.length > 1 ? esc(n) : 'show'}</a>`).join(' ')}</div>${cmdBox(x.cmds)}</div></div>`;
  const hot = c.checks.filter(x => x.level !== 'info'), notes = c.checks.filter(x => x.level === 'info');
  return (hot.length ? hot.map(row).join('') : `<div class="chk ok"><b aria-hidden="true">✓</b><div><div class="chk-t">No problems found</div></div></div>`)
    + (notes.length ? `<details class="notes" ${V.notes ? 'open' : ''}><summary>${notes.length} harmless note${notes.length > 1 ? 's' : ''}</summary>${notes.map(row).join('')}</details>` : '');
}

function sourcesHtml(c) {
  return `<h2>Where settings come from</h2>
    <p class="hint">Read top to bottom. When two set the same thing, the lower one wins. Click one to see only its settings.</p>
    <div class="ladder">${c.sources.map(s => {
      const lost = s.sets - s.wins;
      const n = s.kind === 'default' ? `${s.wins} not set anywhere` : [s.wins || !s.includes.length ? `${s.wins} in effect` : '', lost > 0 ? `${lost} overridden` : '',
        ...s.includes.map(f => `adds ${f.split('/').pop()}`)].filter(Boolean).join(' · ');
      return `<button class="rung ${V.src === s.id ? 'on' : ''}" data-src="${esc(s.id)}" aria-pressed="${V.src === s.id}" style="--c:${srcColor(c, s.id)}">
        <span class="rung-n">${esc(s.label)}${s.vendor && s.kind !== 'default' ? '<i>package</i>' : ''}${s.changed_since_start ? '<i class="warn">edited since start</i>' : ''}${s.exists ? '' : '<i class="bad">missing</i>'}</span>
        ${s.path ? `<span class="rung-p">${esc(s.path)}</span>` : ''}
        <span class="rung-c">${esc(n)}</span></button>`;
    }).join('')}</div>`;
}

function cacheHtml(c) {
  const k = c.cuda_cache;
  if (!k.path) return '';
  const pct = k.used_bytes == null ? 0 : 100 * k.used_bytes / k.effective_limit_bytes;
  const v = c.vars.find(x => x.name === 'CUDA_CACHE_PATH');
  return `<h2>CUDA kernel cache</h2>
    <p class="hint">Compiled GPU code. With it a model loads in seconds, without it about 50 s longer.</p>
    <div class="kv"><span>folder</span><b>${esc(k.path)}${k.exists === false ? ' <i class="bad">missing</i>' : ''}</b></div>
    <div class="kv"><span>set by</span><b>${srcChip(c, v.source, winLine(v))}</b></div>
    <div class="kv"><span>drive</span><b>${esc(k.mount || '?')}${k.system_disk ? ' (system)' : ''} · ${mb(k.disk_free_bytes)} free</b></div>
    <div class="kv"><span>used</span><b>${mb(k.used_bytes)} of ${mb(k.effective_limit_bytes)}</b></div>
    <div class="meter" role="img" aria-label="${pct.toFixed(0)}% used"><i style="width:${Math.max(k.used_bytes ? 1 : 0, Math.min(100, pct))}%"></i></div>
    ${k.last_write ? `<div class="kv"><span>last new kernel</span><b>${when(k.last_write)}</b></div>` : ''}`;
}

function contextsHtml(c) {
  const rows = V.ctx;
  const t = n => n ? (n % 1024 ? n.toLocaleString() : n % 2 ** 20 ? `${n / 1024}k` : `${n / 2 ** 20}M`) : '?';
  const body = !rows ? '<p class="hint">loading…</p>' : !rows.length ? '<p class="hint">no models, or ollama is not reachable</p>'
    : `<div class="ctxs">${rows.map(r => r.error ? `<span>${esc(r.name)}</span><b class="dim">unreadable</b><em></em>`
      : `<span title="${esc(r.name)}">${esc(r.name)}</span><b>${r.opens_at ? t(r.opens_at) : 'by VRAM'}</b><em>${r.from === 'model' ? 'its own num_ctx' : r.capped ? 'model maximum' : r.from === 'server' ? 'server default' : 'ollama decides'}</em>`).join('')}</div>`;
  return `<h2>Context each model opens with</h2>
    <p class="hint">When a request names no context: the model’s own num_ctx, else OLLAMA_CONTEXT_LENGTH, never past the model’s maximum.</p>${body}`;
}

function varHtml(c, v) {
  const [st, cls, why] = STATE[v.state];
  const shown = v.set ? v.value : (v.running || v.default || 'not set');
  const defs = [...v.defs].reverse().map(d => {
    const s = srcOf(c, d.source);
    return `<div class="def ${d.wins ? 'win' : ''}"><span>${d.wins ? 'wins' : 'overridden'}</span><code>${esc(s?.path || s?.label || '')}${d.line ? `:${d.line}` : ''}</code><b>${esc(d.value) || '(empty)'}</b></div>`;
  }).join('');
  return `<details class="var" data-var="${esc(v.name)}" ${V.open.has(v.name) ? 'open' : ''}>
    <summary><span class="vn">${esc(v.name)}</span>
      <span class="vv ${v.set ? '' : 'dim'}">${esc(shown) || '(empty)'}${v.human ? `<em>${esc(v.human)}</em>` : ''}</span>
      <span class="vs">${srcChip(c, v.source, winLine(v))}</span>
      <span class="vt ${cls}" data-tip="${esc(why)}">${st}</span></summary>
    <div class="var-d">${v.what ? `<p>${esc(v.what)}</p>` : ''}
      ${defs}
      <div class="kv2">${v.default ? `<span>default</span><b>${esc(v.default)}</b>` : ''}${v.running ? `<span>server reports</span><b>${esc(v.running)}</b>` : ''}</div>
      ${v.edit.cmds.length ? `<div class="to-change">${v.set ? 'To change it' : `To set it, add a line to ${esc(v.edit.path)}`}</div>${cmdBox(v.edit.cmds)}` : ''}</div></details>`;
}

function varsHtml(c) {
  const q = V.q.trim().toLowerCase();
  const hit = v => (V.src ? v.defs.some(d => d.source === V.src) || (V.src === 'default' && !v.set) : V.all || q || v.set)
    && (!q || [v.name, v.value, v.running, v.what, srcOf(c, v.source)?.path].join(' ').toLowerCase().includes(q));
  const rows = c.vars.filter(hit);
  return c.groups.map(g => {
    const mine = rows.filter(v => v.group === g.id);
    return mine.length ? `<h3>${esc(g.title)}</h3>${mine.map(v => varHtml(c, v)).join('')}` : '';
  }).join('') || `<p class="hint none">Nothing matches. <button id="cfg-reset">clear filters</button></p>`;
}

function reportText(c) {
  const s = c.service;
  return [`ollama settings — ${s.unit || 'ollama'}, ${s.running ? `running since ${when(s.since)}` : 'not running'}`, '',
    ...c.checks.map(x => `[${x.level}] ${x.title}: ${x.detail}`), '',
    ...c.vars.filter(v => v.set).map(v => `${v.name}=${v.value}  (${originText(c, v)}; ${STATE[v.state][0]})`)].join('\n');
}

function paint(root, c) {
  const s = c.service;
  const evidence = { log: 'checked against the server’s startup log', process: 'checked against the running process' }[s.evidence] || 'read from the files only';
  root.innerHTML = `<div class="cfg">
    <header><h1>ollama settings</h1>
      <span class="cfg-s ${s.running ? 'ok' : 'bad'}">${s.running ? `running since ${when(s.since)}` : 'not running'}</span>
      ${s.running && s.network_open != null ? `<span class="${s.network_open ? 'warn' : 'ok'}" data-tip="${esc(s.listen.join(', '))}">${s.network_open ? 'open to the network' : 'only this machine can reach it'}</span>` : ''}
      <span class="dim">${[s.unit, s.user && `user ${s.user}`, evidence].filter(Boolean).map(esc).join(' · ')}</span>
      <button data-copy="${esc(reportText(c))}">copy report</button></header>
    <div class="cfg-main">
      <section class="cfg-checks" aria-label="checks">${checksHtml(c)}</section>
      <div class="cfg-bar"><input id="cfg-q" type="search" placeholder="filter by name, value or file" aria-label="filter settings" value="${esc(V.q)}" spellcheck="false">
        <button id="cfg-all" class="${V.all ? 'on' : ''}" aria-pressed="${V.all}">show defaults</button>
        ${V.src ? `<button id="cfg-src" data-tip="show all sources again">${srcChip(c, V.src)} ×</button>` : ''}</div>
      <section id="cfg-vars" aria-label="settings">${varsHtml(c)}</section>
    </div>
    <aside><section>${sourcesHtml(c)}</section><section>${cacheHtml(c)}</section><section id="cfg-ctx">${contextsHtml(c)}</section></aside>
  </div>`;
  bind(root, c);
}

function bind(root, c) {
  const again = keep => {
    const y = $('.cfg').scrollTop;
    paint(root, c);
    $('.cfg').scrollTop = y;
    if (keep) $(keep)?.focus();
  };
  const list = () => {
    $('#cfg-vars').innerHTML = varsHtml(c);
    $('#cfg-reset')?.addEventListener('click', () => { V.q = ''; V.src = ''; again('#cfg-q'); });
  };
  $('#cfg-q').addEventListener('input', e => { V.q = e.target.value; list(); });
  $('#cfg-all').addEventListener('click', () => { V.all = !V.all; again('#cfg-all'); });
  $('#cfg-src')?.addEventListener('click', () => { V.src = ''; again('#cfg-q'); });
  $('#cfg-reset')?.addEventListener('click', () => { V.q = ''; V.src = ''; again('#cfg-q'); });
  root.querySelectorAll('.rung').forEach(b => b.addEventListener('click', () => {
    V.src = V.src === b.dataset.src ? '' : b.dataset.src;
    again(`.rung[data-src="${CSS.escape(b.dataset.src)}"]`);
  }));
  $('.notes')?.addEventListener('toggle', e => { V.notes = e.target.open; });
  $('#cfg-vars').addEventListener('toggle', e => {        // doesn't bubble, so capture
    const n = e.target.dataset?.var;
    if (n) V.open[e.target.open ? 'add' : 'delete'](n);
  }, true);
}

// one handler for every copy button; a click inside <summary> must not toggle it
document.addEventListener('click', async e => {
  const b = e.target.closest?.('[data-copy]');
  if (!b) return;
  e.preventDefault();
  const was = b.dataset.was || (b.dataset.was = b.textContent);
  try { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = 'copied'; }
  catch { b.textContent = 'copy blocked'; }
  setTimeout(() => { b.textContent = was; }, 1400);
});

// api: fetch helper · onData: lets the app reuse the fresh report · name: setting to open
export async function renderConfig(root, { api, onData, name }) {
  clearTimeout(V.timer);
  const mine = ++V.seq;
  if (name) { V.open.add(name); V.q = ''; V.src = ''; }
  root.innerHTML = '<div class="loading">reading the ollama configuration…</div>';
  const alive = () => mine === V.seq && (location.hash || '').startsWith('#/config');
  const load = async first => {
    let c;
    try { c = await api('/api/ollama/config'); }
    catch (e) {
      if (first && alive()) root.innerHTML = `<div class="loading">${/404|not found/i.test(e.message)
        ? 'This page needs a newer daemon than the one running.<br>Restart <code>qfit serve</code>, then reload.' : esc(e.message)}</div>`;
      return first ? null : V.last;
    }
    if (!alive()) return null;
    onData(c);
    const key = JSON.stringify({ ...c, ts: 0 });
    if (first || key !== V.key) {      // repaint only on change: keeps focus and selection
      const y = $('.cfg')?.scrollTop || 0, typing = document.activeElement?.id === 'cfg-q';
      V.key = key;
      paint(root, c);
      $('.cfg').scrollTop = y;
      if (typing) { const i = $('#cfg-q'); i.focus(); i.setSelectionRange(V.q.length, V.q.length); }
    }
    return V.last = c;
  };
  const c = await load(true);
  if (!c) return;
  if (name) {
    const d = root.querySelector(`[data-var="${CSS.escape(name)}"]`);
    if (!d) { V.all = true; paint(root, c); }
    root.querySelector(`[data-var="${CSS.escape(name)}"]`)?.scrollIntoView({ block: 'center' });
  }
  api('/api/ollama/contexts', { timeout: 60000 }).then(d => d.models, () => []).then(m => {
    V.ctx = m;
    if (alive() && $('#cfg-ctx')) $('#cfg-ctx').innerHTML = contextsHtml(c);
  });
  const tick = async () => {
    if (!alive()) return;
    if (!document.hidden) await load(false);
    if (alive()) V.timer = setTimeout(tick, 8000);
  };
  V.timer = setTimeout(tick, 8000);
}
