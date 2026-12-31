// QuantFit UI — model palette → machine → loadout → verify.
// Dependency-free. Views: #/ (fit), #/verify, #/config[/SETTING].
import { drawMachine, highlight, partFill, fmtSize, fmtSizeDec } from './machine.js';
import { esc, palette, helpSheet, typing, covered } from './ui.js';
import { renderConfig, srcChip, winLine, originText, trouble, mb } from './config.js';

const PALETTE = ['#5eead4', '#a78bfa', '#60a5fa', '#4ade80', '#facc15',
                 '#f472b6', '#22d3ee', '#fb923c', '#c084fc', '#34d399'];

const S = window.QFIT = {
  hw: null, models: [], ps: [], instances: [], providers: [],
  loadout: [],            // [{iid, name, ctx, kv_type, offload, parallel}]
  iid: 0,                 // loadout instance counter
  live: false, liveTimer: 0,   // LIVE mode: board shows real runtime state
  liveCpuMap: {}, busy: {}, busySince: {},   // runtime key → loading/unloading/stopping
  plan: null, pulls: {},
  colors: (() => {        // model -> hex — persisted, reload-stable
    try { return JSON.parse(localStorage.getItem('qfit-colors2')) || {}; }
    catch { return {}; } })(),
  tab: 'installed', palSort: localStorage.getItem('qfit-sort') || 'name-asc',
  regQuery: '', regResults: [], regTags: {},   // name -> [tags]
  verifying: false, verifyLog: [], verifyArm: 0, verifs: [],
  serverKv: 'q8_0', serverCtx: 0,
  cfg: null,              // /api/ollama/config — null on a daemon without it
};

const $ = sel => document.querySelector(sel);
const H = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

async function api(path, opts = {}) {
  if (opts.body && typeof opts.body !== 'string') {
    opts.body = JSON.stringify(opts.body);
    opts.headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
  }
  // a hung connection must surface as an error, not an eternal spinner
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), opts.timeout || 15000);
  try {
    const r = await fetch(path, { ...opts, signal: ctl.signal });
    document.body.classList.remove('offline');
    if (r.status === 401) { location.href = '/login'; throw new Error('auth'); }
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || d.error || `HTTP ${r.status}`);
    return d;
  } catch (e) {
    if (e.name === 'AbortError')
      throw new Error('server not responding — is `qfit serve` running? (close duplicate tabs)');
    if (e instanceof TypeError) {      // fetch's word for "connection refused"
      document.body.classList.add('offline');
      throw new Error('daemon unreachable');
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

const canon = n => (n || '').includes(':') ? n : n + ':latest';
const psEntry = n => (S.ps || []).find(p => canon(p.name) === canon(n));
const isResident = n => !!psEntry(n);
// real load/unload — live mode only (blocks on the server until ready)
async function liveLoad(name, ctx) {
  const key = canon(name);
  if (S.busy[key]) return;
  S.busy[key] = 'loading'; S.busySince[key] = Date.now(); renderPalette();
  try {
    await api(`/api/models/${encodeURIComponent(name)}/load`,
      { method: 'POST', body: ctx ? { ctx } : {}, timeout: 620000 });
    await loadModels(); await loadLivePlan().catch(() => {});
  } catch (e) {
    toast(`⚠ load ${dispName(name)} failed — ${e.message}`, true);
  }
  delete S.busy[key]; delete S.busySince[key];
  renderPalette(); renderMachine(); renderLoadout();
}
async function liveUnload(name) {
  const key = canon(name);
  if (S.busy[key]) return;
  S.busy[key] = 'unloading'; S.busySince[key] = Date.now(); renderPalette(); renderLoadout();
  let ok = false;
  try {
    await api(`/api/models/${encodeURIComponent(name)}/unload`, { method: 'POST' });
    ok = true;
    // the runner can stay visible in ps for seconds/minutes while it exits —
    // keep the row busy until the next poll sees it gone or expired
    S.busy[key] = 'stopping';
    await loadModels(); await loadLivePlan().catch(() => {});
  } catch (e) {
    toast(`⚠ unload ${dispName(name)} failed — ${e.message}`, true);
  }
  if (!ok) { delete S.busy[key]; delete S.busySince[key]; }
  renderPalette(); renderMachine(); renderLoadout();
}
// shared confirm dialog — Esc/backdrop/cancel dismiss, ok fires onOk
function confirmDlg({ title, body, ok = 'ok', okClass = '', onOk }) {
  const ov = H('div', 'ovl');
  ov.innerHTML = `<div class="dlg">
    <div class="dlg-t">${title}</div>
    <div class="dlg-b">${body}</div>
    <div class="dlg-a">
      <button class="${okClass}">${ok}</button>
      <button>cancel</button>
    </div></div>`;
  const close = () => { ov.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = e => { if (e.key === 'Escape') close(); };
  ov.addEventListener('click', e => { if (e.target === ov) close(); });
  const [okB, no] = ov.querySelectorAll('button');
  okB.addEventListener('click', () => { close(); onOk && onOk(); });
  no.addEventListener('click', close);
  document.addEventListener('keydown', onKey);
  document.body.appendChild(ov);
  okB.focus();
}
// confirmation popup before a real load — this is live hardware, not a sim
function confirmLoad(name) {
  const m = (S.models || []).find(x => x.name === name);
  confirmDlg({
    title: `load ${esc(dispName(name))}?`,
    body: `you're in <b>live mode</b> — this really loads the model into ollama:
      ${m?.size_gb ? `about <b>${fmtSize(m.size_gb)}</b> is claimed on the ` : 'memory is claimed on the '}
      physical GPU(s) and the model stays resident until you unload it or
      its keep-alive expires. load time ranges from seconds to minutes
      depending on size.`,
    ok: 'load', okClass: 'go', onOk: () => liveLoad(name),
  });
}
// measured VRAM of a resident model — nvidia-smi per-process runner bytes
// split ∝ ps size_vram shares; null when unmeasured (non-NVIDIA, no runner)
function psMeasuredVram(m) {
  if (m.vram_meas_gb != null) return m.vram_meas_gb;
  if (m.vram_per_gpu) {
    const t = Object.values(m.vram_per_gpu).reduce((a, x) => a + (+x || 0), 0);
    if (t > 0) return t;
  }
  if ((m.provider || 'ollama') !== 'ollama') return null;
  // last-resort ollama fallback: measured ollama-runner bytes split ∝ ps
  // shares. External runtimes are excluded — their exact rows are already
  // in vram_per_gpu, so hw.runner_vram (all inference processes) never
  // inflates an ollama estimate.
  const rows = (S.ps || []).map(x => Object.values(x.vram_per_gpu || {})
    .reduce((a, y) => a + (+y || 0), 0));
  const tot = rows.reduce((a, x) => a + x, 0);
  if (tot <= 0 || !(m.vram_gb > 0)) return null;
  const psTot = (S.ps || []).reduce((a, x) => a + (x.vram_gb || 0), 0) || 1;
  return tot * m.vram_gb / psTot;
}
// confirmation popup before a real unload — spells out the consequences
function confirmUnload(m) {
  const key = rowKey(m) || canon(m.name);
  if (S.busy[key] || m.status === 'stopping') {
    toast(`${dispName(m.name)} is already stopping`, true);
    return;
  }
  const ram = liveHostRam(m);
  const vram = psMeasuredVram(m) ?? m.vram_gb;
  confirmDlg({
    title: `unload ${esc(m.name)}?`,
    body: `asks ollama to free ${fmtSize(vram || 0)} VRAM${ram > 0.05 ? ` + ${fmtSize(ram)} RAM` : ''}.
      Any in-flight request is dropped; the runner exits asynchronously and
      the card stays at <b>Stopping…</b> until it is really gone. The next
      prompt cold-starts it — reload takes seconds to minutes depending on size.`,
    ok: 'unload', okClass: 'danger', onOk: () => liveUnload(m.name),
  });
}
// confirmation popup before a saved loadout replaces the current one
function confirmReplaceLoad(lo, apply) {
  const n = (lo.spec.models || []).length;
  confirmDlg({
    title: `load ${esc(lo.name)}?`,
    body: `replaces your current loadout (<b>${S.loadout.length}</b>
      model${S.loadout.length === 1 ? '' : 's'}, unsaved) with the saved one
      (<b>${n}</b> model${n === 1 ? '' : 's'}).`,
    ok: 'load', okClass: 'go', onOk: apply,
  });
}
// one-line text prompt in the app's own dialog
function promptDlg({ title, value = '', ok = 'save', onOk }) {
  const ov = H('div', 'ovl');
  ov.innerHTML = `<form class="dlg"><div class="dlg-t">${esc(title)}</div>
    <input maxlength="80" required spellcheck="false" aria-label="${esc(title)}" style="width:100%;margin-bottom:14px">
    <div class="dlg-a"><button class="go">${esc(ok)}</button><button type="button">cancel</button></div></form>`;
  const inp = ov.querySelector('input'), close = () => ov.remove();
  inp.value = value;
  ov.addEventListener('click', e => { if (e.target === ov) close(); });
  ov.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  ov.querySelector('[type=button]').addEventListener('click', close);
  ov.querySelector('form').addEventListener('submit', e => {
    e.preventDefault();
    const v = inp.value.trim();
    if (v) { close(); onOk(v); }
  });
  document.body.appendChild(ov);
  inp.focus(); inp.select();
}
// manage dialog — list every saved loadout with a two-step delete
async function showLoadouts() {
  const d = await api('/api/loadouts');
  const los = d.loadouts || [];
  const ov = H('div', 'ovl');
  ov.innerHTML = `<div class="dlg" style="min-width:min(360px, calc(100vw - 40px))">
    <div class="dlg-t">saved loadouts</div>
    <div class="lo-list"></div>
    <div class="dlg-a"><button>close</button></div></div>`;
  const list = ov.querySelector('.lo-list');
  if (!los.length)
    list.innerHTML = `<div class="dlg-b" style="margin:0">nothing saved yet —
      build a loadout, then “save loadout…”</div>`;
  for (const lo of los) {
    const ms = lo.spec.models || [];
    const gb = ms.reduce((a, m) => a + (m.size_gib || m.size_gb || 0), 0);
    const row = H('div', 'lo-row');
    row.innerHTML = `<span class="lo-name">${esc(lo.name)}</span>
      <span class="lo-meta">${ms.length} model${ms.length === 1 ? '' : 's'}${gb ? ` · ${fmtSize(gb)}` : ''}</span>
      <button class="lo-x" data-tip="delete ${esc(lo.name)}">✕</button>`;
    const x = row.querySelector('.lo-x');
    x.addEventListener('click', async () => {
      if (x.dataset.armed) {
        await api(`/api/loadouts/${encodeURIComponent(lo.name)}`, { method: 'DELETE' });
        row.remove(); loadLoadouts();
        toast(`loadout ${lo.name} deleted`);
      } else {
        x.dataset.armed = '1'; x.textContent = 'sure?'; x.classList.add('armed');
        setTimeout(() => { delete x.dataset.armed; x.textContent = '✕'; x.classList.remove('armed'); }, 3000);
      }
    });
    list.appendChild(row);
  }
  const close = () => { ov.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = e => { if (e.key === 'Escape') close(); };
  ov.addEventListener('click', e => { if (e.target === ov) close(); });
  ov.querySelector('.dlg-a button').addEventListener('click', close);
  document.addEventListener('keydown', onKey);
  document.body.appendChild(ov);
}

// About — the footer line as a proper app dialog
function showAbout() {
  const ov = H('div', 'ovl');
  ov.innerHTML = `<div class="dlg about">
    <img src="/logo.svg" alt="">
    <div class="ab-t">QuantFit</div>
    <div class="ab-s">Local Models Sizing &amp; Monitoring</div>
    <div class="ab-c">© <a href="https://44quants.com" target="_blank" rel="noopener">44quants</a> · <a href="https://github.com/44quants/quant_fit" target="_blank" rel="noopener">source code</a> (AGPL)</div>
    <div class="dlg-a"><button>close</button></div>
  </div>`;
  const close = () => { ov.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = e => { if (e.key === 'Escape' || e.key === 'Enter') close(); };
  ov.addEventListener('click', e => { if (e.target === ov) close(); });
  ov.querySelector('button').addEventListener('click', close);
  document.addEventListener('keydown', onKey);
  document.body.appendChild(ov);
  ov.querySelector('button').focus();
}

const saveColors = () => {
  try { localStorage.setItem('qfit-colors2', JSON.stringify(S.colors)); } catch {}
};
const _hsl = PALETTE.map(hex => {
  const r = parseInt(hex.slice(1, 3), 16) / 255,
        g = parseInt(hex.slice(3, 5), 16) / 255,
        b = parseInt(hex.slice(5, 7), 16) / 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d) h = (mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2
                                                      : (r - g) / d + 4) * 60;
  if (h < 0) h += 360;
  return [h, d ? d / (1 - Math.abs(mx + mn - 1)) : 0, (mx + mn) / 2];
});
// perceptual distance — hue circle dominates, sat/light as tie breakers
const _cdist = (a, b) => {
  const dh = Math.min(Math.abs(a[0] - b[0]), 360 - Math.abs(a[0] - b[0])) / 180;
  return dh * 2 + Math.abs(a[1] - b[1]) * 0.4 + Math.abs(a[2] - b[2]) * 0.4;
};
function colorFor(name) {
  if (!S.colors[name]) {
    const used = new Set(Object.values(S.colors));
    // pick the palette color maximizing min-perceptual-distance to colors
    // already in use — candidates scanned in name-hash-rotated order so
    // the pick is deterministic per (name, used-set) and ties spread out
    const cand = PALETTE.filter(c => !used.has(c));
    const pool = cand.length ? cand : PALETTE;   // >palette models: reuse
    let h = 5381;
    for (let i = 0; i < name.length; i++) h = ((h * 33) ^ name.charCodeAt(i)) >>> 0;
    const order = [...pool.slice(h % pool.length), ...pool.slice(0, h % pool.length)];
    let best = order[0], bestScore = -1;
    for (const c of order) {
      const hc = _hsl[PALETTE.indexOf(c)];
      const score = used.size
        ? Math.min(...[...used].map(u => _cdist(hc, _hsl[PALETTE.indexOf(u)])))
        : 0;
      if (score > bestScore) { best = c; bestScore = score; }
    }
    S.colors[name] = best;
    saveColors();
  }
  return S.colors[name];
}

// ------------------------------------------------------------------ tooltip
// one #tip element, two drivers: mouse-follow for SVG segments (tip()),
// anchored above/below for HTML elements carrying data-tip (sieve style).
let tipEl = null;
function _mkTip() {
  if (!tipEl) { tipEl = H('div'); tipEl.id = 'tip'; document.body.appendChild(tipEl); }
  return tipEl;
}
function tip(text, ev) {
  const el = _mkTip();
  el.classList.remove('rich');
  if (!text) { el.classList.add('hidden'); return; }
  el.textContent = text; el.classList.remove('hidden');
  if (ev) {
    el.style.left = Math.min(innerWidth - el.offsetWidth - 8, ev.clientX + 12) + 'px';
    el.style.top = Math.min(innerHeight - el.offsetHeight - 8, ev.clientY + 16) + 'px';
  }
}
function tipAnchor(anchor) {
  const el = _mkTip();
  el.classList.remove('rich');
  el.textContent = anchor.dataset.tip; el.classList.remove('hidden');
  const r = anchor.getBoundingClientRect(), w = el.offsetWidth;
  el.style.left = Math.max(6, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 6)) + 'px';
  const above = r.top - el.offsetHeight - 7;
  el.style.top = (above > 4 ? above : r.bottom + 7) + 'px';
}
// rich tooltip — structured html from NP_TIPS; data-tipc overrides the title
// with the row's live context (e.g. "llama3.1:8b · kv — 0.5 GiB")
function tipRich(anchor) {
  const T = NP_TIPS[anchor.dataset.tipid];
  if (!T) return;
  const el = _mkTip();
  el.classList.add('rich');
  const v = cfgVar(anchor.dataset.var);
  el.innerHTML = `<div class="tt-t">${anchor.dataset.tipc ? esc(anchor.dataset.tipc) : T.t || esc(v?.name)}</div>`
    + (T.b || v?.what ? `<div class="tt-b">${T.b || esc(v.what)}</div>` : '')
    + (v ? `<div class="tt-o">${esc(originText(S.cfg, v))}</div>` : '')
    + (T.s ? `<div class="tt-s">${T.s}</div>` : '');
  el.classList.remove('hidden');
  const r = anchor.getBoundingClientRect(), w = el.offsetWidth;
  // beside the inspector when there is room — above, it hides the other rows
  const pop = anchor.closest('.npop')?.getBoundingClientRect();
  if (pop && pop.left - w - 10 > 0) {
    el.style.left = pop.left - w - 8 + 'px';
    el.style.top = Math.max(6, Math.min(r.top - 8, innerHeight - el.offsetHeight - 6)) + 'px';
    return;
  }
  el.style.left = Math.max(6, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 6)) + 'px';
  const above = r.top - el.offsetHeight - 7;
  el.style.top = Math.min(above > 4 ? above : r.bottom + 7, innerHeight - el.offsetHeight - 6) + 'px';
}
document.addEventListener('mouseover', e => {
  const rich = e.target.closest?.('[data-tipid]');
  if (rich) return tipRich(rich);
  const t = e.target.closest?.('[data-tip]');
  if (t) tipAnchor(t);
  else if (e.target.id !== 'tip') _mkTip().classList.add('hidden');
});
document.addEventListener('mouseout', e => {
  if (e.target.closest?.('[data-tip],[data-tipid]')) _mkTip().classList.add('hidden');
});
document.addEventListener('scroll', () => _mkTip().classList.add('hidden'), true);
let _vgridRz = null;
window.addEventListener('resize', () => {
  clearTimeout(_vgridRz);
  _vgridRz = setTimeout(() => layoutVGrid($('#vlist')), 150);
});

function toast(msg, warn = false) {
  const t = H('div', 'toast' + (warn ? ' warn' : ''), esc(msg));
  document.body.appendChild(t);
  requestAnimationFrame(() => t.classList.add('in'));
  setTimeout(() => { t.classList.remove('in'); setTimeout(() => t.remove(), 400); }, 3400);
}

// ------------------------------------------------------------------ data
function renderNavStatus() {
  const st = $('#ollama-status');
  if (!st || !S.hw) return;
  const ext = (S.providers || []).filter(p => p.name !== 'ollama' && p.instances > 0)
    .map(p => `${p.name} ${p.instances}`);
  st.textContent = `ollama ${S.hw.ollama_version || '?'}` + (ext.length ? ` · ${ext.join(' · ')}` : '');
  st.className = 'nav-right ' + (S.hw.ollama_up ? 'ok' : 'down');
  st.title = 'inference runtimes' + (ext.length ? `: ${ext.join(', ')}` : '');
}
async function loadHw() {
  S.hw = await api('/api/hw');
  const env = S.hw.ollama_env || {};
  S.serverKv = env.OLLAMA_KV_CACHE_TYPE || 'f16';
  S.serverCtx = parseInt(env.OLLAMA_CONTEXT_LENGTH || '0') || 0;
  renderNavStatus();
}
// ollama's settings with their origin. They change when an admin edits a file,
// so a slow poll is plenty.
const cfgVar = n => n && S.cfg?.vars.find(v => v.name === n);
const envOn = v => v != null && !/^(0|f|false|)$/i.test(String(v).trim());   // Go's ParseBool
function setCfg(c) {
  S.cfg = c;
  const n = trouble(c), b = $('#cfg-badge');
  if (!b) return;
  b.textContent = n;
  b.classList.toggle('hidden', !n);
  b.dataset.tip = `${n} ollama setting${n === 1 ? ' needs' : 's need'} attention`;
}
async function loadCfg() {
  try { setCfg(await api('/api/ollama/config')); } catch { /* older daemon: no origins */ }
}
const rowKey = m => m?.key || m?.name || '';
const liveRows = () => {
  const rows = [...(S.instances || [])];
  for (const p of (S.ps || []))
    if (!rows.some(r => r.provider === 'ollama' && rowKey(r) === rowKey(p))) rows.push(p);
  return rows;
};
const rowRam = m => m.ram_gb ?? Math.max(0, (m.size_gb || 0) - (m.vram_gb || 0));
const liveHostRam = rowRam;
// GiB the model's files take: from the runtime, else from the installed list
const fileGib = m => m.file_gb || S.models.find(x => canon(x.name) === canon(m.name))?.size_gib || 0;
const onDisk = m => m.disk_gb > 0.05 ? m.disk_gb : 0;
function syncBusy() {
  const rows = liveRows();
  for (const [k, v] of Object.entries(S.busy)) {
    const row = rows.find(r => rowKey(r) === k);
    const clear = () => { delete S.busy[k]; delete S.busySince[k]; };
    if (!row && (v === 'unloading' || v === 'stopping')) clear();
    else if (row?.status === 'stopping' && v === 'unloading') S.busy[k] = 'stopping';
    // safety valve: if ps never exposes the expired/stopping state (races,
    // daemon restart), do not leave the × dead forever
    else if ((v === 'unloading' || v === 'stopping') && row?.status === 'ready'
      && Date.now() - (S.busySince[k] || 0) > 30000) clear();
  }
}
async function loadModels() {
  const [d, rt] = await Promise.all([
    api('/api/models'),
    api('/api/runtime').catch(() => ({ instances: [], providers: [] })),
  ]);
  S.models = d.models || [];
  S.ps = d.ps || [];
  S.instances = rt.instances || [];
  S.providers = rt.providers || [];
  syncBusy();
  renderNavStatus();
}
async function refreshPulls() {
  const d = await api('/api/pulls');
  S.pulls = d.pulls || {};
}

let planTimer = null, planSeq = 0;
function schedulePlan() {
  clearTimeout(planTimer);
  planTimer = setTimeout(replan, 60);     // a plan costs ~2 ms: track the slider
}
async function replan() {
  const mine = ++planSeq;
  let plan = null;
  if (S.loadout.length) {
    try { plan = await planFor(S.loadout); }
    catch (e) { plan = { error: e.message, slots: [], models: [] }; }
  }
  if (mine !== planSeq) return;           // a newer knob position is on its way
  S.plan = plan;
  saveLoadout();
  renderMachine(); renderLoadout();
}
// the working loadout survives a reload
const saveLoadout = () => {
  try { localStorage.setItem('qfit-loadout', JSON.stringify(S.loadout.map(l => ({ ...l, open: false })))); } catch {}
};
function restoreLoadout() {
  try {
    const l = JSON.parse(localStorage.getItem('qfit-loadout')) || [];
    S.loadout = l.filter(m => m?.name).map(m => ({ ...m, iid: ++S.iid }));
    S.loadout.forEach(m => colorFor(m.name));
  } catch {}
}

// ------------------------------------------------------------------ palette
function modelCard(m, aliases = []) {
  const nInLoad = S.loadout.filter(l => l.name === m.name).length;
  const inLoad = !S.live && nInLoad > 0;
  const ps = S.live ? psEntry(m.name) : null;
  const busy = S.busy[canon(m.name)];
  const c = H('div', 'mcard' + (inLoad ? ' in-load' : '')
    + (ps ? ' live' : '') + (busy ? ' busy' : ''));
  c.innerHTML = `
    <div class="mname">${esc(m.name)}</div>
    <div class="mmeta">
      <span class="chip acc">${fmtSizeDec(m.size_gb)}</span>
      ${m.quant ? `<span class="chip">${esc(m.quant)}</span>` : ''}
      ${m.param_size ? `<span class="chip">${esc(m.param_size)}</span>` : ''}
      ${busy ? `<span class="chip warn">${busy}…</span>`
        : ps ? `<span class="chip ok">live</span>`
          + (ps.vram_gb ? ` <span class="chip mini">${fmtSize(psMeasuredVram(ps) ?? ps.vram_gb)} vram</span>` : '')
        : m.loaded ? '<span class="chip warn">resident</span>' : ''}
      ${nInLoad > 1 ? `<span class="chip acc">×${nInLoad}</span>` : ''}
    </div>`;
  const bits = [m.name, fmtSizeDec(m.size_gb)];
  if (m.quant) bits.push(m.quant);
  if (m.param_size) bits.push(m.param_size);
  if (aliases.length) bits.push('same weights as ' + aliases.join(', '));
  if (S.live) {
    c.setAttribute('data-tip', ps
      ? `${m.name} is resident (${fmtSize(ps.vram_gb || 0)} vram) — unload via × on the live panel`
      : `${m.name} — click or drag onto the machine to load into ollama`);
  } else {
    if (m.loaded) bits.push('resident in ollama');
    if (nInLoad) bits.push(`${nInLoad} instance${nInLoad > 1 ? 's' : ''} in loadout — click adds another`);
    c.setAttribute('data-tip', bits.join(' · ') + ' — click or drag onto the machine');
  }
  attachDrag(c, { name: m.name, size_gb: m.size_gb, size_gib: m.size_gib });
  c.addEventListener('click', () => {
    if (c._dragged || S.busy[canon(m.name)]) return;
    if (!S.live) { addToLoadout({ name: m.name, size_gb: m.size_gb, size_gib: m.size_gib }); return; }
    if (!ps) confirmLoad(m.name);   // resident cards: unload lives on the right panel
  });
  return c;
}

function tagRow(base, t) {
  const full = `${base}:${t.tag}`;
  const inLoad = S.loadout.some(l => l.name === full);
  const r = H('div', 'tagrow' + (inLoad ? ' in-load' : ''));
  r.innerHTML = `<span>${esc(t.tag)}</span>
    ${t.ctx ? `<span class="chip mini">${esc(t.ctx.replace(' context window',''))}</span>` : ''}
    <span class="tsize">${esc(t.size || '')}</span>`;
  r.setAttribute('data-tip', `${full}${t.size ? ' · ' + t.size : ''} — click or drag to add`);
  attachDrag(r, { name: full, size_gb: t.size_gb, size_gib: t.size_gib });
  r.addEventListener('click', () => {
    if (!r._dragged) addToLoadout({ name: full, size_gb: t.size_gb, size_gib: t.size_gib });
  });
  return r;
}

function regHitCard(hit) {
  const d = H('div', 'reg-hit');
  const open = !!S.regTags[hit.name];
  d.innerHTML = `
    <div class="rname">${esc(hit.name)}</div>
    <div class="rdesc">${esc(hit.description || '')}</div>
    <div class="rmeta">
      ${hit.downloads ? `<span class="chip mini">${esc(hit.downloads)} pulls</span>` : ''}
      ${hit.ctx ? `<span class="chip mini">${esc(hit.ctx)} ctx</span>` : ''}
      ${(hit.sizes || []).slice(0, 4).map(s => `<span class="chip mini">${esc(s)}</span>`).join('')}
      ${(hit.capabilities || []).map(c => `<span class="chip mini acc">${esc(c)}</span>`).join('')}
    </div>
    <div class="reg-tags"></div>`;
  const tagsBox = d.querySelector('.reg-tags');
  d.querySelector('.rname').addEventListener('click', async () => {
    if (!S.regTags[hit.name]) {
      tagsBox.innerHTML = '<div class="dim" style="font-size:11px">fetching tags…</div>';
      try {
        const r = await api(`/api/registry/tags?name=${encodeURIComponent(hit.name)}`);
        S.regTags[hit.name] = r.tags || [];
      } catch (e) {
        tagsBox.innerHTML = `<div class="dim" style="font-size:11px">${esc(e.message)}</div>`;
        return;
      }
      renderRegResults();
      return;
    }
    delete S.regTags[hit.name];
    renderRegResults();
  });
  if (open) {
    for (const t of S.regTags[hit.name]) tagsBox.appendChild(tagRow(hit.name, t));
    if (!S.regTags[hit.name].length)
      tagsBox.innerHTML = '<div class="dim" style="font-size:11px">no tags found</div>';
  }
  return d;
}

// rebuilding the list under the cursor every tick kills hover and scroll —
// do it only when something the list shows is different
let palSig = '';
const paletteSig = () => JSON.stringify([S.tab, S.live, S.models, S.busy,
  S.ps.map(p => [p.name, p.status, (psMeasuredVram(p) || 0).toFixed(1)])]);
function paletteIfChanged() { if (paletteSig() !== palSig) renderPalette(); }
function renderPalette() {
  const body = $('#pal-body');
  if (!body) return;
  palSig = paletteSig();
  const scroll = body.scrollTop;
  queueMicrotask(() => { body.scrollTop = scroll; });
  // a rebuild swaps the search input for a fresh element — carry focus
  // and caret over so typing isn't interrupted
  const oldInp = body.querySelector('.pal-search');
  const refocus = oldInp && document.activeElement === oldInp
    ? oldInp.selectionStart : null;
  body.innerHTML = '';
  if (S.tab === 'installed') {
    body.appendChild(H('div', 'pal-hint', S.live
      ? 'live — click/drag to load · unload via × on the right panel'
      : 'drag a model onto the machine — or click to add'));
    const pullAny = Object.entries(S.pulls).filter(([k, v]) => !['done', 'error', 'stale'].includes(v.status));
    if (pullAny.length) {
      const pb = H('div', 'pull-prog');
      pb.innerHTML = pullAny.map(([n, s]) => `
        <div class="pp-row">
          <div class="pp-top"><span>↓ ${esc(n)}</span>
            <span class="pp-stat">${esc(pullStatus(s))}${s.pct != null ? ` · ${s.pct}%` : ''}</span></div>
          <div class="vbar"><i style="width:${s.pct || 0}%"></i></div>
          ${s.total_gb > 0 ? `<div class="pp-gb">${fmtSizeDec(s.done_gb)} / ${fmtSizeDec(s.total_gb)}</div>` : ''}
        </div>`).join('');
      body.appendChild(pb);
    }
    // group ctx-variants of the same family — qwen4-256k + qwen4-1m → 'qwen4'
    const fam = n => n.split(':')[0].replace(/-\d+[km]$/i, '');
    // ctx suffix → native window guess, picks the most capable variant
    const ctxVal = n => {
      const m = n.split(':')[0].match(/-(\d+)([km])$/i);
      return m ? +m[1] * (m[2].toLowerCase() === 'm' ? 1024 : 1) : 0;
    };
    // sort control — persisted across sessions
    const [sk, sd] = S.palSort.split('-');
    const srt = H('div', 'pal-sort');
    srt.innerHTML = `<span class="dim">sort</span>` + ['name', 'size'].map(k =>
      `<button class="srt${k === sk ? ' on' : ''}" data-k="${k}">${k}${k === sk ? (sd === 'asc' ? ' ↑' : ' ↓') : ''}</button>`).join('');
    srt.querySelectorAll('.srt').forEach(b => b.addEventListener('click', () => {
      const k = b.dataset.k;
      S.palSort = k === sk ? `${k}-${sd === 'asc' ? 'desc' : 'asc'}`
        : `${k}-${k === 'name' ? 'asc' : 'desc'}`;
      localStorage.setItem('qfit-sort', S.palSort);
      renderPalette();
    }));
    body.appendChild(srt);
    const words = (S.palFilter || '').toLowerCase().split(/\s+/).filter(Boolean);
    if (S.models.length > 12) {
      const inp = H('input', 'pal-search');
      inp.type = 'search';
      inp.placeholder = `filter ${S.models.length} models…`;
      inp.setAttribute('aria-label', 'filter installed models');
      inp.value = S.palFilter || '';
      inp.addEventListener('input', () => { S.palFilter = inp.value; renderPalette(); });
      srt.after(inp);
    }
    const groups = new Map();
    for (const m of S.models) {
      if (S.models.length > 12 && !words.every(w => `${m.name} ${m.quant || ''}`.toLowerCase().includes(w))) continue;
      const f = fam(m.name);
      if (!groups.has(f)) groups.set(f, []);
      groups.get(f).push(m);
    }
    const dir = sd === 'asc' ? 1 : -1;
    const gkey = ms => S.palSort.startsWith('name')
      ? fam(ms[0].name).toLowerCase()
      : Math.max(...ms.map(m => m.size_gb || 0));
    const sorted = [...groups.entries()].sort((a, b) => {
      const ka = gkey(a[1]), kb = gkey(b[1]);
      return (typeof ka === 'string' ? ka.localeCompare(kb) : ka - kb) * dir;
    });
    if (!sorted.length && words.length) body.appendChild(H('div', 'pal-hint', 'no model matches'));
    for (const [f, ms] of sorted) {
      // same weights, different baked ctx (qwen4-256k ≡ qwen4-1m) → ONE
      // card; distinct quants/sizes (smollm2 135m vs 360m) stay separate
      const uniq = new Map();
      for (const m of ms) {
        const k = `${m.size_gb}|${m.quant}`;
        const prev = uniq.get(k);
        if (!prev) { uniq.set(k, { m, aliases: [] }); }
        else {
          if (ctxVal(m.name) > ctxVal(prev.m.name)) {
            uniq.set(k, { m, aliases: [...prev.aliases, prev.m.name] });
          } else prev.aliases.push(m.name);
        }
      }
      const cards = [...uniq.values()]
        .sort((a, b) => S.palSort.startsWith('name')
          ? a.m.name.localeCompare(b.m.name) * dir
          : ((a.m.size_gb || 0) - (b.m.size_gb || 0)) * dir)
        .map(({ m, aliases }) => modelCard(m, aliases));
      if (cards.length > 1) {
        const g = H('div', 'pal-group');
        g.appendChild(H('h5', null, `${esc(f)} <span class="dim">${cards.length} variants</span>`));
        for (const c of cards) g.appendChild(c);
        body.appendChild(g);
      } else {
        body.appendChild(cards[0]);
      }
    }
  } else {
    const box = H('div');
    const inp = H('input', 'pal-search');
    inp.placeholder = 'search ollama registry… (qwen3, gemma4, …)';
    inp.value = S.regQuery;
    inp.addEventListener('input', () => { S.regQuery = inp.value; debSearch(); });
    inp.addEventListener('keydown', e => { if (e.key === 'Enter') doSearch(); });
    box.appendChild(inp);
    body.appendChild(box);
    body.appendChild(H('div', 'reg-results'));
    renderRegResults();
  }
  if (refocus != null) {
    const ni = body.querySelector('.pal-search');
    if (ni) { ni.focus(); ni.setSelectionRange(refocus, refocus); }
  }
}

function renderRegResults() {
  const box = $('.reg-results');
  if (!box) return;
  box.innerHTML = '';
  if (S.regNote) box.appendChild(H('div', 'pal-hint', esc(S.regNote)));
  for (const hit of S.regResults) box.appendChild(regHitCard(hit));
}

let searchTimer = null;
function debSearch() { clearTimeout(searchTimer); searchTimer = setTimeout(doSearch, 500); }
let searchSeq = 0;
async function doSearch() {
  clearTimeout(searchTimer);
  const q = S.regQuery.trim(), mine = ++searchSeq;
  if (!q) { S.regResults = []; S.regNote = ''; renderRegResults(); return; }
  S.regNote = 'searching…'; renderRegResults();
  let hits = [], note;
  try {
    hits = (await api(`/api/registry/search?q=${encodeURIComponent(q)}`, { timeout: 25000 })).models || [];
    note = hits.length ? '' : `nothing on ollama.com matches “${q}”`;
  } catch (e) { note = e.message; }
  if (mine !== searchSeq) return;         // slower answer to an older query
  S.regResults = hits; S.regNote = note;
  renderRegResults();
}

// ------------------------------------------------------------------ drag
let drag = null;
function attachDrag(el, spec) {
  el.addEventListener('pointerdown', ev => {
    if (ev.button !== 0) return;
    const start = { x: ev.clientX, y: ev.clientY };
    el.setPointerCapture(ev.pointerId);
    drag = { spec, started: false, start, el };
    const move = e => {
      if (!drag) return;
      if (!drag.started && Math.hypot(e.clientX - start.x, e.clientY - start.y) > 6) {
        drag.started = true;
        const g = H('div'); g.id = 'ghost';
        g.textContent = spec.name;
        document.body.appendChild(g);
        drag.ghost = g;
      }
      if (drag.started) {
        drag.ghost.style.left = e.clientX + 'px';
        drag.ghost.style.top = e.clientY + 'px';
        const over = document.elementFromPoint(e.clientX, e.clientY)
          ?.closest('.machine, .loadout');
        $('.machine')?.classList.toggle('drop-hot', !!over);
      }
    };
    const up = e => {
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      const over = drag?.started && document.elementFromPoint(e.clientX, e.clientY)
        ?.closest('.machine, .loadout');
      $('.machine')?.classList.remove('drop-hot');
      drag?.ghost?.remove();
      if (drag?.started && over) {
        if (S.live) {
          if (!isResident(drag.spec.name) && !S.busy[canon(drag.spec.name)])
            confirmLoad(drag.spec.name);
        } else addToLoadout(drag.spec);
      }
      el._dragged = !!drag?.started;
      setTimeout(() => el._dragged = false, 50);
      drag = null;
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  });
}

// ------------------------------------------------------------------ loadout
// auto-fit: the fastest place is always all-GPU. When a model lands on
// cpu/partial, walk a ctx ladder down until the shared plan puts it fully
// on the GPUs — the real-world knob that changes placement most.
const CTX_LADDER = [524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048];
function placeRank(p) {
  if (!p) return 0;
  if (p.startsWith('gpu') || p.startsWith('split')) return 3;   // all-GPU
  if (p.includes('gpu')) return 2;                              // partial offload
  return 1;                                                     // cpu only
}
function placeScore(pm) {
  // higher = faster placement; partials ranked by their GPU fraction
  const p = pm?.placement || '';
  const r = placeRank(p);
  if (r === 3) return 300;
  if (r === 2) { const m = p.match(/(\d+)%\s*gpu/); return 200 + (m ? +m[1] : 0); }
  return 100;
}
async function planFor(models) {
  return api('/api/plan', { method: 'POST', body: { models } });
}
// plan-model entry for a loadout instance — dup instances share a merged
// plan entry, so match by iid first
const pmOf = (p, l) => (p.models || []).find(m => (m.iids || []).includes(l.iid))
  || (p.models || []).find(m => m.name === l.name);
// instances that resolve to the same load (share one ollama runner)
const specKey = l => [l.name, l.ctx || 0, l.kv_type, l.offload].join('|');
const specGroup = l => S.loadout.filter(x => specKey(x) === specKey(l));
async function autoFit(l, { announce = true } = {}) {
  if (l.offload < 1) return 'pinned';            // user pinned offload — respect it
  const p0 = await planFor(S.loadout).catch(() => null);
  if (!p0 || p0.error) return false;
  const pm0 = pmOf(p0, l);
  if (placeRank(pm0?.placement) === 3) return false;  // already fastest
  const native = pm0?.ctx_native || 0;
  const cur = Math.min(l.ctx || pm0?.ctx || 8192, native || Infinity);
  const cands = [...new Set(CTX_LADDER.filter(c => c < cur).concat([2048]))];
  let best = null, bestScore = placeScore(pm0);
  const grp = specGroup(l);                    // keep identical instances identical
  for (const c of cands) {
    const trial = S.loadout.map(x => grp.includes(x) ? { ...x, ctx: c } : x);
    const p = await planFor(trial).catch(() => null);
    if (!p || p.error) continue;
    const pm = pmOf(p, l);
    const s = placeScore(pm);
    if (s >= 300) { best = c; break; }                // largest ctx that fits
    if (s > bestScore) { best = c; bestScore = s; }
  }
  if (best != null && best !== l.ctx) {
    for (const x of grp) { x.ctx = best; x.ctx_auto = true; }
    if (announce)
      toast(bestScore >= 300
        ? `⚡ ${l.name.split(':')[0]} — ctx auto-tuned to ${fmtCtx(best)} to fit GPU`
        : `⚡ ${l.name.split(':')[0]} — ctx lowered to ${fmtCtx(best)}, still can't fit GPU`,
        bestScore < 300);
    return true;
  }
  return 'stuck';   // still off-GPU — nothing left to shrink
}
function ctxLoadGb(plan, name) {
  // ctx-dependent footprint (KV + compute copies) for one model, summed
  // across all slots — the number that shrinks when ctx shrinks.
  let gb = 0;
  for (const s of plan.slots || [])
    for (const seg of s.segments || [])
      if (seg.model === name && (seg.part === 'kv' || seg.part === 'compute'))
        gb += seg.gb;
  return gb;
}
async function autoFitAll({ silent = false } = {}) {
  // Greedy fixpoint: while anything is off-GPU, shrink the model with the
  // biggest ctx-dependent footprint (KV+compute) one ladder rung — the
  // ctx hog pays the ctx price so the whole loadout lands on GPU.
  let any = false, allGpu = false, lastMs = [];
  for (let round = 0; round < 30; round++) {
    const p = await planFor(S.loadout).catch(() => null);
    if (!p || p.error) break;
    const ms = lastMs = p.models || [];
    if (!ms.some(m => placeScore(m) < 300)) { allGpu = true; break; }
    const cand = [...ms]
      .map(m => ({ m, grp: S.loadout.filter(x =>
        (m.iids || []).length ? (m.iids || []).includes(x.iid) : x.name === m.name) }))
      .filter(({ m, grp }) => {
        const l = grp[0];
        if (l && l.offload < 1) return false;   // pinned offload can't be ctx-fixed
        const cur = (l && l.ctx) || m.ctx_native || m.ctx;
        return CTX_LADDER.some(c => c < cur);
      })
      .sort((a, b) => ctxLoadGb(p, b.m.name) - ctxLoadGb(p, a.m.name)
        || b.m.total_gb - a.m.total_gb)[0];
    if (!cand) break;
    const cur = cand.grp[0].ctx || cand.m.ctx_native || cand.m.ctx;
    const next = CTX_LADDER.find(c => c < cur);  // ladder is desc → next rung down
    for (const x of cand.grp) { x.ctx = next; x.ctx_auto = true; }
    any = true;
  }
  // Restore pass: everything on GPU — hand ctx back, add-order priority,
  // each model raised as high as it can go while the loadout stays rank3.
  const groups = [...new Map(S.loadout.map(l => [specKey(l), l])).values()];
  if (allGpu) for (const l of groups) {
    const p = await planFor(S.loadout).catch(() => null);
    if (!p || p.error) break;
    const pm = pmOf(p, l);
    const cap = pm?.ctx_native || Infinity;
    let cur = l.ctx || pm?.ctx || 0;
    const grp = specGroup(l);
    for (const c of CTX_LADDER.filter(c => c > cur && c <= cap).reverse()) {
      const trial = S.loadout.map(x => grp.includes(x) ? { ...x, ctx: c } : x);
      const q = await planFor(trial).catch(() => null);
      if (q && !q.error && (q.models || []).every(m => placeScore(m) >= 300)) {
        for (const x of grp) { x.ctx = c; x.ctx_auto = true; }
        cur = c; any = true;
      } else break;
    }
  }
  if (!silent) {
    if (!allGpu) {
      const pinned = lastMs.filter(m => placeScore(m) < 300)
        .map(m => S.loadout.find(x => x.name === m.name))
        .filter(l => l && l.offload < 1).map(l => l.name.split(':')[0]);
      toast(pinned.length
        ? `⚠ ${pinned.join(', ')} held by pinned gpu layers — set to auto to optimize`
        : '⚠ can\'t fit everything on GPU — ctx already at minimum; offload or remove a model', true);
    }
    else if (any) toast('⚡ optimized — ctx tuned to keep everything on GPU');
    else {
      const tuned = S.loadout.filter(l => l.ctx_auto).map(l => l.name.split(':')[0]);
      toast('already fastest — everything lands on GPU' +
        (tuned.length ? ` (ctx auto-tuned: ${tuned.join(', ')})` : ''));
    }
  }
  renderLoadout(); replan();
  return any;
}

function addToLoadout(spec) {
  if (S.live) exitLive(liveSpecs());   // editing leaves live, keeps the live set
  const isLocal = S.models.some(m => m.name === spec.name);
  const l = {
    iid: ++S.iid,
    name: spec.name,
    ctx: spec.ctx || 0,            // 0 = what the server would pick
    kv_type: spec.kv_type || S.serverKv,
    offload: spec.offload ?? 1.0,
    parallel: spec.parallel || 1,
    size_gb: spec.size_gb || 0,
    size_gib: spec.size_gib || 0,
    downloaded: isLocal || spec.downloaded === true,
  };
  S.loadout.push(l);
  colorFor(spec.name);
  renderLoadout(); renderPalette();
  schedulePlan();
  // tune it (and anything it displaced) to the fastest placement —
  // keep the new model's ctx high, then let the fixpoint shrink hogs.
  // Announce only the FINAL state — intermediate probes can contradict it.
  // One tuner at a time: two walking the same loadout undo each other.
  tuning = tuning.then(async () => {
    if (!S.loadout.includes(l)) return;
    await autoFit(l, { announce: false });
    await autoFitAll({ silent: true });
    const p = await planFor(S.loadout).catch(() => null);
    const off = (p?.models || []).filter(m => placeScore(m) < 300);
    if (off.length) {
      const anyPinned = off.some(m => {
        const x = S.loadout.find(y => (m.iids || []).length
          ? (m.iids || []).includes(y.iid) : y.name === m.name);
        return x && x.offload < 1;
      });
      toast(`⚠ ${[...new Set(off.map(m => m.name.split(':')[0]))].join(', ')} still off GPU`
        + ` — ${anyPinned ? 'gpu layers pinned; set to auto'
          : 'ctx at minimum — offload or remove a model'}`, true);
    } else {
      const tuned = S.loadout.filter(x => x.ctx_auto);
      if (tuned.length)
        toast(`⚡ fits on GPU — ctx auto-tuned: ${tuned.map(x =>
          `${x.name.split(':')[0]} ${fmtCtx(x.ctx)}`).join(', ')}`);
    }
    renderLoadout(); replan();
  }).catch(e => toast(e.message, true));
}
let tuning = Promise.resolve();
function removeFromLoadout(l) {
  S.loadout = S.loadout.filter(x => x !== l);
  if (!S.loadout.some(x => x.name === l.name)) { delete S.colors[l.name]; saveColors(); }
  renderLoadout(); renderPalette(); schedulePlan();
}

function knob(lm, label, inner) {
  const row = H('div', 'lm-row');
  row.appendChild(H('label', null, label));
  row.appendChild(inner);
  return row;
}

function loadoutCard(l, planned) {
  const color = colorFor(l.name);
  const d = H('div', 'lm' + (l.open ? ' open' : ''));
  const total = planned ? planned.total_gb : null;
  const head = H('div', 'lm-head');
  head.innerHTML = `
    <span class="lm-dot" style="background:${color};color:${color}"></span>
    <span class="lm-name" data-tip="${esc(l.name)}${planned ? ' → ' + esc(planned.placement || '') : ''}">${esc(l.name)}</span>
    ${l.ctx_auto ? `<span class="ctx-auto" data-tip="ctx auto-tuned to ${esc(fmtCtx(l.ctx))} (native ${esc(fmtCtx(planned?.ctx_native || 0))}) to fit GPU">⚡</span>` : ''}
    ${l.downloaded === false ? '<span class="chip pull" data-tip="not pulled yet — verify will download it">pull</span>' : ''}
    ${planned && planned.resident ? '<span class="chip ok" data-tip="already resident in ollama — showing the measured footprint">resident</span>' : ''}
    <span class="lm-total"${planned && planned.count > 1 ? ` data-tip="shared load: ${planned.count} identical instances — one ollama runner, slots summed, weights counted once"` : ''}>${total != null ? fmtSize(total) : '…'}</span>
    <span class="lm-chev">▶</span>
    <span class="lm-x" data-tip="remove">×</span>`;
  d.addEventListener('mouseenter', () => highlightModel(l.name));
  d.addEventListener('mouseleave', () => highlightModel(null));
  head.querySelector('.lm-x').addEventListener('click', ev => {
    ev.stopPropagation(); removeFromLoadout(l);
  });
  head.addEventListener('click', () => {
    l.open = !l.open;
    d.classList.toggle('open', l.open);
    if (l.open) {                      // accordion — one card open at a time
      for (const x of S.loadout) if (x !== l) x.open = false;
      d.parentElement.querySelectorAll('.lm.open').forEach(el => {
        if (el !== d) el.classList.remove('open');
      });
    }
  });
  d.appendChild(head);

  const body = H('div', 'lm-body');
  // --- auto-fit button: tune ctx to keep this model fully on GPU
  const fitBtn = H('button', 'lm-fit', '⚡ fit to GPU');
  fitBtn.setAttribute('data-tip', 'auto-tune context so this model lands on the fastest place (GPU)');
  fitBtn.addEventListener('click', async () => {
    fitBtn.disabled = true;
    const r = await autoFit(l);
    fitBtn.disabled = false;
    if (r === 'pinned')
      toast(`${l.name.split(':')[0]} — gpu layers pinned at ${Math.round(l.offload * 100)}%; set to auto`, true);
    else if (r === 'stuck')
      toast(`${l.name.split(':')[0]} — can't reach GPU even at min ctx; try lowering offload`, true);
    else if (!r)
      toast(`${l.name.split(':')[0]} — already on the fastest placement`);
    renderLoadout(); replan();
  });
  const fitRow = H('div', 'lm-row');
  fitRow.appendChild(fitBtn);
  body.appendChild(fitRow);
  // --- context knob
  const ctxRow = H('div', 'lm-row');
  const ctxLbl = H('label', null, 'context');
  ctxRow.appendChild(ctxLbl);
  const ctxSlider = H('input'); ctxSlider.type = 'range';
  const native = planned?.ctx_native || 0;
  if (l.ctx_auto)
    ctxLbl.insertAdjacentHTML('beforeend',
      ` <span class="ctx-auto" data-tip="ctx auto-tuned from native ${esc(fmtCtx(native))} to keep it on GPU">⚡</span>`);
  const ctxMax = native || 1048576;
  // powers-of-2 rungs: every stop is a real ctx value, low end keeps
  // fine granularity (that's where auto-fit lands)
  const CTX_RUNGS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144,
                     524288, 1048576];
  const rungs = CTX_RUNGS.filter(r => r <= ctxMax);
  if (!rungs.includes(ctxMax)) rungs.push(ctxMax);
  const toCtx = v => rungs[Math.round(v)] ?? rungs[rungs.length - 1];
  const toVal = c => {
    if (!c) return rungs.length - 1;
    const i = rungs.findIndex(r => r >= c);
    return i < 0 ? rungs.length - 1 : i;
  };
  ctxSlider.min = 0; ctxSlider.max = rungs.length - 1; ctxSlider.step = 1;
  ctxSlider.value = toVal(l.ctx || planned?.ctx);
  const ctxVal = H('input'); ctxVal.type = 'text'; ctxVal.className = 'val mono';
  ctxVal.value = l.ctx ? fmtCtx(l.ctx) : 'auto';
  ctxVal.style.width = '70px'; ctxVal.style.border = 'none'; ctxVal.style.background = 'transparent';
  ctxSlider.addEventListener('input', () => {
    l.ctx = toCtx(+ctxSlider.value); l.ctx_auto = false;
    ctxVal.value = fmtCtx(l.ctx);
    schedulePlan();
  });
  ctxVal.addEventListener('change', () => {
    const c = parseCtx(ctxVal.value);
    l.ctx = c || 0; l.ctx_auto = false;
    ctxSlider.value = toVal(l.ctx || planned?.ctx);
    ctxVal.value = l.ctx ? fmtCtx(l.ctx) : 'auto';
    schedulePlan();
  });
  ctxSlider.setAttribute('data-tip', 'context length — KV cache scales with this');
  ctxRow.appendChild(ctxSlider); ctxRow.appendChild(ctxVal);
  body.appendChild(ctxRow);
  const ticks = H('div', 'ctx-ticks');
  rungs.forEach((r, i) => {
    const last = rungs.length - 1;
    if (i !== last && (i % 2 || i > last - 3)) return;  // every other + last, no crowding
    const t = H('span', null, fmtCtx(r));
    const pct = rungs.length > 1 ? 100 * i / (rungs.length - 1) : 0;
    t.style.left = pct + '%';
    if (pct === 0) t.style.transform = 'none';
    else if (pct === 100) t.style.transform = 'translateX(-100%)';
    ticks.appendChild(t);
  });
  body.appendChild(ticks);
  const nativeLbl = H('div', null,
    `<span style="font-size:9.5px;color:var(--dim);font-family:var(--mono)">native ${native ? fmtCtx(native) : '?'} · server default ${S.serverCtx ? fmtCtx(S.serverCtx) : 'by VRAM'}</span>`);
  nativeLbl.style.marginLeft = '82px';
  body.appendChild(nativeLbl);

  // --- kv type
  const kvSel = H('select');
  for (const t of ['q8_0', 'f16', 'q4_0']) {
    const o = H('option', null, t + (t === S.serverKv ? ' (server)' : ''));
    o.value = t; if (l.kv_type === t) o.selected = true;
    kvSel.appendChild(o);
  }
  kvSel.addEventListener('change', () => { l.kv_type = kvSel.value; schedulePlan(); });
  kvSel.setAttribute('data-tip', 'KV cache quantization — server default wins if the load overrides it');
  body.appendChild(knob(l, 'kv cache', kvSel));

  // --- offload slider
  const offRow = H('div', 'lm-row');
  offRow.appendChild(H('label', null, 'gpu layers'));
  const offS = H('input'); offS.type = 'range';
  offS.min = 0; offS.max = 100; offS.value = Math.round(l.offload * 100);
  const offV = H('span', 'val mono', l.offload >= 1 ? 'auto' : Math.round(l.offload * 100) + '%');
  offS.setAttribute('data-tip', 'fraction of layers forced onto GPU — auto lets the scheduler decide');
  offS.addEventListener('input', () => {
    l.offload = +offS.value >= 100 ? 1.0 : +offS.value / 100;
    offV.textContent = l.offload >= 1 ? 'auto' : offS.value + '%';
    schedulePlan();
  });
  offRow.appendChild(offS); offRow.appendChild(offV);
  body.appendChild(offRow);

  // --- parallel slots
  const parSel = H('select');
  for (const n of [1, 2, 4]) { const o = H('option', null, n + (n === 1 ? ' slot' : ' slots')); o.value = n; if (l.parallel === n) o.selected = true; parSel.appendChild(o); }
  parSel.addEventListener('change', () => { l.parallel = +parSel.value; schedulePlan(); });
  parSel.setAttribute('data-tip', 'concurrent request slots — multiplies the KV cache');
  body.appendChild(knob(l, 'parallel', parSel));

  // --- size of the files
  const file = fileGib(l) || l.size_gib || (l.size_gb || 0) / 1.073741824;
  if (file) {
    const fr = H('div', 'lm-row');
    fr.appendChild(H('label', null, 'file size'));
    const v = H('span', 'val', `${fmtSize(file)}${l.downloaded === false ? ' <span class="dim">to download</span>' : ''}`);
    v.style.width = 'auto';
    v.setAttribute('data-tip', `what the model takes on the drive (${fmtSizeDec(file * 1.073741824)})`);
    fr.appendChild(v);
    body.appendChild(fr);
  }

  // --- breakdown bar
  if (planned) {
    const br = H('div', 'lm-break');
    const parts = [['weights', planned.weights_gb - (planned.cpu_weights_gb || 0)],
                   ['aux', planned.aux_gb || planned.extra_gb || 0], ['kv', planned.kv_gb],
                   ['state', planned.state_gb || 0], ['compute', planned.compute_gb],
                   ['cpu-map', planned.cpu_weights_gb || 0]];
    // a resident model's total is measured, not the predicted anatomy —
    // scale the parts to it so the bar doesn't overflow
    const psum = parts.reduce((a, p) => a + p[1], 0);
    const pscale = planned.resident && psum > planned.total_gb
      ? planned.total_gb / psum : 1;
    const partTip = { 'cpu-map': 'cpu-mapped weight tables (PLE/expert side-tables) — mmap\'d in host RAM by design, compute still runs on GPU',
      kv: 'KV cache — scales with ctx', compute: 'scratch/compute buffers',
      aux: 'mmproj/draft-model blobs', weights: 'weight bytes resident on GPU',
      state: 'fixed recurrent/SSM state' };
    for (const [part, gb] of parts) {
      if (!gb) continue;
      const i = H('i');
      i.style.width = (100 * gb * pscale / planned.total_gb) + '%';
      i.style.background = partFill(color, part);
      i.setAttribute('data-tip', `${part} ${fmtSize(gb * pscale)}${pscale !== 1 ? ' est.' : ''}${partTip[part] ? ' — ' + partTip[part] : ''}`);
      br.appendChild(i);
    }
    body.appendChild(br);
    const leg = H('div', 'lm-legend');
    leg.innerHTML = parts.filter(p => p[1] > 0.01)
      .map(([p, g]) => `<span${partTip[p] ? ` data-tip="${partTip[p]}"` : ''}>${p === 'cpu-map' ? 'cpu-map(RAM)' : p} ${fmtSize(g * pscale)}</span>`).join('')
      + `<span style="margin-left:auto;color:${'var(--accent)'}">${esc(planned.placement)}</span>`;
    body.appendChild(leg);
    // where the load actually lands — per-device segment map (same data
    // as the GPU/RAM bar hovers, but visible without hovering)
    const devs = [];
    for (const s of (S.plan?.slots || [])) {
      const mine = (s.segments || []).filter(sg => sg.model === l.name && sg.gb > 0.01);
      if (!mine.length) continue;
      const byPart = {};
      for (const sg of mine) byPart[sg.part] = (byPart[sg.part] || 0) + sg.gb;
      devs.push({ lbl: s.kind === 'gpu' ? `gpu${s.index}` : 'ram',
                  cap: s.capacity_gb, parts: byPart,
                  total: mine.reduce((a, sg) => a + sg.gb, 0) });
    }
    if (devs.length) {
      const pl = H('div', 'lm-place');
      pl.innerHTML = `<div class="lp-title">▸ placement — ${esc(planned.placement)}</div>`
        + devs.map(d => `<div class="lp-row"><span class="lp-dev">${d.lbl}</span>`
          + `<span class="lp-bar">${Object.entries(d.parts).map(([p, g]) =>
              `<i style="width:${100 * g / Math.max(d.cap, 0.01)}%;background:${partFill(color, p)}" data-tip="${p} ${fmtSize(g)}"></i>`).join('')}</span>`
          + `<b>${fmtSize(d.total)}</b>`
          + `<span class="lp-parts">${Object.entries(d.parts).map(([p, g]) => `${p} ${fmtSize(g)}`).join(' · ')}</span>`
          + `</div>`).join('');
      body.appendChild(pl);
    }
    const warns = planned.warnings || [];
    if (warns.length) {
      const nb = H('div', 'lm-notes');
      for (const w of warns) {
        const isWarn = /exceed|clamp|over capacity|won't fit/i.test(w);
        nb.appendChild(H('div', 'lm-note' + (isWarn ? ' warn' : ''),
          (isWarn ? '⚠ ' : 'ℹ ') + esc(w)));
      }
      body.appendChild(nb);
    }
  }
  if (l.downloaded === false) {
    const pg = S.pulls[l.name];
    if (pg && pg.status !== 'done' && pg.status !== 'error') {
      const w = H('div', 'lm-pending');
      w.innerHTML = `↓ ${esc(pullStatus(pg))}${pg.pct != null ? ` · ${pg.pct}%` : ''}`
        + `${pg.total_gb > 0 ? ` · ${fmtSizeDec(pg.done_gb)} / ${fmtSizeDec(pg.total_gb)}` : ''}`
        + `<div class="vbar"><i style="width:${pg.pct || 0}%"></i></div>`;
      body.appendChild(w);
    } else {
      body.appendChild(H('div', 'lm-pending', '↓ ' + esc(
        `not downloaded — will pull ≈${fmtSizeDec(planned?.download_gb || l.size_gb || 0)} on test`)));
    }
  }
  d.appendChild(body);
  return d;
}

function fmtCtx(c) { return c >= 1024 ? (c / 1024).toFixed(c % 1024 ? 1 : 0) + 'k' : String(c); }
const pullStatus = s => (s.status || 'pulling').replace(/ [0-9a-f]{8,}$/, '');
function parseCtx(s) {
  const m = String(s).trim().toLowerCase().match(/^([\d.]+)\s*([km])?$/);
  if (!m) return 0;
  return Math.round(parseFloat(m[1]) * (m[2] === 'm' ? 1048576 : m[2] === 'k' ? 1024 : 1));
}

// colorful digest of the whole-machine state — placement, resources,
// whether this exact config was verified on hardware, what to do next
const dispName = mn => {
  const inst = (S.instances || []).find(x => rowKey(x) === mn);
  const raw = inst?.name || mn;
  if (inst && (inst.provider || 'ollama') !== 'ollama')
    return raw.length > 30 ? raw.slice(0, 27) + '…' : raw;
  const base = raw.split(':')[0].split('/').pop();
  const clash = S.loadout.some(l => l.name !== raw && l.name.split(':')[0].split('/').pop() === base)
    || liveRows().some(m => m.name !== raw && m.name.split(':')[0].split('/').pop() === base);
  const tag = raw.includes(':') ? raw.split(':')[1] : '';
  return clash && tag ? `${base}:${tag}` : base;
};

function sysDigest(v) {
  if (!S.loadout.length) return '';
  const rows = (v?.models || []).map(m => {
    const s = placeScore(m);
    const cls = s >= 300 ? 'ok' : s >= 200 ? 'warn' : 'bad';
    const l = S.loadout.find(x => x.name === m.name);
    const capped = l?.ctx_auto || (m.warnings || []).some(w => /clamp/i.test(w));
    const ctx = `<span class="sd-ctx" data-tip="context ${m.ctx.toLocaleString()}${capped ? ' — capped to fit (native ' + fmtCtx(m.ctx_native || m.ctx) + ')' : ''}">`
      + `${fmtCtx(m.ctx)}${capped ? '<span class="ctx-auto">⚡</span>' : ''}</span>`;
    const dup = (m.count || 1) > 1 ? ` <span class="ctx-auto">×${m.count}</span>` : '';
    return `<div class="sd-row"><span class="sd-name" style="color:${colorFor(m.name)}" data-tip="${esc(m.name)}">${esc(dispName(m.name))}${dup}</span>`
      + ctx
      + `<span class="sd-place ${cls}">${esc(m.placement || '?')}</span></div>`;
  }).join('');
  const gs = (v?.slots || []).filter(s => s.kind === 'gpu');
  const ram = (v?.slots || []).find(s => s.kind === 'ram');
  const vu = gs.reduce((a, s) => a + s.used_gb + s.system_gb, 0);
  const vc = gs.reduce((a, s) => a + s.capacity_gb, 0);
  const ru = ram ? ram.used_gb + ram.system_gb : 0;
  const rc = ram ? ram.capacity_gb : 0;
  const pcls = (u, c) => u > c ? 'bad' : c && u / c > .85 ? 'warn' : 'ok';
  const res = `<div class="sd-res">vram <b class="${pcls(vu, vc)}">${vu.toFixed(1)}<span class="dim">/${vc.toFixed(1)} GiB</span></b>`
    + ` · ram <b class="${pcls(ru, rc)}">${ru.toFixed(1)}<span class="dim">/${rc.toFixed(1)} GiB</span></b></div>`;
  const lines = [];
  // verified on hardware? same model set + same resolved ctx in a past run
  const cur = (v?.models || []).map(m => `${m.name}@${m.ctx}`).sort().join(',');
  const ver = S.verifs.find(x => {
    const models = x.plan?.models || x.plan?.plan?.models || [];   // {specs,plan} wrap
    const pm = models.map(m => `${m.name}@${m.ctx}`).sort().join(',');
    return pm && pm === cur && (x.results?.models || []).some(m => m.error_pct != null);
  });
  lines.push(ver
    ? `<div class="sd-line ok">✓ tested on hardware — #${ver.id}${ver.results?.avg_abs_error_pct != null ? ` · avg ±${ver.results.avg_abs_error_pct}%` : ''}</div>`
    : `<div class="sd-line">○ not tested on hardware yet — ⚡ test measures the real footprint</div>`);
  const freeV = gs.reduce((a, s) => a + Math.max(0, s.free_gb), 0);
  const freeR = ram ? Math.max(0, ram.free_gb) : 0;
  lines.push(`<div class="sd-line dim">headroom ≈ ${freeV.toFixed(0)} GiB vram · ${freeR.toFixed(0)} GiB ram${freeV > 3 ? ' — a small model still fits' : ''}</div>`);
  const offGpu = (v?.models || []).filter(m => placeScore(m) < 300);
  const pinnedN = [], needN = [];
  for (const m of offGpu) {
    const l = S.loadout.find(x => (m.iids || []).length
      ? (m.iids || []).includes(x.iid) : x.name === m.name);
    (l && l.offload < 1 ? pinnedN : needN).push(dispName(m.name));
  }
  if (offGpu.length <= 3) {
    for (const m of offGpu) {
      const l = S.loadout.find(x => (m.iids || []).length
        ? (m.iids || []).includes(x.iid) : x.name === m.name);
      lines.push(`<div class="sd-line warn">⚠ ${esc(dispName(m.name))} not fully on GPU${l && l.offload < 1 ? ` — gpu layers pinned ${Math.round(l.offload * 100)}%` : ' — hit optimize or free VRAM'}</div>`);
    }
  } else {
    if (needN.length)
      lines.push(`<div class="sd-line warn" data-tip="${esc(needN.join(', '))}">⚠ ${needN.length} models not fully on GPU — hit optimize or free VRAM</div>`);
    if (pinnedN.length)
      lines.push(`<div class="sd-line warn" data-tip="${esc(pinnedN.join(', '))}">⚠ ${pinnedN.length} held by pinned gpu layers — set to auto</div>`);
  }
  const cpuMap = (v?.models || []).reduce((a, m) => a + (m.cpu_weights_gb || 0), 0);
  if (!offGpu.length && cpuMap > 0.05)
    lines.push(`<div class="sd-line dim" data-tip="PLE/expert side-tables are mapped from the file: rows are read from disk when needed and stay in RAM while there is room. The plan reserves RAM for all of it; compute still runs 100% on GPU">▣ ${cpuMap.toFixed(1)} GiB tables outside VRAM, read from disk as needed — by design, not an offload</div>`);
  if (ram && ru > rc)
    lines.push(`<div class="sd-line bad">⛔ over RAM by ${(ru - rc).toFixed(1)} GiB</div>`);
  return `<div class="sysd">${rows}${res}${lines.join('')}</div>`;
}

// ------------------------------------------------------- LIVE mode
// Real state only: nvidia-smi usage + ollama ps. Nothing simulated.
// estimated per-GPU share of a resident model's vram — ollama doesn't
// report the split, so distribute each model's total by GPU usage weights
const gpuWeight = i => {
  const used = (S.hw.gpus || []).map(g => g.used_gb || 0);
  const tot = used.reduce((a, x) => a + x, 0);
  return tot > 0 ? (used[i] || 0) / tot : 1 / Math.max(1, used.length);
};
// enrich live models with the plan's cpu-mapped weight share so the RAM
// bar / CPU badge can tell host-mmap'd tables from real layer offload
async function loadLivePlan() {
  const specs = liveSpecs();
  S.liveCpuMap = {};
  if (!specs.length) return;
  const p = await planFor(specs).catch(() => null);
  for (const m of (p?.models || [])) S.liveCpuMap[m.name] = m.cpu_weights_gb || 0;
}
function liveSlots() {
  // oldest runner process first: bars and chips read in load order
  const res = [...liveRows()].sort((a, b) => (a.pids?.[0] ?? Infinity) - (b.pids?.[0] ?? Infinity) || 0);
  res.forEach(m => colorFor(rowKey(m)));   // the board draws before the side panel does
  // per-GPU runner bytes come measured from the runtime providers. Rows
  // without a per-GPU attribution (non-NVIDIA, process scan races) fall
  // back to their reported footprint spread by slot order.
  const slots = S.hw.gpus.map((g, i) => {
    const used = g.used_gb || 0;
    const segs = [];
    let attr = 0;
    for (const m of res) {
      const key = rowKey(m);
      const total = psMeasuredVram(m) ?? (m.vram_gb || 0);
      const raw = m.vram_per_gpu
        ? (+m.vram_per_gpu[g.index] || 0)
        : total * gpuWeight(i);
      const share = Math.min(raw, Math.max(0, used - attr));
      if (share > 0.01) { segs.push({ model: key, part: 'weights', gb: share }); attr += share; }
    }
    return { kind: 'gpu', index: g.index, name: g.name, capacity_gb: g.vram_gb,
      system_gb: Math.max(0, used - attr), used_gb: attr, free_gb: g.free_gb,
      pct: g.vram_gb ? 100 * used / g.vram_gb : 0, segments: segs };
  });
  // Host RAM is measured per process for external runtimes. For ollama,
  // ps only gives the aggregate size, so keep the calibrated cpu-map /
  // host split from the live plan.
  const ramSegs = res.flatMap(m => {
    const key = rowKey(m);
    const hostGb = rowRam(m);
    if (hostGb <= 0.05 && (m.ram_rss_gb || 0) <= 0.05) return [];
    if ((m.provider || 'ollama') !== 'ollama')
      return [{ model: key, part: m.meta?.cpu_moe ? 'experts' : 'host', gb: hostGb }];
    const allocGb = m.ram_alloc_gb ?? hostGb;
    const cm = Math.min(allocGb, (S.liveCpuMap || {})[m.name] || 0);
    const rest = allocGb - cm;
    // ps does not count runner host overhead at all (a full-GPU model often
    // shows size == vram). Add measured RSS beyond the runtime allocation as
    // an explicit host segment — real resident bytes, never a CPU-offload badge.
    const extraRss = Math.max(0, hostGb - allocGb);
    return [
      cm > 0.05 ? { model: key, part: 'cpu-map', gb: cm } : null,
      rest > 0.05 ? { model: key, part: cm > 0.05 ? 'host' : 'weights', gb: rest } : null,
      extraRss > 0.05 ? { model: key, part: 'host', gb: extraRss } : null,
    ].filter(Boolean);
  });
  const ramUsed = ramSegs.reduce((a, s) => a + s.gb, 0);
  slots.push({ kind: 'ram', index: -1, name: 'System RAM',
    capacity_gb: S.hw.ram_total_gb, system_gb: Math.max(0, (S.hw.ram_used_gb || 0) - ramUsed),
    used_gb: ramUsed, free_gb: 0, pct: 0, segments: ramSegs });
  return slots;
}
const curSlots = () => S.live ? liveSlots() : (S.plan?.slots || []);
const until = iso => {
  if (!iso) return '—';
  const ms = new Date(iso) - Date.now();
  if (ms > 30 * 864e5 || ms <= 0) return ms <= 0 ? 'expired' : '∞ kept';
  const m = Math.round(ms / 6e4);
  return m < 90 ? `in ${m}m` : `in ${Math.round(m / 60)}h`;
};
// live model set → editable loadout specs (the "capture into sim" path)
const liveSpecs = (exclude) => (S.ps || [])
  .filter(m => !exclude || !exclude(m))
  .map(m => ({ iid: ++S.iid, name: m.name, ctx: m.context_length || 0,
    kv_type: S.serverKv,
    offload: 1.0, parallel: 1, size_gb: 0, size_gib: m.size_gb || 0,
    downloaded: true }));
function enterLive() {
  S.live = true;
  const lb = $('#btn-live');
  if (lb) { lb.classList.add('on'); lb.dataset.tip = 'live — real inference state; click to simulate'; }
  renderPalette();
  clearTimeout(S.liveTimer);
  const mine = ++liveSeq;
  // next frame is scheduled after this one lands — a slow box is never
  // asked twice at once, and a hidden tab doesn't wake the GPU driver
  const tick = async () => {
    if (!document.hidden) {
      await Promise.all([loadHw(), loadModels()]).catch(() => {});
      await loadLivePlan().catch(() => {});
      if (mine !== liveSeq) return;
      renderMachine(); renderLoadout(); paletteIfChanged();
    }
    if (mine === liveSeq) S.liveTimer = setTimeout(tick, 2500);
  };
  tick();
}
let liveSeq = 0;
function exitLive(specs) {
  if (!S.live) return;
  S.live = false;
  const lb = $('#btn-live');
  if (lb) { lb.classList.remove('on'); lb.dataset.tip = 'show the real inference state — read only'; }
  clearTimeout(S.liveTimer); liveSeq++;
  S.liveCpuMap = {};
  if (specs) { S.loadout = specs; for (const l of specs) colorFor(l.name); }
  renderPalette(); renderLoadout(); renderMachine(); schedulePlan();
}
function renderLive() {
  const body = $('#loadout-body'), foot = $('#loadout-foot');
  const res = liveRows();
  body.innerHTML = '';
  if (!res.length) {
    body.innerHTML = `<div class="loc-empty"><span class="big">▣</span>
      nothing resident —<br>no runtime has models loaded</div>`;
  }
  for (const m of res) {
    const key = rowKey(m);
    const provider = m.provider || 'ollama';
    const isOllama = provider === 'ollama';
    const busy = S.busy[key];
    const stopping = m.status === 'stopping' || busy === 'stopping' || busy === 'unloading';
    const loading = m.status === 'loading' || busy === 'loading';
    const measVram = psMeasuredVram(m);
    const shownTotal = (measVram ?? (m.vram_gb || 0)) + liveHostRam(m) || (m.size_gb || 0);
    const color = colorFor(key);
    const d = H('div', 'lm live open');
    const head = H('div', 'lm-head');
    const chip = stopping ? '<span class="chip warn">Stopping…</span>'
      : loading ? '<span class="chip warn">loading…</span>'
      : `<span class="chip ok">${isOllama ? 'live' : esc(provider)}</span>`;
    const canUnload = isOllama && m.can_unload !== false;
    const xDisabled = !canUnload || stopping || busy;
    const xBtn = isOllama
      ? `<button class="lm-x" ${xDisabled ? 'disabled' : ''}
          data-tip="${xDisabled ? 'already stopping — the runner is exiting' : 'unload from ollama'}">×</button>`
      : '';
    const nameTip = `${m.name}\n${provider}${m.endpoint ? `\n${m.endpoint}` : ''}${m.pid ? `\npid ${m.pid}` : ''}`;
    head.innerHTML = `
      <span class="lm-dot" style="background:${color};color:${color}"></span>
      <span class="lm-name" data-tip="${esc(nameTip)}">${esc(dispName(key))}</span>
      ${chip}
      <span class="lm-total">${fmtSize(shownTotal)}</span>
      ${xBtn}`;
    d.addEventListener('mouseenter', () => highlightModel(key));
    d.addEventListener('mouseleave', () => highlightModel(null));
    head.querySelector('.lm-x')?.addEventListener('click', ev => {
      ev.stopPropagation();
      if (!ev.currentTarget.disabled) confirmUnload(m);
    });
    d.appendChild(head);
    const b = H('div', 'lm-body');
    const ram = rowRam(m);
    const partialGpu = isOllama && /%\s*GPU/.test(m.processor || '') && !m.processor.startsWith('100');
    // key present = plan attributed this model's host share; cmGb ≤ 0.05
    // then means ~no cpu-mapped tables → the share is real layer offload
    const planKnown = m.name in (S.liveCpuMap || {});
    const cmGb = (S.liveCpuMap || {})[m.name] || 0;
    const realOffload = planKnown && cmGb <= 0.05;
    const vramDiff = measVram != null && Math.abs(measVram - (m.vram_gb || 0)) > 0.15 * (m.vram_gb || 0);
    const measTip = isOllama
      ? `measured runner VRAM (nvidia-smi per-process)\nollama ps reports ${fmtSize(m.vram_gb)} — it under-counts\nmulti-blob archs; the bar shows the real footprint`
      : `measured server VRAM — nvidia-smi per-process bytes`;
    const procLabel = m.processor || m.meta?.backend || '—';
    const procTip = partialGpu
      ? ` data-tip="ps counts host-RAM bytes as 'CPU' — ${realOffload ? 'here that share is offloaded layers: real CPU compute, slower inference' : 'for models with cpu-mapped tables that share is mmap\'d weights, not offloaded compute'}"`
      : (!isOllama && m.meta?.backend ? ` data-tip="backend: ${esc(m.meta.backend)}"` : '');
    const endpointHost = (m.endpoint || '').replace(/^https?:\/\//, '');
    const stateRows = isOllama
      ? `<div class="llr"><span>until</span><b>${stopping ? 'when the runner exits' : esc(until(m.expires_at))}</b></div>`
      : (m.endpoint
        ? `<div class="llr"><span>endpoint</span><b><a href="${esc(m.endpoint)}" target="_blank" rel="noopener">${esc(endpointHost)}</a>${m.pid ? ` <span class="dim">· pid ${m.pid}</span>` : ''}</b></div>`
        : (m.pid ? `<div class="llr"><span>process</span><b>pid ${m.pid}</b></div>` : ''));
    const slotsRow = !isOllama && m.total_slots
      ? `<div class="llr"><span>slots</span><b>${m.processing || 0} / ${m.total_slots} busy</b></div>` : '';
    const speedRow = m.meta?.tok_s || m.meta?.phase
      ? `<div class="llr"><span>now</span><b>${esc(m.meta.phase || 'busy')}${m.meta.tok_s ? ` · ${m.meta.tok_s} tok/s` : ''}${m.meta.ctx_used ? ` <span class="dim">· ${m.meta.ctx_used.toLocaleString()} tokens in context</span>` : ''}</b></div>` : '';
    const ctxRow = (() => {
      if (!m.context_length) return `<div class="llr"><span>ctx</span><b>—</b></div>`;
      if (!isOllama) {
        const tip = `per-slot context reported by the server${m.meta?.cmd_ctx ? `\nstarted with ${fmtCtx(m.meta.cmd_ctx)}` : ''}\n${m.total_slots ? `${m.total_slots} slot${m.total_slots === 1 ? '' : 's'} share that pool (exact split depends on unified-KV mode)` : ''}`;
        return `<div class="llr"><span>ctx</span><b>${m.context_length.toLocaleString()} ` +
          `<i class="ctx-tag" data-tip="${esc(tip)}">(server)</i></b></div>`;
      }
      const labels = { native: 'native max', env: 'env default', modelfile: 'modelfile param',
                       default: 'ollama default', explicit: 'num_ctx at load' };
      const lbl = labels[m.ctx_tag];
      if (!lbl) return `<div class="llr"><span>ctx</span><b>${m.context_length.toLocaleString()}</b></div>`;
      const how = {
        native: `clamped to the model's native context_length${m.ctx_native ? ` = ${fmtCtx(m.ctx_native)}` : ''} — the runner asked for more (env${S.serverCtx ? ` ${fmtCtx(S.serverCtx)}` : ''} ≥ native)`,
        env: `OLLAMA_CONTEXT_LENGTH env${S.serverCtx ? ` = ${fmtCtx(S.serverCtx)}` : ''} — no explicit num_ctx, no Modelfile param`,
        modelfile: `Modelfile num_ctx parameter — no explicit num_ctx at load`,
        default: `ollama built-in 4096 — no explicit num_ctx, no Modelfile param, env unset`,
        explicit: `explicit num_ctx passed at load (verify --ctx / api options) — nothing else applies`,
      }[m.ctx_tag] || 'origin unknown';
      const tip = `num_ctx = ${m.context_length.toLocaleString()} — ${lbl}\n` +
        `${how}\n\nresolution order:\n· explicit num_ctx at load\n· Modelfile num_ctx param\n` +
        `· OLLAMA_CONTEXT_LENGTH env${S.serverCtx ? ` = ${fmtCtx(S.serverCtx)}` : ' (unset)'}\n` +
        `· clamp to native context_length`;
      return `<div class="llr"><span>ctx</span><b>${m.context_length.toLocaleString()} ` +
        `<i class="ctx-tag" data-tip="${esc(tip)}">(${esc(m.ctx_tag)})</i></b></div>`;
    })();
    let noteHtml = '';
    if (!isOllama) {
      const notes = [];
      if (m.meta?.cpu_moe) notes.push(provider === 'basalt' ? 'experts live on the GPUs and in RAM, the rest is read from disk when needed' : 'cpu-mapped expert tables — compute split by tensor override');
      if (m.detail) notes.push(esc(m.detail));
      if (!m.can_unload) notes.push('monitor-only — lifecycle belongs to the server process');
      if (notes.length) noteHtml = `<div class="llr"><span>note</span><b class="dim">${notes.join('<br>')}</b></div>`;
    } else if (partialGpu && cmGb > 0.3) {
      noteHtml = `<div class="llr"><span>note</span><b class="dim">${fmtSize(cmGb)} cpu-mapped tables —<br>compute still all-GPU</b></div>`;
    } else if (partialGpu && ram > 0.3 && realOffload) {
      noteHtml = `<div class="llr"><span>note</span><b class="dim">${fmtSize(ram)} real CPU offload —<br>layers spilled to RAM (slower)</b></div>`;
    } else if (partialGpu && ram > 0.3) {
      noteHtml = `<div class="llr"><span>note</span><b class="dim">ram share = likely cpu-mapped<br>tables — 'simulate' shows split</b></div>`;
    }
    const file = fileGib(m), disk = onDisk(m), parts = Object.entries(m.disk_parts || {});
    const diskTip = 'weights that are in neither VRAM nor RAM — read from the drive each time they are needed'
      + (parts.length > 1 ? '\n' + parts.map(([k, gb]) => `· ${k} ${fmtSize(gb)}`).join('\n') : '')
      + (m.disk_est ? (isOllama ? '\nestimate: tables ollama leaves out of VRAM, minus the file pages its runner has in RAM'
        : '\nestimate, good to about 10%') : '')
      + '\nvram and ram also hold caches, buffers and copies, so the rows can add up to more than the file';
    b.innerHTML = `<div class="lm-live-rows">`
      + (file ? `<div class="llr"><span>file size</span><b data-tip="${esc(`what the model takes on the drive (${fmtSizeDec(file * 1.073741824)}), loaded or not${m.model_path ? `\n${m.model_path}` : ''}`)}">${fmtSize(file)}</b></div>` : '')
      + `<div class="llr"><span>vram</span><b>${fmtSize(measVram ?? (m.vram_gb || 0))}`
      + (vramDiff ? ` <i class="ctx-tag" data-tip="${esc(measTip)}">(measured)</i>` : '') + `</b></div>`
      + `<div class="llr"><span>ram</span><b data-tip="${esc(isOllama ? 'host memory in use — the larger of the ollama-reported host share and measured runner RSS' : 'proportional host memory (PSS) · plain RSS after it')}">${fmtSize(liveHostRam(m))}${m.ram_rss_gb && Math.abs((m.ram_rss_gb || 0) - liveHostRam(m)) > 0.05 ? ` <span class="dim">· ${fmtSize(m.ram_rss_gb)} rss</span>` : ''}</b></div>`
      + (disk ? `<div class="llr"><span>only on disk</span><b class="warn" data-tip="${esc(diskTip)}">${m.disk_est ? '≈ ' : ''}${fmtSize(disk)}</b></div>`
        + (parts.length > 1 ? parts.map(([k, gb]) => `<div class="llr sub"><span>└ ${esc(k)}</span><b>${fmtSize(gb)}</b></div>`).join('') : '') : '')
      + `<div class="llr"><span>processor</span><b${procTip}>${esc(procLabel)}</b></div>`
      + stateRows + slotsRow + speedRow + ctxRow + noteHtml
      + `</div>`;
    d.appendChild(b);
    body.appendChild(d);
  }
  const gs = liveSlots().filter(s => s.kind === 'gpu');
  const vu = gs.reduce((a, s) => a + s.used_gb + s.system_gb, 0);
  const vc = gs.reduce((a, s) => a + s.capacity_gb, 0);
  const ram = liveSlots().find(s => s.kind === 'ram');
  const diskSum = res.reduce((a, m) => a + onDisk(m), 0);
  const rows = res.map(m => {
    const key = rowKey(m);
    return `<div class="sd-row"><span class="sd-name" style="color:${colorFor(key)}" data-tip="${esc(m.name)} · ${esc(m.provider || 'ollama')}">${esc(dispName(key))}</span>`
      + `<span class="sd-ctx">${m.context_length ? esc(fmtCtx(m.context_length)) : esc(m.provider || '')}</span>`
      + `<span class="sd-place ok">${fmtSize(psMeasuredVram(m) ?? (m.vram_gb || 0))} vram</span></div>`;
  }).join('');
  foot.innerHTML = `
    <div class="verdict ok"><span class="v-dot live"></span><span>LIVE — real inference state</span></div>
    <div class="sysd">${rows}
      <div class="sd-res">vram <b>${vu.toFixed(1)}<span class="dim">/${vc.toFixed(1)} GiB</span></b>
        · ram <b>${((ram?.used_gb || 0) + (ram?.system_gb || 0)).toFixed(1)}<span class="dim">/${(ram?.capacity_gb || 0).toFixed(1)} GiB</span></b>
        ${diskSum ? `<span style="white-space:nowrap" data-tip="weights in neither VRAM nor RAM, read from the drive when needed">· disk <b>${diskSum.toFixed(1)}<span class="dim"> GiB</span></b></span>` : ''}</div>
      <div class="sd-line dim">read-only — nvidia-smi + /proc + runtime APIs; edits capture ollama into sim</div>
    </div>
    <div class="foot-acts">
      <button id="btn-capture">↳ simulate this state</button>
      <button id="btn-exit-live">exit live</button>
    </div>`;
  const capBtn = $('#btn-capture');
  if (capBtn) {
    capBtn.dataset.tip = res.some(m => (m.provider || 'ollama') !== 'ollama')
      ? 'captures ollama-managed models into the simulator — external servers stay outside ollama and count as system occupancy'
      : 'capture the resident ollama set into an editable simulation';
    capBtn.addEventListener('click', () => {
      if (res.some(m => (m.provider || 'ollama') !== 'ollama'))
        toast('external servers stay outside the ollama simulation — their memory remains system occupancy');
      exitLive(liveSpecs());
    });
  }
  $('#btn-exit-live')?.addEventListener('click', () => exitLive());
}

function renderLoadout() {
  const body = $('#loadout-body');
  if (!body) return;
  if (S.live) { renderLive(); return; }
  body.innerHTML = '';
  if (!S.loadout.length) {
    body.innerHTML = `<div class="loc-empty"><span class="big">▣</span>
      drop models here to see<br>how they'd fit</div>`;
  }
  const planned = {};
  for (const m of S.plan?.models || [])
    for (const iid of (m.iids && m.iids.length ? m.iids : [null]))
      planned[iid ?? m.name] = m;
  for (const l of S.loadout)
    body.appendChild(loadoutCard(l, planned[l.iid] ?? planned[l.name]));

  // footer
  const foot = $('#loadout-foot');
  if (foot) {
    const v = S.plan;
    let cls = 'ok', vt = 'drop models to begin';
    if (S.loadout.length && v) {
      if (!v.fits) { cls = 'bad'; vt = v.verdict || 'over capacity'; }
      else if (v.verdict?.includes('cpu') || v.verdict?.includes('offload')) { cls = 'warn'; vt = v.verdict; }
      else { cls = 'ok'; vt = v.verdict || 'fits'; }
      if (v.error) { cls = 'bad'; vt = v.error; }
    }
    const pendingDl = S.loadout.filter(l => l.downloaded === false)
      .reduce((a, l) => a + ((v?.models || []).find(m => m.name === l.name)?.download_gb
        || l.size_gb || 0), 0);
    const armed = S.verifyArm && Date.now() - S.verifyArm < 8000;
    if (armed) setTimeout(() => { if (S.verifyArm) { S.verifyArm = 0; renderLoadout(); } },
      8000 - (Date.now() - S.verifyArm));
    foot.innerHTML = `
      <div class="verdict ${cls}"><span class="v-dot"></span><span>${esc(vt)}</span></div>
      ${sysDigest(v)}
      <div class="foot-acts">
        <button class="primary ${armed ? 'arm' : ''}" id="btn-verify" ${S.loadout.length && !S.verifying ? '' : 'disabled'}
          ${pendingDl && !armed ? `data-tip="will download ≈${fmtSizeDec(pendingDl)} before testing"` : ''}
          >${armed ? `↓ pull ≈${fmtSizeDec(pendingDl)} first — sure?`
            : `⚡ test on hardware${pendingDl ? ` · ↓${fmtSizeDec(pendingDl)}` : ''}`}</button>
        <button id="btn-optimize" data-tip="auto-tune contexts so the whole loadout lands on the fastest place (GPU)" ${S.loadout.length ? '' : 'disabled'}>optimize</button>
        <button id="btn-clear" ${S.loadout.length ? '' : 'disabled'}>clear</button>
      </div>
      <label style="display:flex;align-items:center;gap:6px;margin-top:7px;font-size:11px;color:var(--dim)">
        <input type="checkbox" id="keep-loaded"> keep models loaded after test
      </label>
      <div style="display:flex;gap:7px;margin-top:7px">
        <button id="btn-save" style="flex:1" ${S.loadout.length ? '' : 'disabled'}>save loadout…</button>
        <select id="loadout-pick" style="flex:1"><option value="">load…</option></select>
      </div>`;
    $('#btn-verify')?.addEventListener('click', () => {
      const pending = S.loadout.filter(l => l.downloaded === false);
      const armed = S.verifyArm && Date.now() - S.verifyArm < 8000;
      if (pending.length && !armed) {
        S.verifyArm = Date.now(); renderLoadout(); return;
      }
      S.verifyArm = 0; startVerify();
    });
    $('#btn-optimize')?.addEventListener('click', () => { tuning = tuning.then(() => autoFitAll()); });
    $('#btn-clear')?.addEventListener('click', () => {
      S.loadout = []; S.colors = {}; S.plan = null; saveColors(); saveLoadout();
      renderLoadout(); renderMachine();
    });
    $('#btn-save')?.addEventListener('click', async () => {
      promptDlg({ title: 'save loadout as', value: S.loadoutName || '', onOk: async name => {
        try {
          await api(`/api/loadouts/${encodeURIComponent(name)}`, {
            method: 'PUT', body: { spec: { models: S.loadout } } });
          S.loadoutName = name;
          toast(`saved “${name}”`);
          loadLoadouts();
        } catch (e) { toast(e.message, true); }
      } });
    });
    const pick = $('#loadout-pick');
    const fillPick = () => {
      pick.innerHTML = '<option value="">load…</option>';
      for (const lo of S.loadouts || []) {
        const o = H('option', null, lo.name); o.value = lo.name;
        pick.appendChild(o);
      }
      const om = H('option', null, '— manage…');
      om.value = '__manage';
      pick.appendChild(om);
    };
    fillPick();
    // stale-proof: quiet refresh before the dropdown opens — only rebuilds
    // options when the saved set actually changed
    pick.addEventListener('pointerdown', () => {
      api('/api/loadouts').then(d => {
        const los = d.loadouts || [];
        if (los.map(x => x.name).join() === (S.loadouts || []).map(x => x.name).join()) return;
        S.loadouts = los; fillPick();
      }).catch(() => {});
    });
    pick.addEventListener('change', async () => {
      const v = pick.value;
      pick.value = '';
      if (!v) return;
      if (v === '__manage') { showLoadouts(); return; }
      const d = await api('/api/loadouts');
      const lo = (d.loadouts || []).find(x => x.name === v);
      if (!lo) return;
      const apply = () => {
        S.loadout = (lo.spec.models || []).map(m => ({ open: false, ...m, iid: ++S.iid }));
        for (const m of S.loadout) colorFor(m.name);
        S.loadoutName = lo.name;
        renderLoadout(); schedulePlan();
      };
      if (S.loadout.length) confirmReplaceLoad(lo, apply);
      else apply();
    });
  }
}

// ------------------------------------------------------------------ machine
let hlModel = null;
function highlightModel(name) {
  if (hlModel === name) return;
  hlModel = name;
  highlight($('#machine-svg'), name);
}
function renderMachine() {
  const box = $('#machine-box');
  if (!box || !S.hw) return;
  let slots;
  if (S.live) {
    slots = liveSlots();
  } else if (S.plan?.slots?.length) {
    slots = S.plan.slots;
  } else {
    slots = S.hw.gpus.map(g => ({
      kind: 'gpu', index: g.index, name: g.name,
      capacity_gb: g.vram_gb, system_gb: g.used_gb + (S.hw.reserve?.gpu_gb || 0),
      used_gb: 0, free_gb: g.free_gb, pct: 0, segments: [],
    })).concat([{
      kind: 'ram', index: -1, name: 'System RAM',
      capacity_gb: S.hw.ram_total_gb, system_gb: S.hw.ram_used_gb + (S.hw.reserve?.ram_gb || 0),
      used_gb: 0, free_gb: 0, pct: 0, segments: [],
    }]);
  }
  const drawOpts = {
    highlight: hlModel,
    pulling: S.pulls,
    onSegHover: (text, ev) => tip(text, ev),
    onSegHoverMove: ev => tip(tipEl?.textContent, ev),
    onModelHover: n => {
      if (n === hlModel) return;
      highlightModel(n);
    },
  };
  drawOpts.onNodeClick = sel => {
    S.nodePop = (S.nodePop && S.nodePop.kind === sel.kind
      && S.nodePop.index === sel.index) ? null : sel;
    renderNodePop();
  };
  drawOpts.displayName = dispName;
  drawOpts.configWarnings = trouble(S.cfg);
  drawMachine($('#machine-svg'), S.hw, slots, S.colors, drawOpts);
  renderNodePop();
}

// ------------------------------------------------- node inspector (btop-style)
const abar = (f, w = 20) => {
  f = Math.max(0, Math.min(1, f));
  return '█'.repeat(Math.round(f * w)).padEnd(w, '░');
};
const npRow = (k, v, cls = '', tip, name) =>
  `<div class="np-row"${tip ? ` data-tipid="${tip}"` : ''}${cfgVar(name) ? ` data-var="${name}"` : ''}><span class="k">${k}</span><i></i><b class="${cls}">${v}</b>${npSrc(name)}</div>`;
// which file a setting comes from
const npSrc = name => { const v = cfgVar(name); return v ? srcChip(S.cfg, v.source, winLine(v)) : ''; };
// metered row: bar hugs the label (fixed column) so bars across rows line up
const npMeter = (k, frac, text, cls = '', tip) =>
  `<div class="np-row"${tip ? ` data-tipid="${tip}"` : ''}><span class="k">${k}</span><span class="nb">${abar(frac)}</span><i></i><b class="${cls}">${text}</b></div>`;
const npSeg = (name, part, gb, cap, cont = false) => {
  const label = cont ? '' : (name ? dispName(name) : part);
  const pt = cont
    ? `<span style="color:${colorFor(name)}">└─</span> ${esc(part)}`
    : esc(name ? part : '');
  const tipc = `${name ? name + ' · ' : ''}${part} — ${fmtSize(gb)}`;
  return `<div class="np-seg" data-tipid="seg.${esc(part)}" data-tipc="${esc(tipc)}"><span class="nm" style="color:${name ? colorFor(name) : 'var(--dim)'}">${esc(label)}</span>`
    + `<span class="pt">${pt}</span><span class="nb">${abar(gb / Math.max(1, cap), 12)}</span>`
    + `<span class="gb">${fmtSize(gb)}</span></div>`;
};
// group segment rows by model: the name prints once, continuation rows
// get a tree-child marker (└─) with just the part label
const npSegs = (segs, cap) => {
  const byM = new Map();
  for (const sg of segs) {
    const k = sg.model || '';
    if (!byM.has(k)) byM.set(k, []);
    byM.get(k).push(sg);
  }
  return [...byM.values()].map(list =>
    list.map((sg, i) => npSeg(sg.model, sg.part, sg.gb, cap, i > 0)).join('')
  ).join('');
};

// rich tooltips for the node inspector — {t: title, b: body html,
// s: '▸ sizing' footer}. ollama.* wording follows `ollama serve --help`
// (v0.40.21); everything framed for model sizing, not encyclopedically.
const NP_TIPS = {
  // -------------------------------------------------- gpu
  'gpu.bus': { t: 'pci bus id',
    b: `the card's physical slot address. ollama plans by <b>index</b>
        (GPU 0, 1, …) in nvidia-smi order — the bus id just maps index →
        physical card.` },
  'gpu.vram': { t: 'vram · used / capacity',
    b: `bytes held on this card — <b>measured</b> in live mode (nvidia-smi
        per-process), <b>predicted</b> while simulating.`,
    s: `a model lands where weights + kv + compute ≤ free — this bar is
        the packing currency.` },
  'gpu.util': { t: 'SM compute utilisation',
    b: `how busy the shaders are <i>right now</i>. 0% ≠ empty — a model
        can hold 20 GiB and idle at 0% between prompts.`,
    s: `fit is decided by VRAM, not util — a busy GPU can still host a
        small model.` },
  'gpu.live': { t: 'nvidia-smi ground truth',
    b: `real used / free bytes on the card — includes the desktop,
        browsers and other apps, not just ollama.`,
    s: `the planner carves that non-runner share out as 'sys' before
        packing.` },
  'gpu.resident': { t: 'resident share · this GPU',
    b: `<b>≈</b> = this card's attributed slice of the model — ollama
        reports one size_vram per model, not per GPU; the split comes
        from measured per-process runner bytes.` },
  'sec.layout': { t: 'layout segments',
    b: `one row per block a model owns here — <b>live</b>: attributed
        from nvidia-smi runner bytes; <b>simulating</b>: where the
        planner would place it.` },
  'sec.resident': { t: 'resident now · runtimes',
    b: `models actually loaded in any discovered runtime, split per GPU —
        <b>≈</b> is the attributed share; the dim suffix is the model's
        whole-VRAM total.` },
  // -------------------------------------------------- segment parts
  'seg.weights': { t: 'weights',
    b: `model weight bytes on this device — the bulk of any fit; every
        decode step streams them once at memory bandwidth.` },
  'seg.kv': { t: 'kv cache',
    b: `attention cache for the loaded ctx — grows <b>linearly</b> with
        num_ctx; quantize it via 'kv cache' on the store popup.`,
    s: `the part a ctx rung or q8_0 / q4_0 actually shrinks.` },
  'seg.compute': { t: 'compute buffers',
    b: `llama.cpp scratch space — grows superlinearly (~ctx²) and
        dominates past ~64k; every GPU in a split holds its own copy.` },
  'seg.aux': { t: 'auxiliary blobs',
    b: `mmproj (vision / audio) or MTP draft heads — load eagerly on the
        roomiest GPU and get their own small compute buffers.` },
  'seg.state': { t: 'ssm state',
    b: `fixed recurrent state of hybrid archs — constant size, does
        <b>not</b> scale with ctx.` },
  'seg.host': { t: 'host share',
    b: `host-side compute buffers plus the cpu-mapped stub the runner
        keeps in RAM.` },
  'seg.experts': { t: 'cpu-mapped tables',
    b: `PLE / expert side-tables held in host RAM by design — mmap'd and
        lazy-paged; compute still runs 100% on GPU.` },
  'seg.cpu-map': { t: 'cpu-mapped weights',
    b: `weight tables mmap'd in host RAM — resident pages grow lazily;
        NOT layer offload.` },
  'seg.system': { t: 'system bytes',
    b: `memory QuantFit doesn't own — desktop, other apps, unmapped
        runner residue.` },
  'seg.resident': { t: 'resident · measured',
    b: `bytes this model actually holds right now — carved out of
        'system' from live nvidia-smi / ollama ps.` },
  // -------------------------------------------------- ram
  'ram.used': { t: 'system ram · used / total',
    b: `host memory. Cpu-served layers, cpu-mapped weight tables and the
        OS itself all land here.`,
    s: `when VRAM runs out the remainder spills here — it fits, but at
        RAM bandwidth.` },
  'ram.live': { t: 'proc ground truth',
    b: `resident pages from /proc — the llama-server runners plus
        everything else this machine runs.` },
  'ram.reserve': { t: 'os headroom',
    b: `slice the planner never spends — stays free for the OS and
        desktop so a 'fits' verdict doesn't stall the machine.` },
  'cpu.cpuserved': { t: 'cpu-served layers',
    b: `layers executing on the CPU at RAM bandwidth — decode collapses
        to single-digit tokens/s on most rigs.`,
    s: `a partial split beats full CPU; lowering ctx only shrinks the
        cache, not the weights — offload less or pick a smaller quant.` },
  'sec.cpumap': { t: 'cpu-mapped tensors',
    b: `weight tables ollama keeps in host RAM even at '100% GPU' —
        PLE / expert side-tables, mmap'd and lazy-paged by design.` },
  // -------------------------------------------------- cpu
  'cpu.silicon': { t: 'cores · threads',
    b: `physical / logical CPUs. GPU-resident models barely touch them;
        cpu-served layers want cores AND memory bandwidth — bandwidth
        gives first.` },
  'cpu.load': { t: 'cpu utilisation',
    b: `instantaneous % busy — pinned near 100% while a cpu-served model
        decodes, near-idle when everything sits on GPU.` },
  'cpu.loadavg': { t: 'load average · 1 / 5 / 15 min',
    b: `runnable + waiting threads, averaged. Above the thread count =
        work queues; a 15-min line climbing during inference means
        oversubscription.` },
  'cpu.kernel': { t: 'os kernel',
    b: `the kernel hosting ollama — it lazy-pages the mmap'd weight
        tables and decides how much of them stays resident.` },
  'cpu.clock': { t: 'nominal clock',
    b: `name-plate frequency parsed from the cpu model string.`,
    s: `decode is memory-bound — GB/s beats GHz.` },
  // -------------------------------------------------- model store
  'disk.used': { t: 'store disk · used / total',
    b: `the filesystem under the ollama blob store — every pulled layer
        and manifest lands here.` },
  'disk.free': { t: 'space left for pulls',
    b: `pulls fail hard when short — a model needs ≥ its blob size; a
        35B at q4 is ~20 GiB before any ctx.` },
  'disk.models': { t: 'installed models',
    b: `tags sitting in the store — Σ is what 'ollama list' claims on
        disk (weights + projectors; not runtime memory).` },
  'disk.pull': { t: 'pull in flight',
    b: `layer download progress — mirrored in the palette; nothing to
        size until it lands.` },
  'sec.runtime': { t: 'ollama runtime config',
    b: `every setting with the file and line it comes from. Click a row
        for its full story: what it overrides, what the running server
        uses and how to change it.` },
  'ollama.host': { t: 'OLLAMA_HOST',
    b: `IP:port the server binds (default 127.0.0.1:11434) — QuantFit
        talks to this endpoint.`,
    s: `anything but localhost shares your models with the network.` },
  'ollama.kv': { t: 'OLLAMA_KV_CACHE_TYPE',
    b: `element size of the attention KV cache — the memory that grows
        with every ctx token:<ul>
        <li><b>f16</b> — 2 B/elem, full quality (default)</li>
        <li><b>q8_0</b> — ~1.06 B/elem, tiny quality cost</li>
        <li><b>q4_0</b> — ~0.56 B/elem, cheapest</li></ul>`,
    s: `the biggest lever for long-ctx fits — past ~64k, kv dwarfs
        weights.` },
  'ollama.fa': { t: 'OLLAMA_FLASH_ATTENTION',
    b: `fused attention kernel — less KV-bandwidth traffic and required
        for KV-cache quantization on most archs.`,
    s: `on = cheaper long contexts; some archs quietly fall back when
        it's off.` },
  'ollama.ctx': { t: 'OLLAMA_CONTEXT_LENGTH',
    b: `the num_ctx a load gets when it asks for none (unset → 4k / 32k /
        256k by VRAM). A default, not a ceiling: an explicit num_ctx or a
        Modelfile parameter goes past it.`,
    s: `kv and compute both grow with ctx, compute in steps — a
        1m-ctx model can bust on cache, not weights.` },
  'ollama.parallel': { t: 'OLLAMA_NUM_PARALLEL',
    b: `requests one runner serves concurrently — each slot gets its own
        KV slice (0 = backend default).`,
    s: `parallel N × ctx C ≈ N·C of cache — size for both.` },
  'ollama.maxloaded': { t: 'OLLAMA_MAX_LOADED_MODELS',
    b: `models kept resident at once (per GPU); extra loads evict the
        coldest runner.`,
    s: `more slots = more runners slicing the same VRAM.` },
  'ollama.maxqueue': { t: 'OLLAMA_MAX_QUEUE',
    b: `requests queued while runners are busy before ollama rejects
        them.`,
    s: `queueing is free — it's the parallel slots that cost VRAM.` },
  'ollama.keepalive': { t: 'OLLAMA_KEEP_ALIVE',
    b: `how long a runner stays loaded after its last request (default
        5m; -1 = forever). the 'until' line on live rows is this
        countdown.`,
    s: `a long keep_alive keeps VRAM claimed — 'free' space that isn't.` },
  'ollama.spread': { t: 'OLLAMA_SCHED_SPREAD',
    b: `always schedule models across ALL GPUs instead of packing the
        roomiest one.`,
    s: `on = big models split ∝ free VRAM; off = prefer single-card
        fits.` },
  'ollama.env': {},       // title and text come from the settings report
  'cuda.cache': { t: 'cuda kernel cache',
    b: `compiled GPU code. A model whose kernels are here loads in
        seconds; without the cache every load compiles them again,
        about 50 s.` },
  // -------------------------------------------------- psu
  'psu.accel': { t: 'accelerator rail',
    b: `the cards whose power is added up here. A split model draws on all
        of them at once.` },
  'psu.host': { t: 'host rail',
    b: `the silicon behind cpu-served layers and cpu-mapped tables.` },
  'psu.draw': { t: 'board power',
    b: `what the card draws right now against its power limit, straight
        from nvidia-smi. Idle is 10-40 W; decoding sits near the limit.
        The limit is a driver setting, not your power supply's rating.` },
  'psu.cpu': { t: 'processor power',
    b: `what the processor draws right now, from its own energy counter,
        against what it is rated for. Turbo goes well above that.` },
  'psu.nocpu': { t: 'processor power',
    b: `the kernel shows the processor's energy counter to root only.
        deploy/60-cpu-power.rules opens it, see the README.` },
  'psu.rest': { t: 'the rest of the PC',
    b: `board, memory, drives, fans and the power supply's own losses.
        Nothing in the PC measures them; only a socket meter does.` },
  'psu.est': { t: 'estimated peak draw',
    b: `n × 350 W (gpus) + ~175 W (host). This rig reports no power
        sensor, so it's a planning guess, not a measurement.` },
  'sec.leds': { t: 'status leds',
    b: `three switches that change sizing outcomes — the attention
        kernel, multi-GPU scheduling, and the daemon itself.` },
  'psu.ollama': { t: 'daemon heartbeat',
    b: `version + reachability of the ollama server.`,
    s: `DOWN = nothing on this board loads or verifies.` },
  'sec.verdict': { t: 'fit verdict',
    b: `the current loadout's own words — placement plus warnings in
        one line.` },
  'psu.fit': { t: 'the fit',
    b: `verdict of the plan you're simulating — 'no loadout' while live
        or empty.` },
};

function nodePopContent(sel) {
  const hw = S.hw, env = hw.ollama_env || {};
  const slot = k => curSlots().find(s => s.kind === k);
  const gpuSlot = i => curSlots().find(s => s.kind === 'gpu' && s.index === i);
  const layoutLbl = S.live ? 'resident layout' : 'planned layout';
  const out = { title: '', body: '' };
  if (sel.kind === 'gpu') {
    const i = sel.index;
    const hwg = (hw.gpus || []).find(g => g.index === i) || {};
    const s = gpuSlot(i);
    const used = s ? s.used_gb + s.system_gb : hwg.used_gb || 0;
    const cap = s ? s.capacity_gb : hwg.vram_gb || 0;
    out.title = `GPU ${i} · ${esc(hwg.name || 'gpu')}`;
    out.body = npRow('bus', esc(hwg.bus_id || '—'), 'dim', 'gpu.bus')
      + npMeter('vram', used / Math.max(1, cap), `${fmtSize(used)} / ${fmtSize(cap)}`, '', 'gpu.vram')
      + (hwg.util_pct != null
          ? npMeter('util', hwg.util_pct / 100, `${hwg.util_pct.toFixed(0)}% <span class="dim">SM compute</span>`, '', 'gpu.util')
          : '')
      + npRow('live', `<span class="dim">nvidia-smi →</span> ${fmtSize(hwg.used_gb)} used · ${fmtSize(hwg.free_gb)} free`, 'dim', 'gpu.live');
    const segs = (s?.segments || []);
    if (segs.length) {
      out.body += `<div class="np-sec" data-tipid="sec.layout">▸ ${layoutLbl}</div>`;
      out.body += npSegs(segs, cap);
    }
    const res = liveRows();
    const resRows = res.map(m => {
      const key = rowKey(m);
      const share = m.vram_per_gpu ? (+m.vram_per_gpu[i] || 0)
                                   : (psMeasuredVram(m) ?? (m.vram_gb || 0)) * gpuWeight(i);
      const tot = psMeasuredVram(m) ?? (m.vram_gb || 0);
      return share < 0.01 ? '' : npRow(esc(dispName(key)),
        `≈${fmtSize(share)} <span class="dim">· ${fmtSize(tot || 0)} vram total</span>`, '', 'gpu.resident');
    }).join('');
    if (resRows)
      out.body += `<div class="np-sec" data-tipid="sec.resident">▸ resident now (all runtimes)</div>` + resRows;
  } else if (sel.kind === 'ram') {
    const s = slot('ram');
    const cap = s ? s.capacity_gb : hw.ram_total_gb;
    const used = s ? s.used_gb + s.system_gb : hw.ram_used_gb;
    out.title = 'SYSTEM RAM';
    out.body = npMeter('ram', used / Math.max(1, cap), `${fmtSize(used)} / ${fmtSize(cap)}`, '', 'ram.used')
      + npRow('live', `<span class="dim">proc →</span> ${fmtSize(hw.ram_used_gb)} used`, 'dim', 'ram.live')
      + npRow('reserve', fmtSize(hw.reserve?.ram_gb || 0), 'dim', 'ram.reserve');
    const segs = s?.segments || [];
    if (segs.length) {
      out.body += `<div class="np-sec" data-tipid="sec.layout">▸ ${layoutLbl}</div>`;
      out.body += npSegs([{ model: '', part: 'system', gb: s.system_gb },
        ...segs.filter(sg => sg.gb > 0.05)], cap);
    }
    const off = (S.plan?.models || []).filter(m => /cpu/.test(m.placement || ''));
    if (off.length)
      out.body += `<div class="np-sec" data-tipid="cpu.cpuserved">▸ cpu-served</div>`
        + off.map(m => npRow(esc(dispName(m.name)), esc(m.placement), 'warn', 'cpu.cpuserved')).join('');
  } else if (sel.kind === 'cpu') {
    out.title = `CPU · ${esc((hw.cpu_name || 'processor').replace(/\(R\)|\(TM\)/g, ''))}`;
    const cp = hw.cpu_pct || 0;
    out.body = npRow('silicon', `${hw.cpu_cores || '?'} cores · ${hw.cpu_threads || '?'} threads`, '', 'cpu.silicon')
      + npMeter('load', cp / 100, `${cp.toFixed(0)}%`,
          cp > 85 ? 'bad' : cp > 60 ? 'warn' : 'ok', 'cpu.load')
      + npRow('loadavg', `${(hw.load1 ?? 0).toFixed(2)} · ${(hw.load5 ?? 0).toFixed(2)} · ${(hw.load15 ?? 0).toFixed(2)}`, 'dim', 'cpu.loadavg')
      + npRow('kernel', esc(hw.os_name || ''), 'dim', 'cpu.kernel')
      + npRow('clock', esc((hw.cpu_name || '').match(/@\s*[\d.]+GHz/)?.[0]?.replace('@', '').trim() || '—'), '', 'cpu.clock');
    const off = (S.plan?.models || []).filter(m => /cpu/.test(m.placement || ''));
    if (off.length) {
      out.body += `<div class="np-sec" data-tipid="cpu.cpuserved">▸ cpu-served</div>`
        + off.map(m => npRow(esc(dispName(m.name)), esc(m.placement), 'warn', 'cpu.cpuserved')).join('');
    }
    const ramSegs = (slot('ram')?.segments || []).filter(sg => /host|experts|cpu-map/.test(sg.part));
    if (ramSegs.length) {
      out.body += `<div class="np-sec" data-tipid="sec.cpumap">▸ cpu-mapped tensors</div>`;
      out.body += npSegs(ramSegs, hw.ram_total_gb);
    }
  } else if (sel.kind === 'disk') {
    const tot = hw.disk_total_gb || 0, free = hw.disk_free_gb || 0, used = tot - free;
    out.title = `MODEL STORE · ${esc(hw.ollama_models_dir || '~/.ollama')}`;
    out.body = npMeter('disk', used / Math.max(1, tot), `${fmtSize(used)} / ${fmtSize(tot)}`, '', 'disk.used')
      + npRow('free', fmtSize(free), used / tot > .9 ? 'bad' : 'ok', 'disk.free');
    const inst = S.models || [];
    if (inst.length)
      out.body += npRow('models', `${inst.length} installed · Σ ${fmtSizeDec(inst.reduce((a, m) => a + (m.size_gb || 0), 0))}`, 'dim', 'disk.models');
    const pulling = Object.entries(S.pulls || {})
      .filter(([, v]) => !['done', 'error', 'stale'].includes(v.status));
    if (pulling.length)
      out.body += `<div class="np-sec" data-tipid="disk.pull">▸ pulling now</div>` + pulling.map(([n, v]) =>
        npRow(esc(dispName(n)), `${v.pct ?? '…'}%${v.total_gb ? ` · ${fmtSizeDec(v.done_gb)} / ${fmtSizeDec(v.total_gb)}` : ''}`, 'warn', 'disk.pull')).join('');
    // the short list of ollama settings; the Config view has all of them
    const running = n => env[n] ?? cfgVar(n)?.running;
    const onOff = n => running(n) == null ? 'auto' : envOn(running(n)) ? 'on' : 'off';
    const rt = [
      ['host', env.OLLAMA_HOST || '127.0.0.1:11434', 'ollama.host', 'OLLAMA_HOST'],
      ['kv cache', env.OLLAMA_KV_CACHE_TYPE || 'f16', 'ollama.kv', 'OLLAMA_KV_CACHE_TYPE'],
      ['flash attn', onOff('OLLAMA_FLASH_ATTENTION'), 'ollama.fa', 'OLLAMA_FLASH_ATTENTION'],
      ['ctx default', env.OLLAMA_CONTEXT_LENGTH
        ? Number(env.OLLAMA_CONTEXT_LENGTH).toLocaleString() + ' tok' : 'by VRAM', 'ollama.ctx', 'OLLAMA_CONTEXT_LENGTH'],
      ['num_parallel', env.OLLAMA_NUM_PARALLEL || '1', 'ollama.parallel', 'OLLAMA_NUM_PARALLEL'],
      ['max loaded', env.OLLAMA_MAX_LOADED_MODELS || 'auto', 'ollama.maxloaded', 'OLLAMA_MAX_LOADED_MODELS'],
      ['max queue', env.OLLAMA_MAX_QUEUE || '512', 'ollama.maxqueue', 'OLLAMA_MAX_QUEUE'],
      ['keep_alive', env.OLLAMA_KEEP_ALIVE || '5m', 'ollama.keepalive', 'OLLAMA_KEEP_ALIVE'],
      ['sched spread', onOff('OLLAMA_SCHED_SPREAD'), 'ollama.spread', 'OLLAMA_SCHED_SPREAD'],
    ];
    const curated = new Set(['OLLAMA_MODELS', ...rt.map(r => r[3])]);
    out.body += `<div class="np-sec" data-tipid="sec.runtime">▸ ollama runtime — v${esc(hw.ollama_version || '?')}${hw.ollama_up ? '' : ' · DOWN'}</div>`
      + (cfgVar('OLLAMA_MODELS') ? npRow('models in', esc(hw.ollama_models_dir), 'dim cut', 'ollama.env', 'OLLAMA_MODELS') : '')
      + rt.map(([k, v, tip, name]) => npRow(k, esc(v), 'dim', tip, name)).join('')
      + Object.entries(env).filter(([k]) => !curated.has(k))
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => npRow(k.replace(/^OLLAMA_/, '').toLowerCase(), esc(cfgVar(k)?.value ?? v), 'dim', cfgVar(k) ? 'ollama.env' : '', k))
        .join('');
    const kc = S.cfg?.cuda_cache;
    if (kc?.path) out.body += `<div class="np-sec" data-tipid="cuda.cache">▸ cuda kernel cache</div>`
      + npRow('folder', esc(kc.path) + (kc.exists === false ? ' <span class="bad">missing</span>' : ''), 'dim cut', 'ollama.env', 'CUDA_CACHE_PATH')
      + npRow('used', `${mb(kc.used_bytes)} of ${mb(kc.effective_limit_bytes)}`, 'dim', 'ollama.env', 'CUDA_CACHE_MAXSIZE');
    if (S.cfg) {
      const n = trouble(S.cfg);
      out.body += (n ? `<div class="np-warn">! ${esc(S.cfg.checks[0].title)}${n > 1 ? `, and ${n - 1} more` : ''}</div>` : '')
        + '<button class="np-go">all settings and where they come from →</button>';
    } else out.body += '<div class="np-warn">restart qfit serve to see where these come from</div>';
  } else if (sel.kind === 'psu') {
    out.title = `PSU · ${hw.cpu_power_w != null ? 'GPU + CPU' : 'GPU'} POWER`;
    const nGpu = (hw.gpus || []).length;
    const watts = (hw.gpus || []).filter(g => g.power_w != null);
    out.body = `<div class="np-sec">▸ rails</div>`
      + npRow('accelerators', `${nGpu}× ${esc((hw.gpus?.[0]?.name || 'gpu').replace(/NVIDIA GeForce /, ''))}`, '', 'psu.accel')
      + npRow('host silicon', `${hw.cpu_cores || '?'}c ${esc((hw.cpu_name || '').split(' ').pop() || 'cpu')}`, '', 'psu.host')
      + (watts.length
        ? watts.map(g => npMeter(`gpu ${g.index}`, g.power_w / (g.power_limit_w || 350),
            `${g.power_w.toFixed(0)} / ${(g.power_limit_w || 0).toFixed(0)} W`, '', 'psu.draw')).join('')
        : npRow('est draw', `~${nGpu * 350 + 175} W peak, no power sensor`, 'dim wrap', 'psu.est'))
      + (hw.cpu_power_w != null
        ? npMeter('cpu', hw.cpu_power_w / (hw.cpu_tdp_w || 125),
            `${hw.cpu_power_w.toFixed(0)}${hw.cpu_tdp_w ? ` / ${hw.cpu_tdp_w.toFixed(0)}` : ''} W`, '', 'psu.cpu')
        : npRow('cpu', 'not readable', 'dim', 'psu.nocpu'))
      + npRow('rest of the PC', 'not measured', 'dim', 'psu.rest')
      + `<div class="np-sec" data-tipid="sec.leds">▸ status leds</div>`
      + npRow('flash attn', envOn(env.OLLAMA_FLASH_ATTENTION ?? cfgVar('OLLAMA_FLASH_ATTENTION')?.running) ? '<span class="ok">●</span> on' : '<span class="bad">●</span> off', '', 'ollama.fa')
      + npRow('spread sched', envOn(env.OLLAMA_SCHED_SPREAD) ? '<span class="ok">●</span> on' : '<span class="dim">●</span> off', '', 'ollama.spread')
      + npRow('ollama', esc(`v${hw.ollama_version || '?'} · ${hw.ollama_up ? 'up' : 'DOWN'}`), hw.ollama_up ? 'ok' : 'bad', 'psu.ollama')
      + `<div class="np-sec" data-tipid="sec.verdict">▸ verdict</div>`
      + npRow('the fit', esc(S.plan?.verdict || 'no loadout'), (S.plan?.fits ? 'ok' : 'warn') + ' wrap', 'psu.fit');
  }
  return out;
}

function renderNodePop() {
  const stage = $('.stage');
  if (!stage) return;
  let p = $('#node-pop');
  if (!S.nodePop) {
    if (p) p.remove();
    if (tipEl) tipEl.classList.add('hidden');   // no mouseout fires when the
    return;                                    // hovered × vanishes under the cursor
  }
  const c = nodePopContent(S.nodePop);
  if (!p) {
    p = H('div', 'npop'); p.id = 'node-pop';
    p.addEventListener('click', ev => {
      ev.stopPropagation();
      const row = ev.target.closest('[data-var]');
      if (!row && !ev.target.closest('.np-go')) return;
      S.nodePop = null; tip('');
      go('#/config' + (row ? '/' + row.dataset.var : ''));
    });
    stage.appendChild(p);
  }
  p.innerHTML = `<div class="np-head"><span>▓▒░ ${c.title}</span><span class="np-x">×</span></div>`
    + c.body;
  p.querySelector('.np-x').addEventListener('click', () => {
    S.nodePop = null; renderNodePop();
  });
}
document.addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && S.nodePop) { S.nodePop = null; renderNodePop(); }
});
// any click that isn't on a node/popup dismisses the inspector
document.addEventListener('click', () => {
  if (S.nodePop) { S.nodePop = null; renderNodePop(); }
});

// ------------------------------------------------------------------ verify
async function startVerify() {
  if (!S.loadout.length) return;
  S.verifying = true; S.verifyLog = []; S.verifyDoneTs = 0; S.verifyDoneErr = null;
  renderLoadout();
  try {
    await api('/api/verify', { method: 'POST',
      body: { models: S.loadout, keep_loaded: $('#keep-loaded')?.checked ?? false } });
    location.hash = '#/verify';
  } catch (e) {
    S.verifying = false;
    toast(e.message, true);
    renderLoadout();
  }
}

async function renderVerifyView(root) {
  root.innerHTML = `<div class="verify-wrap">
    <div class="vlive hidden" id="vlive"></div>
    <div class="vgrid" id="vlist"></div>
  </div>`;
  const d = await api('/api/verifications');
  const box = $('#vlist');
  for (const v of (d.items || [])) {
    const models = v.results.models || [];
    const avg = v.results.avg_abs_error_pct;
    const when = new Date(v.ts * 1000);
    const names = models.map(r => r.name);
    const card = H('div', 'vcard');
    card.innerHTML = `
      <div class="v-head">
        ${names.map(n => `<span class="v-model" data-tip="${esc(n)}">${esc(n.split(':')[0])}</span>`).join('')}
        <span class="grow"></span>
        ${avg != null ? `<span class="chip ${avg < 8 ? 'acc' : avg < 20 ? 'warn' : 'pull'}">±${avg}%</span>` : ''}
      </div>
      <div class="v-sub dim"></div>
      <div class="v-detail"></div>
      <button class="v-del" data-tip="delete this verification">delete</button>`;
    const det = card.querySelector('.v-detail');
    const sub = card.querySelector('.v-sub');
    const setSub = () => sub.innerHTML =
      `${when.toLocaleDateString()} ${when.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})} · #${v.id} · click to ${card.classList.contains('open') ? 'collapse' : 'expand'}`;
    setSub();
    const toggle = () => { card.classList.toggle('open'); setSub(); layoutVGrid(box); };
    card.querySelector('.v-head').addEventListener('click', toggle);
    sub.addEventListener('click', toggle);
    const del = card.querySelector('.v-del');
    del.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!del.dataset.armed) {  // first click arms, second confirms
        del.dataset.armed = '1';
        del.textContent = 'sure?';
        setTimeout(() => {
          if (del.isConnected) { delete del.dataset.armed; del.textContent = 'delete'; }
        }, 2500);
        return;
      }
      await api(`/api/verifications/${v.id}`, { method: 'DELETE' });
      card.remove();
      layoutVGrid(box);
      if (!box.children.length) renderVerifyView(root);
    });
    det.innerHTML = models.map(vrModel).join('');
    box.appendChild(card);
  }
  if (!(d.items || []).length)
    box.innerHTML = `<div class="vblank">
      <img src="/logo.svg" alt="">
      <div class="blank-title">no verifications yet</div>
      <div class="dim">build a loadout and hit ⚡ test on hardware</div></div>`;
  else layoutVGrid(box);
  pollVerifyStatus();
}

// masonry: pack each card into the currently-shortest column so an
// expanded tile's siblings flow up into the freed space (grid rows
// can't do this — they stretch to the row's tallest card).
function layoutVGrid(box) {
  if (!box || !box.isConnected) return;
  const cards = [...box.children];
  if (!cards.length) { box.style.height = ''; return; }
  const gap = 10, minW = 440;
  const w = box.clientWidth;
  const cols = Math.max(1, Math.floor((w + gap) / (minW + gap)));
  const colW = (w - (cols - 1) * gap) / cols;
  const ys = new Array(cols).fill(0);
  for (const c of cards) {
    const i = ys.indexOf(Math.min(...ys));
    c.style.width = colW + 'px';
    c.style.left = i * (colW + gap) + 'px';
    c.style.top = ys[i] + 'px';
    ys[i] += c.offsetHeight + gap;
  }
  box.style.height = Math.max(...ys) - gap + 'px';
  // transitions kick in only after the first layout — the initial
  // placement shouldn't cascade-animate from 0,0
  requestAnimationFrame(() => box.classList.add('masoned'));
}

// predicted (dashed outline) vs actual (solid fill) — over-prediction
// shows a gap inside the outline, under-prediction spills past it.
function vrMeter(label, pred, act, err, tip, errCls) {
  if (pred == null && act == null) return '';
  const max = Math.max(pred || 0, act || 0, 0.01);
  const pw = Math.min(100, 100 * (pred || 0) / max);
  const aw = Math.min(100, 100 * (act || 0) / max);
  const cls = errCls !== undefined ? errCls
    : err == null ? '' : Math.abs(err) < 8 ? 'delta-ok'
    : Math.abs(err) < 20 ? 'delta-warn' : 'delta-bad';
  return `<div class="vmeter" ${tip ? `data-tip="${esc(tip)}"` : ''}>
    <div class="vm-head">
      <span class="vm-label">${label}</span>
      <span class="dim">plan ${pred != null ? fmtSize(pred) : '?'} → real ${act != null ? fmtSize(act) : '—'}</span>
      <span class="vm-err ${cls}">${err != null ? (err > 0 ? '+' : '') + err + '%' : '—'}</span>
    </div>
    <div class="mtrack">
      <i class="mpred" style="width:${pw}%"></i>
      <i class="mact" style="width:${aw}%"></i>
    </div></div>`;
}

function vrModel(r) {
  const a = r.actual || {}, p = r.predicted || {};
  const gpuD = Object.entries(a.gpu_delta || {})
    .map(([i, g]) => `gpu${i} +${fmtSize(g)}`).join(' · ');
  const note = [r.note, r.error].filter(Boolean).join(' — ');
  // a lazy-mmap RAM gap is expected semantics, not a bad prediction
  const ramCls = note.includes('lazily') ? 'dim' : undefined;
  return `<div class="vr-model">
    <div class="vr-head">
      <span class="vr-name" data-tip="${esc(r.name)}">${esc(r.name)}</span>
      ${r.ctx ? `<span class="chip mini">ctx ${fmtCtx(r.ctx)}</span>` : ''}
      ${a.processor ? `<span class="chip mini">${esc(a.processor)}</span>` : ''}
    </div>
    ${vrMeter('VRAM', p.vram_gb, a.vram_gb, r.error_pct,
              'video memory — plan vs measured (nvidia-smi/ps)')}
    ${vrMeter('RAM', p.ram_gb, a.ram_gb, r.ram_error_pct,
              'host memory — CPU-mapped reservations vs resident RSS', ramCls)}
    ${gpuD ? `<div class="vr-foot dim">${esc(gpuD)}</div>` : ''}
    ${note ? `<div class="vr-note" data-tip="${esc(note)}">ℹ ${esc(note)}</div>` : ''}
  </div>`;
}

async function pollVerifyStatus() {
  try {
    const s = await api('/api/verify/status');
    S.verifying = !!s.running;
    const vl = $('#vlive');
    if (!vl) return;
    const recentDone = S.verifyDoneTs && Date.now() - S.verifyDoneTs < 6000;
    if (!S.verifying && !recentDone) {
      vl.classList.add('hidden');
      S.verifyLog = [];
      return;
    }
    vl.classList.remove('hidden');
    renderVLive(vl, s);
  } catch (e) {}
}

function renderVLive(vl, s) {
  const models = (s.plan?.models || []).map(m => m.name);
  const st = {};
  for (const e of S.verifyLog) {
    if (!e.model) continue;
    if (e.ev === 'pull') st[e.model] = { ph: 'pull', pct: e.data?.pct, msg: e.msg,
      gb: e.data?.done_gb != null ? `${fmtSizeDec(e.data.done_gb)} / ${fmtSizeDec(e.data.total_gb)}` : null };
    else if (e.ev === 'load' && /unload/i.test(e.msg || '')) st[e.model] = st[e.model] || { ph: 'done' };
    else if (e.ev === 'load') st[e.model] = { ph: 'load', msg: e.msg };
    else if (e.ev === 'measure') st[e.model] = { ph: 'done', msg: e.msg };
    else if (e.ev === 'error') st[e.model] = { ph: 'error', msg: e.msg };
  }
  const row = (n) => {
    const t = st[n] || { ph: 'queued' };
    const nm = n.split(':')[0];
    if (t.ph === 'pull') return `<div class="vrow"><span class="vri">↓</span><span class="vrn">${esc(nm)}</span>
      <span class="vrp"><span class="vbar"><i style="width:${t.pct || 0}%"></i></span><span class="mono">${t.pct ?? ''}%${t.gb ? ' · ' + esc(t.gb) : ''}</span></span></div>`;
    if (t.ph === 'load') return `<div class="vrow"><span class="vri spin">◐</span><span class="vrn">${esc(nm)}</span>
      <span class="vrp dim">${esc(t.msg || 'loading…')}</span></div>`;
    if (t.ph === 'done') return `<div class="vrow"><span class="vri ok">✓</span><span class="vrn">${esc(nm)}</span>
      <span class="vrp ok">${esc(t.msg || 'measured')}</span></div>`;
    if (t.ph === 'error') return `<div class="vrow"><span class="vri err">✗</span><span class="vrn">${esc(nm)}</span>
      <span class="vrp err">${esc(t.msg || 'error')}</span></div>`;
    return `<div class="vrow"><span class="vri dim">·</span><span class="vrn dim">${esc(nm)}</span>
      <span class="vrp dim">queued</span></div>`;
  };
  const tail = S.verifyLog.slice(-3).map(l =>
    `<div class="le"><span class="lk">${esc(l.ev)}</span> ${esc(l.model || '')} ${esc(l.msg || '')}</div>`).join('');
  vl.innerHTML = `<div class="vl-head">
      <span class="vl-dot ${S.verifying ? 'pulse' : 'done'}"></span>
      <b>${S.verifying ? 'LIVE' : 'DONE'}</b>
      <span class="dim">${S.verifying
        ? (s.plan?.models ? `testing ${models.length} model${models.length > 1 ? 's' : ''} on hardware` : 'starting…')
        : (S.verifyDoneErr ? 'run failed — ' + esc(S.verifyDoneErr) : 'verification complete')}</span>
      ${S.verifying ? '<span class="vl-dots"><i>.</i><i>.</i><i>.</i></span>' : ''}
    </div>
    <div class="vl-models">${models.map(row).join('')}</div>
    ${tail ? `<div class="vlive-log">${tail}</div>` : ''}`;
}

// ------------------------------------------------------------------ views
function viewFit(root) {
  root.innerHTML = `
    <div class="fit-wrap">
      <div class="pal">
        <div class="pal-tabs">
          <button data-tab="installed" class="${S.tab === 'installed' ? 'on' : ''}">installed</button>
          <button data-tab="registry" class="${S.tab === 'registry' ? 'on' : ''}">registry</button>
          <button class="pal-shrink" id="pal-shrink" data-tip="collapse the model list — more room for the machine">▾</button>
        </div>
        <div class="pal-body" id="pal-body"></div>
      </div>
      <div class="stage">
        <div class="stage-scroll">
          <div class="machine" id="machine-box">
            <svg id="machine-svg"></svg>
          </div>
        </div>
      </div>
      <div class="loadout">
        <div class="loadout-body" id="loadout-body"></div>
        <div class="loadout-foot" id="loadout-foot"></div>
      </div>
    </div>`;
  root.querySelectorAll('.pal-tabs button[data-tab]').forEach(b =>
    b.addEventListener('click', () => {
      S.tab = b.dataset.tab;
      root.querySelectorAll('.pal-tabs button[data-tab]').forEach(x => x.classList.toggle('on', x === b));
      renderPalette();
    }));
  $('#pal-shrink').addEventListener('click', () => {
    const pal = $('.pal');
    pal.classList.toggle('tucked');
    $('#pal-shrink').textContent = pal.classList.contains('tucked') ? '▴' : '▾';
  });
  // dropping anywhere on the stage works too
  renderPalette(); renderLoadout(); renderMachine();
}

// ------------------------------------------------------------------ boot + sse
async function route() {
  const root = $('#app');
  const h = location.hash || '#/';
  document.querySelectorAll('nav a[data-nav]').forEach(a =>
    a.classList.toggle('active', a.dataset.nav === (h.match(/^#\/(\w+)/)?.[1] || 'fit')));
  document.title = `${h.match(/^#\/(verify|config)/)?.[1] || 'fit'} · QuantFit`;
  if (h.startsWith('#/verify')) await renderVerifyView(root);
  else if (h.startsWith('#/config')) await renderConfig(root, { api, onData: setCfg, name: decodeURIComponent(h.split('/')[2] || '') });
  else viewFit(root);
}

let stream = null;
window.addEventListener('pagehide', () => stream?.close());
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
function connectSse() {
  // A reload leaves the old stream open for a while. Six of those are all the
  // connections a browser allows per host, and then every request hangs.
  const es = stream = new EventSource('/api/events');
  es.onmessage = e => {
    let ev; try { ev = JSON.parse(e.data); } catch { return; }
    if (ev.kind === 'pull') {
      const cur = S.pulls[ev.name] || {};
      S.pulls[ev.name] = { status: ev.status || cur.status,
        pct: ev.pct ?? cur.pct,
        done_gb: ev.done_gb ?? cur.done_gb, total_gb: ev.total_gb ?? cur.total_gb };
      if (ev.status === 'done') {
        for (const l of S.loadout) if (l.name === ev.name) l.downloaded = true;
        loadModels().then(() => { renderPalette(); });
      }
      if (S.tab === 'installed') renderPalette();
      renderLoadout(); renderMachine();
    } else if (ev.kind === 'verify') {
      S.verifyDoneTs = 0;
      S.verifyLog.push(ev);
      if (S.verifyLog.length > 400) S.verifyLog.shift();
      pollVerifyStatus();
    } else if (ev.kind === 'verify_done') {
      S.verifying = false;
      S.verifyDoneTs = Date.now();
      S.verifyDoneErr = ev.error || null;
      loadVerifs().then(() => renderLoadout());
      if ((location.hash || '#/').startsWith('#/verify')) route();
      pollVerifyStatus();
      setTimeout(pollVerifyStatus, 6500);   // let the DONE state fade
    }
  };
  // EventSource retries by itself; opening another one here doubled the
  // number of streams on every hiccup until the browser ran out of sockets.
  // Only a refused handshake (daemon restarted → 502/401) closes it for good.
  es.onerror = () => { if (es.readyState === EventSource.CLOSED) setTimeout(connectSse, 4000); };
}

async function boot() {
  // one-click login: /?token=<tok> → trade for the cookie, scrub the URL
  const q = new URLSearchParams(location.search);
  if (q.get('token')) {
    try {
      await fetch('/api/login', { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: q.get('token') }) });
    } catch (e) {}
    history.replaceState(null, '', location.pathname + location.hash);
  }
  await loadHw();
  await Promise.all([loadModels(), refreshPulls(), loadVerifs()]);
  S.loadouts = (await api('/api/loadouts')).loadouts || [];
  window.addEventListener('hashchange', route);
  connectSse();
  loadCfg().then(renderMachine);
  setInterval(() => { if (!document.hidden && !location.hash.startsWith('#/config')) loadCfg(); }, 30000);
  restoreLoadout();
  route();
  enterLive();   // live is the default — the board shows real runtime state
  // simulating: residency still drifts underneath (live has its own loop)
  setInterval(async () => {
    if (S.live || document.hidden) return;
    try { await loadHw(); await loadModels(); paletteIfChanged(); } catch (e) {}
  }, 15000);
}
async function loadVerifs() {
  try { S.verifs = (await api('/api/verifications')).items || []; }
  catch (e) { S.verifs = []; }
}
async function loadLoadouts() {
  S.loadouts = (await api('/api/loadouts')).loadouts || [];
  renderLoadout();
}

const go = h => { location.hash = h; };
const liveToggle = () => {
  if (/^#\/(verify|config)/.test(location.hash)) go('#/');
  S.live ? exitLive() : enterLive();
};
function commands() {
  const add = m => () => { go('#/'); setTimeout(() => addToLoadout(m), 60); };
  return [
    { icon: '◉', label: S.live ? 'simulate (leave live)' : 'live: show the real machine', hint: 'l', run: liveToggle },
    ...S.models.map(m => ({ icon: '+', label: `add ${m.name}`, hint: fmtSizeDec(m.size_gb),
      run: add({ name: m.name, size_gb: m.size_gb, size_gib: m.size_gib }) })),
    ...S.ps.filter(p => p.can_unload).map(p => ({ icon: '×', label: `unload ${p.name}`, hint: 'frees VRAM', run: () => confirmUnload(p) })),
    ...(S.loadouts || []).map(lo => ({ icon: '▣', label: `loadout ${lo.name}`, hint: `${(lo.spec.models || []).length} models`, run: () => {
      go('#/');
      exitLive((lo.spec.models || []).map(m => ({ ...m, iid: ++S.iid, open: false })));
      if (!S.live) { S.loadout = (lo.spec.models || []).map(m => ({ ...m, iid: ++S.iid, open: false })); S.loadout.forEach(m => colorFor(m.name)); renderLoadout(); schedulePlan(); }
    } })),
    { icon: '⌕', label: 'search the ollama registry', hint: '/', run: focusSearch },
    { icon: '≡', label: 'go to verify', hint: 'measured vs predicted', run: () => go('#/verify') },
    { icon: '≡', label: 'go to fit', run: () => go('#/') },
    { icon: '≡', label: 'go to config', hint: 'ollama settings and their files', run: () => go('#/config') },
    ...(S.cfg?.vars || []).filter(v => v.set).map(v => ({ icon: '⚙', label: v.name, hint: v.value.slice(0, 40), run: () => go(`#/config/${v.name}`) })),
    { icon: '?', label: 'keyboard shortcuts', hint: '?', run: () => helpSheet(KEYS) },
  ];
}
function focusSearch() {
  go('#/');
  setTimeout(() => {
    $('.pal-tabs [data-tab=registry]')?.click();
    $('.pal-search')?.focus();
  }, 60);
}
const KEYS = [['ctrl k', 'command palette'], ['l', 'live / simulate'], ['/', 'search the registry'],
  ['f', 'fit view'], ['v', 'verify view'], ['c', 'config view'], null, ['o', 'optimize the loadout'], ['esc', 'close']];
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); palette(commands, 'add a model, load a loadout…'); return; }
  if (typing(e) || covered() || e.ctrlKey || e.metaKey || e.altKey) return;
  const act = { '?': () => helpSheet(KEYS), l: liveToggle, '/': focusSearch, f: () => go('#/'), v: () => go('#/verify'), c: () => go('#/config'),
    o: () => $('#btn-optimize')?.click() }[e.key];
  if (act) { e.preventDefault(); act(); }
});

document.addEventListener('DOMContentLoaded', () => {
  $('#cmdk')?.addEventListener('click', () => palette(commands, 'add a model, load a loadout…'));
  $('#btn-live')?.addEventListener('click', liveToggle);
  $('#btn-live')?.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); liveToggle(); }
  });
  $('#nav-about')?.addEventListener('click', showAbout);
  $('#nav-about')?.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showAbout(); }
  });
  boot().catch(e => {
    $('#app').innerHTML = `<div class="loading">failed to start: ${esc(e.message)}</div>`;
  });
});
