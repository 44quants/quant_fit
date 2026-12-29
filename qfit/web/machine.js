// QuantFit machine renderer — the computer your models land on.
// Pure SVG, no deps. Draws a motherboard: CPU, RAM DIMMs, one long
// PCIe GPU card per detected GPU, a system-RAM column and disk —
// with segmented memory bars showing where each model's bytes go.

const NS = 'http://www.w3.org/2000/svg';

// per-part shading of a model color
export function partFill(color, part) {
  if (part === 'weights') return color;
  if (part === 'kv') return mix(color, '#ffffff', 0.30);
  if (part === 'state') return mix(color, '#ffffff', 0.45);
  if (part === 'compute') return mix(color, '#000000', 0.42);
  if (part === 'host') return mix(color, '#000000', 0.30);
  if (part === 'experts' || part === 'cpu-map') return mix(color, '#c9a86a', 0.35);
  if (part === 'aux') return mix(color, '#a78bfa', 0.45);
  return color;
}
function hexRgb(h) {
  h = h.replace('#', '');
  if (h.length === 3) h = h.split('').map(c => c + c).join('');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
export function mix(a, b, f) {
  const A = hexRgb(a), B = hexRgb(b);
  return '#' + A.map((v, i) => Math.round(v + (B[i] - v) * f).toString(16).padStart(2, '0')).join('');
}
// readable ink for a given fill — dark on light segments, white on dark
export function inkFor(hex) {
  const [r, g, b] = hexRgb(hex);
  const l = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return l > 0.55 ? 'rgba(10,14,20,.88)' : 'rgba(255,255,255,.92)';
}

function el(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, cls = 'mch-label', anchor = 'start') {
  const t = el('text', { x, y, class: cls, 'text-anchor': anchor }, parent);
  t.textContent = s;
  return t;
}
export function fmtGB(x) {
  if (x == null) return '?';
  if (x >= 10) return x.toFixed(1);
  if (x >= 1) return x.toFixed(1);
  return (x * 1024).toFixed(0) + 'M';
}
export function fmtSize(gb) {
  if (gb == null) return '?';
  return gb >= 1 ? fmtGB(gb) + ' GiB' : Math.round(gb * 1024) + ' MiB';
}
export function fmtSizeDec(gb) {
  if (gb == null) return '?';
  return gb >= 1 ? (gb >= 10 ? gb.toFixed(1) : gb.toFixed(2).replace(/0$/, '')) + ' GB'
                 : Math.round(gb * 1000) + ' MB';
}

// ---------------------------------------------------------------- machine
// slots: [{kind:'gpu'|'ram', index, name, capacity_gb, system_gb, used_gb,
//          free_gb, pct, segments:[{model, part, gb}]}]
// colors: model -> hex color
// opts: {highlight: modelName|null, onSegHover(fn), onModelHover(fn)}

// hover highlight without a redraw
export function highlight(svg, name) {
  svg?.querySelectorAll('.seg,.mchip').forEach(e => {
    e.classList.toggle('hl', !!name && e.dataset.model === name);
    e.classList.toggle('dimmed', !!name && e.dataset.model !== name);
  });
}

// Memory flows: a segment slides from where it was in the last frame to
// where it is now, a new one pours in from the left edge.
const calm = matchMedia('(prefers-reduced-motion: reduce)');
let prevSegs = new Map(), nextSegs = new Map();
function flow(rect, key, axis, at, size) {
  nextSegs.set(key, [at, size]);
  const [a0, s0] = prevSegs.get(key) || [at, 0];
  if (calm.matches || (Math.abs(a0 - at) < .5 && Math.abs(s0 - size) < .5)) return;
  const [p, d] = axis === 'x' ? ['x', 'width'] : ['y', 'height'];
  rect.animate([{ [p]: `${a0}px`, [d]: `${s0}px` }, { [p]: `${at}px`, [d]: `${size}px` }],
    { duration: 420, easing: 'cubic-bezier(.2,.8,.2,1)' });
}

// Fans turn with GPU utilisation: still when idle, 720°/s flat out. Angle and
// speed live outside the svg, so a redraw doesn't snap the blades back, and
// the speed eases like a rotor with some weight. No loop while all are still.
const heat = f => f > .85 ? 'var(--red)' : f > .6 ? 'var(--yellow)' : 'var(--accent)';
const fans = {};
let fanFrame = 0;
const stillness = window.matchMedia('(prefers-reduced-motion: reduce)');
function turnFans(now, last = now) {
  const dt = Math.min(.1, (now - last) / 1000);
  let moving = false;
  for (const f of Object.values(fans)) {
    f.speed += (f.target - f.speed) * Math.min(1, dt * 1.5);
    if (!f.target && f.speed < 2) f.speed = 0;
    if (!f.target && !f.speed) continue;
    moving = true;
    f.angle = (f.angle + f.speed * dt) % 360;
    for (const b of f.blades) b.setAttribute('transform', `rotate(${f.angle.toFixed(1)})`);
  }
  fanFrame = moving && !stillness.matches ? requestAnimationFrame(t => turnFans(t, now)) : 0;
}

export function drawMachine(svg, hw, slots, colors, opts = {}) {
  if (!fanFrame) fanFrame = requestAnimationFrame(t => turnFans(t));
  svg.innerHTML = '';
  prevSegs = nextSegs; nextSegs = new Map();
  const gpus = slots.filter(s => s.kind === 'gpu');
  const ram = slots.find(s => s.kind === 'ram');
  const hl = opts.highlight || null;
  // layout: title ~56 | top row (cpu 188h | dimm bank | store+psu col) | gpus
  const vw = 960;
  const gpuH = 150, gpuGap = 18, gpuY0 = 256;
  const vh = gpuY0 + gpus.length * (gpuH + gpuGap) + 22;
  svg.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
  svg.dataset.vbH = vh;
  svg.parentElement?.style.setProperty('--ar', (vw / vh).toFixed(4));   // lets CSS fit it to the stage

  const defs = el('defs', {}, svg);
  defs.innerHTML = `
    <linearGradient id="board-g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#131722"/><stop offset="1" stop-color="#0e1118"/>
    </linearGradient>
    <linearGradient id="card-g" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#1c2331"/><stop offset="1" stop-color="#141926"/>
    </linearGradient>
    <linearGradient id="cpu-g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#2a3244"/><stop offset="1" stop-color="#1a2130"/>
    </linearGradient>
    <pattern id="dimm-tex" width="3" height="3" patternUnits="userSpaceOnUse">
      <rect width="3" height="3" fill="#161b26"/>
      <rect width="1.2" height="3" fill="#1e2534"/>
    </pattern>`;

  // ---------------- board
  const board = el('g', {}, svg);
  const clickable = (g, node) => {
    g.classList.add('mch-node');
    g.addEventListener('click', ev => {
      ev.stopPropagation();
      if (opts.onNodeClick) opts.onNodeClick(node);
    });
  };
  el('rect', { x: 8, y: 8, width: vw - 16, height: vh - 16, rx: 18, fill: 'url(#board-g)', class: 'mch-board' }, board);
  // decorative traces
  for (let i = 0; i < 14; i++) {
    const y = 40 + i * ((vh - 80) / 13);
    el('path', { d: `M 700 ${y} h ${(i % 3) * 40 + 30} v 8 h 60`, class: 'mch-trace' }, board);
  }
  const title = hw.os_name ? `${hw.os_name}` : 'this machine';
  txt(board, 28, 34, title.toUpperCase(), 'mch-title');

  const segHover = (e, seg, slotName) => {
    if (!opts.onSegHover) return;
    if (e.type === 'mouseenter') {
      const what = seg.model
        ? `${seg.model} · ${seg.part}`
        : 'system reserved';
      const note = seg.part === 'cpu-map' || seg.part === 'experts'
        ? ' — host-mmap\'d, compute stays on GPU' : '';
      opts.onSegHover(`${what} · ${fmtSize(seg.gb)} on ${slotName}${note}`, e);
      opts.onModelHover && opts.onModelHover(seg.model);
    } else if (e.type === 'mousemove') {
      opts.onSegHoverMove && opts.onSegHoverMove(e);
    } else {
      opts.onSegHover(null);
      opts.onModelHover && opts.onModelHover(null);
    }
  };

  // ---------------- CPU block
  const cpuX = 40, cpuY = 56, cpuW = 168, cpuH = 168;
  const cpu = el('g', { transform: `translate(${cpuX},${cpuY})` }, board);
  clickable(cpu, { kind: 'cpu' });
  el('rect', { x: -10, y: -10, width: cpuW + 20, height: cpuH + 20, rx: 10, class: 'dev-frame' }, cpu);
  // socket pins
  for (let i = 0; i < 12; i++) {
    el('rect', { x: 6 + i * 13.2, y: -6, width: 5, height: 4, fill: '#2b3547', rx: 1 }, cpu);
    el('rect', { x: 6 + i * 13.2, y: cpuH + 2, width: 5, height: 4, fill: '#2b3547', rx: 1 }, cpu);
  }
  el('rect', { x: 8, y: 8, width: cpuW - 16, height: cpuH - 16, rx: 6, fill: 'url(#cpu-g)', stroke: '#39435a' }, cpu);
  el('rect', { x: 22, y: 22, width: cpuW - 44, height: cpuH - 44, rx: 4, fill: 'none', stroke: '#313c52', 'stroke-dasharray': '3 3' }, cpu);
  txt(cpu, cpuW / 2, 62, 'CPU', 'mch-big', 'middle');
  const cpuName = (hw.cpu_name || 'processor').replace(/\(R\)|\(TM\)| CPU/g, '').replace(/@.*/, '').trim();
  wrapText(cpu, cpuName, cpuW / 2, 80, cpuW - 30, 'mch-cap', 'middle');
  txt(cpu, cpuW / 2, cpuH - 27, `${hw.cpu_cores || '?'}c · ${hw.cpu_threads || '?'}t`, 'mch-label', 'middle');
  // live utilisation: % right-aligned on the cores line, thin bar under it
  const lbX = 22, lbW = cpuW - 44, lbY = cpuH - 19, lbF = Math.min(1, (hw.cpu_pct || 0) / 100);
  txt(cpu, lbX + lbW, cpuH - 27, `${(hw.cpu_pct || 0).toFixed(0)}%`, 'mch-cap', 'end')
    .style.fill = lbF > .85 ? 'var(--red)' : lbF > .6 ? 'var(--yellow)' : 'var(--accent)';
  el('rect', { x: lbX, y: lbY, width: lbW, height: 4, rx: 2, class: 'bar-track' }, cpu);
  if (lbF > 0)
    el('rect', { x: lbX, y: lbY, width: lbW * lbF, height: 4, rx: 2,
                 fill: lbF > .85 ? 'var(--red)' : lbF > .6 ? 'var(--yellow)' : 'var(--accent)' }, cpu);
  // CPU offload badge — models whose layers spilled into RAM
  const cpuSegs = (ram?.segments || []).filter(s => s.part === 'weights' || s.part === 'kv');
  if (cpuSegs.length) {
    const byModel = {};
    for (const s of cpuSegs) byModel[s.model] = (byModel[s.model] || 0) + s.gb;
    const names = Object.keys(byModel);
    const bw = 116, bh = 17, bx = cpuW / 2 - bw / 2, by = 106;
    const bg = el('g', { class: 'offload-badge' }, cpu);
    el('rect', { x: bx, y: by, width: bw, height: bh, rx: 8.5,
                 fill: '#181b24', stroke: 'var(--yellow)', 'stroke-width': .9 }, bg);
    txt(bg, cpuW / 2, by + 12.5,
        `▲ ${names.length} model${names.length > 1 ? 's' : ''} → CPU`, 'mch-cap', 'middle')
      .style.fill = 'var(--yellow)';
    const det = names.map(n =>
      `${(opts.displayName || (n => n.split(':')[0].split('/').pop()))(n)} ${fmtSize(byModel[n])}`).join(' · ');
    const hov = e => {
      if (!opts.onSegHover) return;
      if (e.type === 'mouseleave') { opts.onSegHover(null); return; }
      opts.onSegHover(`CPU offload — ${det} held in system RAM (slower inference)`, e);
      if (e.type === 'mousemove' && opts.onSegHoverMove) opts.onSegHoverMove(e);
    };
    bg.addEventListener('mouseenter', hov);
    bg.addEventListener('mousemove', hov);
    bg.addEventListener('mouseleave', hov);
  }

  // ---------------- RAM DIMMs — the one place RAM lives now.
  // Bigger modules, full segment highlighting, model chips below.
  const ramZoneX = 230, ramZoneW = 470;          // CPU frame → right column
  const ramCap = ram ? ram.capacity_gb : hw.ram_total_gb;
  const ramFull = ram ? (ram.used_gb + ram.system_gb) : hw.ram_used_gb;
  const nDim = 4, dimmW = 58, dimmGap = 20, dimmH = 144, dimmY = 51;
  const bankW = nDim * dimmW + (nDim - 1) * dimmGap;
  const dimmX0 = ramZoneX + (ramZoneW - bankW) / 2;
  const dimmBank = el('g', {}, board);
  clickable(dimmBank, { kind: 'ram' });
  el('rect', { x: ramZoneX - 4, y: 40, width: ramZoneW + 8, height: 200,
               fill: 'transparent' }, dimmBank);
  // each DIMM is a share of the same stick-of-truth stack: system gray at
  // the bottom, model segments in palette colors — same semantics the
  // old SYSTEM RAM column had, now with hl/dimmed like GPU bars
  const dimmSegs = ram
    ? [{ model: '', part: 'system', gb: ram.system_gb }, ...ram.segments]
    : [{ model: '', part: 'system', gb: ramFull }];
  const dimmTotal = Math.max(ramCap, 0.01);
  for (let i = 0; i < nDim; i++) {
    const x = dimmX0 + i * (dimmW + dimmGap);
    const dg = el('g', { class: 'dimm' }, dimmBank);
    el('rect', { x: x - 4, y: dimmY - 5, width: dimmW + 8, height: dimmH + 10, rx: 5, class: 'dev-frame' }, dg);
    el('rect', { x, y: dimmY, width: dimmW, height: dimmH, rx: 3, fill: 'url(#dimm-tex)', stroke: '#2a3347' }, dg);
    const clip = el('clipPath', { id: `clip-dimm${i}` }, defs);
    el('rect', { x, y: dimmY, width: dimmW, height: dimmH, rx: 3 }, clip);
    const stack = el('g', { 'clip-path': `url(#clip-dimm${i})` }, dg);
    let acc = 0;
    for (const s of dimmSegs) {
      const h = dimmH * s.gb / dimmTotal;
      if (h < 0.8) { acc += s.gb; continue; }
      const y = dimmY + dimmH - dimmH * (acc + s.gb) / dimmTotal;
      const fill = s.part === 'system' ? '#39414f' : partFill(colors[s.model] || '#888', s.part);
      const r = el('rect', {
        x: x + 1, y: y + 0.4, width: dimmW - 2, height: Math.max(0, h - 0.8), rx: 1.5,
        class: 'seg' + segCls(s, hl), fill, opacity: .85,
        'data-model': s.model || '', 'data-part': s.part || '' }, stack);
      flow(r, `d${i}|${s.model}|${s.part}`, 'y', y + 0.4, Math.max(0, h - 0.8));
      // the same (model,part) slice exists on every stick — light them as one
      const group = on => dimmBank.querySelectorAll('.seg').forEach(q =>
        q.classList.toggle('dhl', on && q.dataset.model === s.model && q.dataset.part === s.part));
      r.addEventListener('mouseenter', e => { group(true); segHover(e, s, 'RAM'); });
      r.addEventListener('mousemove', e => segHover(e, s, 'RAM'));
      r.addEventListener('mouseleave', e => { group(false); segHover(e, s, 'RAM'); });
      acc += s.gb;
    }
    // contact pins at bottom
    el('rect', { x, y: dimmY + dimmH - 7, width: dimmW, height: 7, fill: '#c9a86a', opacity: .5 }, dg);
  }
  const ramLbl = txt(board, dimmX0 + bankW / 2, 34, '', 'mch-title', 'middle');
  ramLbl.textContent = '';
  const _t = el('tspan', {}, ramLbl); _t.textContent = 'RAM';
  const _c = el('tspan', { dx: 10, class: 'mch-cap' }, ramLbl);
  _c.textContent = `${fmtGB(ramFull)} / ${fmtGB(ramCap)} GiB`;
  // overflow: models need more RAM than the sticks can hold
  if (ramFull > ramCap) {
    el('rect', { x: dimmX0 - 9, y: dimmY - 10, width: bankW + 18, height: dimmH + 20, rx: 8,
                 fill: 'none', stroke: 'var(--red)', 'stroke-width': 1.6,
                 'stroke-dasharray': '6 4', opacity: .8 }, dimmBank);
    const tag = txt(dimmBank, dimmX0 + bankW / 2, dimmY - 16,
        `needs ${fmtSize(ramFull - ramCap)} more`, 'seg-label', 'middle');
    tag.style.fill = 'var(--red)';
  }
  // docked model chips under the bank — name + RAM share, GPU pill style
  const ramGb = {};
  for (const s of (ram?.segments || [])) if (s.model) ramGb[s.model] = (ramGb[s.model] || 0) + s.gb;
  const ramModels = [...new Set((ram?.segments || []).map(s => s.model).filter(Boolean))];
  if (ramModels.length) {
    const rcw = s => Math.min(190, 40 + Math.min(s.length, 24) * 6.0);
    const rlbl = mn => `${(opts.displayName || (n => n.split(':')[0].split('/').pop()))(mn)} ${fmtSize(ramGb[mn])}`;
    const rlbls = ramModels.map(rlbl);
    let tw = rlbls.reduce((a, s) => a + rcw(s), 0) + 8 * (rlbls.length - 1);
    const shrink = Math.min(1, (ramZoneW - 16) / tw);
    let cx = ramZoneX + (ramZoneW - tw * shrink) / 2;
    const cy = dimmY + dimmH + 14;
    for (let k = 0; k < ramModels.length; k++) {
      const mn = ramModels[k];
      const cw = Math.max(46, rcw(rlbls[k]) * shrink);
      const cg = el('g', { class: 'mchip' + (hl ? (mn === hl ? ' hl' : ' dimmed') : ''),
                   'data-model': mn, 'data-tip': mn }, dimmBank);
      el('rect', { x: cx, y: cy, width: cw, height: 20, rx: 5,
                   fill: mix(colors[mn] || '#888', '#000000', 0.55),
                   stroke: colors[mn] || '#888', 'stroke-width': 1 }, cg);
      const chars = Math.max(3, Math.floor((cw - 16) / 5.6));
      const size = fmtSize(ramGb[mn]);
      const name = (opts.displayName || (n => n.split(':')[0].split('/').pop()))(mn);
      const lbl = rlbls[k].length <= chars ? rlbls[k]
        : `${name.slice(0, Math.max(3, chars - size.length - 1))}… ${size}`;
      txt(cg, cx + cw / 2, cy + 14, lbl, 'seg-label', 'middle')
        .style.fill = '#e8ecf4';
      cg.addEventListener('mouseenter', () => opts.onModelHover && opts.onModelHover(mn));
      cg.addEventListener('mouseleave', () => opts.onModelHover && opts.onModelHover(null));
      cx += cw + 8;
    }
  }

  // ---------------- right column: MODEL STORE over PSU
  // Together they match the CPU frame height (46..234) so the top row
  // reads as one band, and the GPUs below get the full board width.
  const rcX = 714, rcW = 226;
  const stY = 46, stH = 110;
  const disk = el('g', { transform: `translate(${rcX},${stY})` }, board);
  clickable(disk, { kind: 'disk' });
  el('rect', { x: 0, y: 0, width: rcW, height: stH, rx: 8, class: 'dev-frame' }, disk);
  el('rect', { x: 10, y: 18, width: 26, height: 50, rx: 3, fill: '#1b2230', stroke: '#2a3347' }, disk);
  el('circle', { cx: 23, cy: 43, r: 8, fill: 'none', stroke: '#39435a' }, disk);
  el('circle', { cx: 23, cy: 43, r: 2.2, fill: '#39435a' }, disk);
  txt(disk, 46, 24, 'MODEL STORE', 'mch-title');
  txt(disk, 46, 41, hw.ollama_models_dir || '~/.ollama', 'mch-cap');
  const diskPct = hw.disk_total_gb ? 100 * (hw.disk_total_gb - hw.disk_free_gb) / hw.disk_total_gb : 0;
  el('rect', { x: 46, y: 56, width: rcW - 58, height: 7, rx: 3.5, class: 'bar-track' }, disk);
  el('rect', { x: 46, y: 56, width: (rcW - 58) * Math.min(1, diskPct / 100), height: 7, rx: 3.5,
               fill: diskPct > 90 ? 'var(--red)' : 'var(--dim)' }, disk);
  txt(disk, 46, 76, `${fmtSize(hw.disk_free_gb)} free`, 'mch-cap');
  // pending downloads note (inside the box now — the column below is PSU)
  const pulling = opts.pulling || {};
  const pullNames = Object.keys(pulling).filter(k =>
    !['done', 'error', 'stale'].includes(pulling[k].status));
  if (pullNames.length) {
    const p0 = pulling[pullNames[0]];
    txt(disk, 46, 94,
        `↓ pulling ${pullNames[0]} ${p0.pct ?? ''}%` +
        (p0.total_gb > 0 ? ` · ${fmtSizeDec(p0.done_gb)} / ${fmtSizeDec(p0.total_gb)}` : ''),
        'mch-cap').style.fill = 'var(--orange)';
  } else if (opts.configWarnings) {
    txt(disk, 46, 94, `! ${opts.configWarnings} ollama setting${opts.configWarnings > 1 ? 's' : ''} to check`, 'mch-cap')
      .style.fill = 'var(--yellow)';
  }

  const psuY = stY + stH + 14, psuH = 64;
  const psu = el('g', { transform: `translate(${rcX},${psuY})` }, board);
  clickable(psu, { kind: 'psu' });
  el('rect', { x: 0, y: 0, width: rcW, height: psuH, rx: 8, class: 'dev-frame' }, psu);
  // what the PSU feeds as far as it can be measured, not its whole load or its rating
  const cpuDraw = hw.cpu_power_w;
  txt(psu, 16, cpuDraw != null ? 22 : 24, 'PSU', 'mch-title');
  const gpuDraw = (hw.gpus || []).reduce((a, g) => a + (g.power_w || 0), 0);
  const gpuMax = (hw.gpus || []).reduce((a, g) => a + (g.power_limit_w || 0), 0);
  const watts = gpuDraw + (cpuDraw || 0), limit = gpuMax + (cpuDraw != null ? hw.cpu_tdp_w || 0 : 0);
  if (watts) {
    const up = cpuDraw != null ? 4 : 0;         // room for a second line
    txt(psu, 16, 42 - up, `${watts.toFixed(0)} W`, 'mch-big');
    if (up) txt(psu, 16, 58, `gpu ${gpuDraw.toFixed(0)} · cpu ${cpuDraw.toFixed(0)}`, 'mch-cap');
    else txt(psu, 70, 42, 'gpus only', 'mch-cap');
    el('rect', { x: 16, y: 49 - up, width: 130, height: 3, rx: 1.5, class: 'bar-track' }, psu);
    el('rect', { x: 16, y: 49 - up, width: Math.min(130, 130 * watts / (limit || watts)), height: 3, rx: 1.5, fill: 'var(--accent)' }, psu);
  } else txt(psu, 16, 44, 'powering the fit', 'mch-cap');
  // kettle-plug inlet + fan grille — PSU hardware cues
  el('rect', { x: rcW - 62, y: 18, width: 18, height: 26, rx: 3, fill: '#1b2230', stroke: '#2a3347' }, psu);
  el('rect', { x: rcW - 57, y: 24, width: 3, height: 6, rx: 1, fill: '#39435a' }, psu);
  el('rect', { x: rcW - 51, y: 24, width: 3, height: 6, rx: 1, fill: '#39435a' }, psu);
  const fgx = rcW - 24, fgy = 31;
  el('circle', { cx: fgx, cy: fgy, r: 15, fill: '#1b2230', stroke: '#2a3347' }, psu);
  for (let a = 0; a < 6; a++) {
    const ang = a * Math.PI / 3 + 0.26;
    el('line', { x1: fgx + 3.4 * Math.cos(ang), y1: fgy + 3.4 * Math.sin(ang),
                 x2: fgx + 13 * Math.cos(ang), y2: fgy + 13 * Math.sin(ang),
                 stroke: '#39435a', 'stroke-width': 1.6 }, psu);
  }
  el('circle', { cx: fgx, cy: fgy, r: 4, fill: '#232b3a', stroke: '#39435a' }, psu);

  // ---------------- GPU cards (the stars) — full board width now
  const gpuX0 = 40;
  const gpuW = 900;
  gpus.forEach((g, gi) => {
    const y = gpuY0 + gi * (gpuH + gpuGap);
    const gg = el('g', { transform: `translate(${gpuX0},${y})` }, board);
    clickable(gg, { kind: 'gpu', index: g.index });
    // PCIe slot line above the card
    el('rect', { x: -6, y: -10, width: gpuW + 12, height: 5, rx: 2.5, class: 'pcie-notch' }, gg);
    const live = (hw.gpus || []).find(x => x.index === g.index) || {};
    const busy = (live.util_pct || 0) / 100;
    // card body
    el('rect', { x: 0, y: 0, width: gpuW, height: gpuH, rx: 10, fill: 'url(#card-g)', stroke: '#2f3a52', 'stroke-width': 1.2 }, gg);
    // PCIe connector tab on the left edge
    el('rect', { x: -8, y: gpuH * 0.3, width: 10, height: gpuH * 0.42, rx: 2, fill: '#c9a86a', opacity: .45 }, gg);
    // backplate screws
    [[8, 8], [gpuW - 8, 8], [8, gpuH - 8], [gpuW - 8, gpuH - 8]].forEach(([sx, sy]) =>
      el('circle', { cx: sx, cy: sy, r: 2.2, fill: '#2b3547' }, gg));

    const hasModels = g.segments.length > 0;
    // SM utilisation gauge — top-left corner, mirrors the CPU bar
    const hwg = live;
    if (hwg && hwg.util_pct != null) {
      const uF = Math.min(1, hwg.util_pct / 100);
      const uC = heat(uF);
      const ug = el('g', {}, gg);
      txt(ug, 20, 26, 'util', 'mch-cap');
      txt(ug, 130, 26, `${hwg.util_pct.toFixed(0)}%`, 'mch-cap', 'end').style.fill = uC;
      el('rect', { x: 20, y: 32, width: 110, height: 4, rx: 2, class: 'bar-track' }, ug);
      if (uF > 0)
        el('rect', { x: 20, y: 32, width: 110 * uF, height: 4, rx: 2, fill: uC }, ug);
      const uhov = e => {
        if (!opts.onSegHover) return;
        if (e.type === 'mouseleave') { opts.onSegHover(null); return; }
        opts.onSegHover(
          `GPU${g.index} compute utilisation — ${hwg.util_pct.toFixed(0)}% (nvidia-smi, not VRAM)`, e);
        if (e.type === 'mousemove' && opts.onSegHoverMove) opts.onSegHoverMove(e);
      };
      ug.addEventListener('mouseenter', uhov);
      ug.addEventListener('mousemove', uhov);
      ug.addEventListener('mouseleave', uhov);
    }
    const vitals = [live.temp_c != null && `${live.temp_c.toFixed(0)}°C`,
                    live.power_w != null && `${live.power_w.toFixed(0)} W`].filter(Boolean).join(' · ');
    if (vitals) txt(gg, 20, 52, vitals, 'mch-cap');
    // three fans in the clear band between the top row (util strip /
    // model chips) and the VRAM bar — tops align with the chip row
    const fanY = 70;
    const fan = fans[g.index] ||= { angle: 0, speed: 0 };
    fan.target = busy > .02 ? 40 + 680 * busy : 0;
    fan.blades = [];
    const hub = live.util_pct != null ? heat(busy) : '#39435a';   // same colour as the util bar
    [gpuW * 0.23, gpuW * 0.335, gpuW * 0.44].forEach(fx => {
      const fg = el('g', { transform: `translate(${fx},${fanY})`, class: 'fan' + (hasModels ? ' on' : '') }, gg);
      el('circle', { r: 32, class: 'fan' + (hasModels ? ' on' : ''), 'stroke-width': 1.4 }, fg);
      const blades = el('g', { transform: `rotate(${fan.angle.toFixed(1)})` }, fg);
      fan.blades.push(blades);
      for (let b = 0; b < 7; b++) {
        el('path', { d: 'M0 0 C 7 -12 20 -14 27 -8 C 18 -6 9 -3 0 0 Z', fill: '#2b3547',
                     transform: `rotate(${b * 51.4})` }, blades);
      }
      el('circle', { r: 7, fill: '#232b3a', stroke: '#39435a' }, fg);
      el('circle', { r: 3.2, fill: hub }, fg);
    });

    // shroud header — one line: "GPU n  RTX 3090" left, "used / cap · pct" right
    const rx = gpuW * 0.56;
    const gTitle = txt(gg, rx, 26, '', 'mch-big');
    gTitle.textContent = '';
    const _gi = el('tspan', { class: 'mch-title' }, gTitle);
    _gi.textContent = `GPU ${g.index}`;
    const _gn = el('tspan', { dx: 10 }, gTitle);
    _gn.textContent = shortGpu(g.name);
    const usedPct = g.pct;
    const gCap = txt(gg, gpuW - 18, 26, '', 'mch-label', 'end');
    gCap.textContent = '';
    const _cu = el('tspan', {}, gCap);
    _cu.textContent = `${fmtGB(g.used_gb + g.system_gb)} / ${fmtGB(g.capacity_gb)} GiB`;
    const _cp = el('tspan', { dx: 8 }, gCap);
    _cp.textContent = `${usedPct.toFixed(0)}%`;
    _cp.style.fill = usedPct > 95 ? 'var(--red)' : usedPct > 80 ? 'var(--yellow)' : 'var(--fg2)';

    // docked model chips — scale to fit, wrap into extra rows as needed
    const docked = [...new Set(g.segments.map(s => s.model))];
    const shorts = docked.map(mn => (opts.displayName || (n => n.split(':')[0].split('/').pop()))(mn));
    const chipW = s => Math.min(150, 34 + Math.min(s.length, 18) * 6.4);
    const maxX = gpuW - 16;
    let cx = rx, cy = 38, i = 0;
    while (i < docked.length && cy + 20 <= gpuH - 46) {   // stop above the VRAM caption
      const room = maxX - cx;
      let used = 0, j = i;
      while (j < docked.length && used + (j > i ? 8 : 0) + chipW(shorts[j]) <= room) {
        used += (j > i ? 8 : 0) + chipW(shorts[j]); j++;
      }
      if (j === i) j = i + 1;                    // at least one, shrunk
      const row = docked.slice(i, j);
      const need = row.reduce((a, _, k) => a + chipW(shorts[i + k]), 0)
        + 8 * (row.length - 1);
      const shrink = Math.min(1, room / need);
      for (let k = 0; k < row.length; k++) {
        const mn = row[k], short = shorts[i + k];
        const cw = Math.max(42, chipW(short) * shrink);
        if (cx + cw > maxX) break;
        const chars = Math.max(3, Math.floor((cw - 30) / 6.4));
        const cg = el('g', { class: 'mchip' + (hl ? (mn === hl ? ' hl' : ' dimmed') : ''),
                     'data-model': mn, 'data-tip': mn }, gg);
        el('rect', { x: cx, y: cy, width: cw, height: 20, rx: 5,
                     fill: mix(colors[mn] || '#888', '#000000', 0.55),
                     stroke: colors[mn] || '#888', 'stroke-width': 1 }, cg);
        txt(cg, cx + cw / 2, cy + 14, short.slice(0, Math.min(18, chars)),
            'seg-label', 'middle').style.fill = '#e8ecf4';
        cg.addEventListener('mouseenter', () => opts.onModelHover && opts.onModelHover(mn));
        cg.addEventListener('mouseleave', () => opts.onModelHover && opts.onModelHover(null));
        cx += cw + 8;
      }
      i = j; cx = rx; cy += 22;
    }
    if (i < docked.length)
      txt(gg, maxX - 4, cy + 14, `+${docked.length - i}`, 'mch-cap', 'end')
        .style.fill = 'var(--dim)';

    // VRAM segmented bar along the bottom — full card width
    const bx = 16, by = gpuH - 40, bw = gpuW - 32, bh = 26;
    txt(gg, bx, by - 5, 'VRAM', 'mch-cap');
    el('rect', { x: bx, y: by, width: bw, height: bh, rx: 5, class: 'bar-track' }, gg);
    let acc = 0;
    const total = Math.max(g.capacity_gb, 0.01);
    const segs = [{ model: '', part: 'system', gb: g.system_gb }, ...g.segments];
    const clipId = `clip-g${gi}`;
    const clip = el('clipPath', { id: clipId }, defs);
    el('rect', { x: bx, y: by, width: bw, height: bh, rx: 5 }, clip);
    const segG = el('g', { 'clip-path': `url(#${clipId})` }, gg);
    for (const s of segs) {
      const w = bw * s.gb / total;
      if (w < 0.4) { acc += s.gb; continue; }
      const fill = s.part === 'system' ? '#39414f' : partFill(colors[s.model] || '#888', s.part);
      const r = el('rect', {
        x: bx + bw * acc / total, y: by, width: w, height: bh,
        class: 'seg' + segCls(s, hl),
        fill, 'data-model': s.model || '',
      }, segG);
      flow(r, `g${g.index}|${s.model}|${s.part}`, 'x', bx + bw * acc / total, w);
      r.addEventListener('mouseenter', e => segHover(e, s, `GPU ${g.index}`));
      r.addEventListener('mousemove', e => segHover(e, s, `GPU ${g.index}`));
      r.addEventListener('mouseleave', e => segHover(e, s, `GPU ${g.index}`));
      if (w > 40) {
        const first = s.model && !segs.slice(0, segs.indexOf(s)).some(p => p.model === s.model);
        const lbl = s.model
          ? (first ? `${(opts.displayName || (n => n.split(':')[0].split('/').pop()))(s.model)} ${fmtSize(s.gb)}`
                   : `${s.part} ${fmtSize(s.gb)}`)
          : `sys ${fmtSize(s.gb)}`;
        const fits = [lbl, lbl.replace(/ [\d.]+ [GM]iB$/, ''), fmtSize(s.gb), ''].find(x => x.length * 6.2 < w - 6);
        const t = txt(segG, bx + bw * acc / total + w / 2, by + bh / 2 + 3.5, fits, 'seg-label', 'middle');
        t.style.fill = s.model ? inkFor(fill) : 'rgba(255,255,255,.55)';
      }
      acc += s.gb;
    }
    // "free" remainder text inside the bar if there's room
    const free = g.capacity_gb - g.system_gb - g.used_gb;
    const freeW = bw * free / total;
    if (freeW > 84) {
      txt(segG, bx + bw * acc / total + freeW / 2, by + bh / 2 + 3,
          `${fmtSize(free)} free`, 'seg-label').style.fill = 'rgba(160,170,190,.4)';
    }
    if (usedPct > 100) {
      el('rect', { x: -1.5, y: -1.5, width: gpuW + 3, height: gpuH + 3, rx: 11,
                   fill: 'none', stroke: 'var(--red)', 'stroke-width': 1.6,
                   'stroke-dasharray': '6 4', opacity: .8 }, gg);
    }
  });

  return { height: vh };
}

function segCls(s, hl) {
  let c = '';
  if (hl) c += s.model === hl ? ' hl' : ' dimmed';
  return c;
}

function shortGpu(name) {
  return (name || 'GPU').replace('NVIDIA GeForce ', '').replace('AMD Radeon ', '').slice(0, 20);
}

function wrapText(parent, s, x, y, maxW, cls, anchor) {
  // crude wrap into ≤2 lines of ~maxW/5.6 chars
  const cpl = Math.max(8, Math.floor(maxW / 5.4));
  const words = s.split(' ');
  let l1 = '', l2 = '';
  for (const w of words) {
    if ((l1 + ' ' + w).trim().length <= cpl) l1 = (l1 + ' ' + w).trim();
    else l2 = (l2 + ' ' + w).trim();
  }
  txt(parent, x, y, l1, cls, anchor);
  if (l2) txt(parent, x, y + 11, l2.slice(0, cpl * 1.2), cls, anchor);
}
