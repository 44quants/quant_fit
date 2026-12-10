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

export function drawMachine(svg, hw, slots, colors, opts = {}) {
  svg.innerHTML = '';
  const gpus = slots.filter(s => s.kind === 'gpu');
  const ram = slots.find(s => s.kind === 'ram');
  const hl = opts.highlight || null;
  // layout: title ~56 | cpu/dimms row → gpuY0 | gpus ×(132+16) | psu ~60
  const vw = 960;
  const vh = 268 + gpus.length * 148 + 84;
  svg.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
  svg.dataset.vbH = vh;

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
  for (let i = 0; i < 26; i++) {
    el('circle', { cx: 30 + (i % 9) * 72, cy: 30 + Math.floor(i / 9) * ((vh - 60) / 2.2), r: 1.4, class: 'mch-via' }, board);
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

  // ---------------- RAM DIMMs (visual) — next to CPU
  const dimmX0 = cpuX + cpuW + 34, dimmY = 60, dimmH = 158, dimmW = 22, dimmGap = 9;
  const ramCap = ram ? ram.capacity_gb : hw.ram_total_gb;
  const ramFull = ram ? (ram.used_gb + ram.system_gb) : hw.ram_used_gb;
  const nDim = 4;
  const dimmBank = el('g', {}, board);
  clickable(dimmBank, { kind: 'ram' });
  el('rect', { x: dimmX0 - 6, y: dimmY - 22, width: nDim * (dimmW + dimmGap) - dimmGap + 12,
               height: dimmH + 60, fill: 'transparent' }, dimmBank);
  // each DIMM is a miniature of the SYSTEM RAM column: same stacked
  // semantics — system gray at the bottom, model segments in palette colors
  const dimmSegs = ram
    ? [{ model: '', part: 'system', gb: ram.system_gb }, ...ram.segments]
    : [{ model: '', part: 'system', gb: ramFull }];
  const dimmTotal = Math.max(ramCap, 0.01);
  for (let i = 0; i < nDim; i++) {
    const x = dimmX0 + i * (dimmW + dimmGap);
    const dg = el('g', {}, dimmBank);
    el('rect', { x: x - 3, y: dimmY - 4, width: dimmW + 6, height: dimmH + 8, rx: 4, class: 'dev-frame' }, dg);
    el('rect', { x, y: dimmY, width: dimmW, height: dimmH, rx: 2, fill: 'url(#dimm-tex)', stroke: '#2a3347' }, dg);
    const clip = el('clipPath', { id: `clip-dimm${i}` }, defs);
    el('rect', { x, y: dimmY, width: dimmW, height: dimmH, rx: 2 }, clip);
    const stack = el('g', { 'clip-path': `url(#clip-dimm${i})` }, dg);
    let acc = 0;
    for (const s of dimmSegs) {
      const h = dimmH * s.gb / dimmTotal;
      if (h < 0.8) { acc += s.gb; continue; }
      const y = dimmY + dimmH - dimmH * (acc + s.gb) / dimmTotal;
      const fill = s.part === 'system' ? '#39414f' : partFill(colors[s.model] || '#888', s.part);
      const r = el('rect', { x, y, width: dimmW, height: h, fill,
                             'data-model': s.model || '', opacity: .85 }, stack);
      r.addEventListener('mouseenter', e => segHover(e, s, 'RAM'));
      r.addEventListener('mousemove', e => segHover(e, s, 'RAM'));
      r.addEventListener('mouseleave', e => segHover(e, s, 'RAM'));
      acc += s.gb;
    }
    // contact pins at bottom
    el('rect', { x, y: dimmY + dimmH - 6, width: dimmW, height: 6, fill: '#c9a86a', opacity: .5 }, dg);
    dg.setAttribute('class', 'dimm');
  }
  txt(board, dimmX0 + (nDim * (dimmW + dimmGap)) / 2 - dimmGap / 2, dimmY - 16, 'RAM', 'mch-title', 'middle');
  txt(board, dimmX0 + (nDim * (dimmW + dimmGap)) / 2 - dimmGap / 2, dimmY + dimmH + 26,
      `${fmtGB(ramFull)} / ${fmtGB(ramCap)} GiB`, 'mch-cap', 'middle');

  // ---------------- disk / models store chip (top right zone)
  const diskX = 706, diskY = 60;
  const diskW = Math.min(330, 940 - diskX - 14), diskH = 96;
  const disk = el('g', { transform: `translate(${diskX},${diskY})` }, board);
  clickable(disk, { kind: 'disk' });
  el('rect', { x: 0, y: 0, width: diskW, height: diskH, rx: 8, class: 'dev-frame' }, disk);
  el('rect', { x: 10, y: 20, width: 30, height: 56, rx: 3, fill: '#1b2230', stroke: '#2a3347' }, disk);
  el('circle', { cx: 25, cy: 48, r: 9, fill: 'none', stroke: '#39435a' }, disk);
  el('circle', { cx: 25, cy: 48, r: 2.5, fill: '#39435a' }, disk);
  txt(disk, 52, 28, 'MODEL STORE', 'mch-title');
  txt(disk, 52, 47, hw.ollama_models_dir || '~/.ollama', 'mch-cap');
  const diskPct = hw.disk_total_gb ? 100 * (hw.disk_total_gb - hw.disk_free_gb) / hw.disk_total_gb : 0;
  el('rect', { x: 52, y: 66, width: diskW - 64, height: 7, rx: 3.5, class: 'bar-track' }, disk);
  el('rect', { x: 52, y: 66, width: (diskW - 64) * Math.min(1, diskPct / 100), height: 7, rx: 3.5,
               fill: diskPct > 90 ? 'var(--red)' : 'var(--dim)' }, disk);
  txt(disk, 52, 87, `${fmtSize(hw.disk_free_gb)} free`, 'mch-cap');

  // pending downloads note
  const pulling = opts.pulling || {};
  const pullNames = Object.keys(pulling).filter(k =>
    !['done', 'error', 'stale'].includes(pulling[k].status));
  if (pullNames.length) {
    const p0 = pulling[pullNames[0]];
    txt(disk, 52, diskH + 18,
        `↓ pulling ${pullNames[0]} ${p0.pct ?? ''}%` +
        (p0.total_gb > 0 ? ` · ${fmtSizeDec(p0.done_gb)} / ${fmtSizeDec(p0.total_gb)}` : ''),
        'mch-cap').style.fill = 'var(--orange)';
  }

  // ---------------- system RAM column (far right)
  const ramColX = diskX, ramColY = diskY + diskH + 30;
  const ramColW = diskW, ramColH = vh - ramColY - 96;
  const ramG = el('g', { transform: `translate(${ramColX},${ramColY})` }, board);
  clickable(ramG, { kind: 'ram' });
  el('rect', { x: 0, y: 0, width: ramColW, height: ramColH, rx: 8, class: 'dev-frame' }, ramG);
  txt(ramG, 14, 20, 'SYSTEM RAM', 'mch-title');
  txt(ramG, ramColW - 12, 20, `${fmtGB(ram?.used_gb + ram?.system_gb)} / ${fmtGB(ramCap)} GiB`, 'mch-cap', 'end');
  // vertical stacked bar
  const barX = 14, barY = 30, barW = ramColW - 28, barH = ramColH - 66;
  el('rect', { x: barX, y: barY, width: barW, height: barH, rx: 5, class: 'bar-track' }, ramG);
  if (ram) {
    let acc = 0;
    const total = Math.max(ram.capacity_gb, 0.01);
    const segs = [{ model: '', part: 'system', gb: ram.system_gb }, ...ram.segments];
    const over = (ram.used_gb + ram.system_gb) > ram.capacity_gb;
    const clip = el('clipPath', { id: 'clip-ram' }, defs);
    el('rect', { x: barX, y: barY, width: barW, height: barH, rx: 5 }, clip);
    const ramSeg = el('g', { 'clip-path': 'url(#clip-ram)' }, ramG);
    for (const s of segs) {
      const h = barH * s.gb / total;
      if (h < 0.5) { acc += s.gb; continue; }
      const y = barY + barH - barH * (acc + s.gb) / total;
      const fill = s.part === 'system' ? '#39414f' : partFill(colors[s.model] || '#888', s.part);
      const r = el('rect', {
        x: barX + 1, y: y + 0.4, width: barW - 2, height: Math.max(0, h - 0.8),
        class: 'seg' + segCls(s, hl), rx: 1.5,
        fill, 'data-model': s.model || '',
      }, ramSeg);
      r.addEventListener('mouseenter', e => segHover(e, s, 'RAM'));
      r.addEventListener('mousemove', e => segHover(e, s, 'RAM'));
      r.addEventListener('mouseleave', e => segHover(e, s, 'RAM'));
      if (h > 13 && s.gb > 0.3) {
        const t = txt(ramSeg, barX + barW / 2, y + h / 2 + 3,
            `${s.model ? (opts.displayName || (n => n.split(':')[0].split('/').pop()))(s.model).slice(0, 14) : 'system'} ${fmtSize(s.gb)}`,
            'seg-label', 'middle');
        t.style.fill = s.model ? inkFor(fill) : 'rgba(255,255,255,.55)';
      }
      acc += s.gb;
    }
    if (over) {
      el('rect', { x: -1.5, y: -1.5, width: ramColW + 3, height: ramColH + 3, rx: 9,
                   fill: 'none', stroke: 'var(--red)', 'stroke-width': 1.6,
                   'stroke-dasharray': '6 4', opacity: .8 }, ramG);
      const tag = txt(ramG, ramColW / 2, ramColH - 8,
          `needs ${fmtSize(ram.used_gb + ram.system_gb - ram.capacity_gb)} more`, 'seg-label', 'middle');
      tag.style.fill = 'var(--red)';
    }
  }

  // ---------------- GPU cards (the stars)
  const gpuX0 = 40, gpuY0 = cpuY + cpuH + 44;
  const gpuW = 640, gpuH = 132, gpuGap = 16;
  gpus.forEach((g, gi) => {
    const y = gpuY0 + gi * (gpuH + gpuGap);
    const gg = el('g', { transform: `translate(${gpuX0},${y})` }, board);
    clickable(gg, { kind: 'gpu', index: g.index });
    // PCIe slot line above the card
    el('rect', { x: -6, y: -10, width: gpuW + 12, height: 5, rx: 2.5, class: 'pcie-notch' }, gg);
    // card body
    el('rect', { x: 0, y: 0, width: gpuW, height: gpuH, rx: 10, fill: 'url(#card-g)', stroke: '#2f3a52', 'stroke-width': 1.2 }, gg);
    // PCIe connector tab on the left edge
    el('rect', { x: -8, y: gpuH * 0.3, width: 10, height: gpuH * 0.42, rx: 2, fill: '#c9a86a', opacity: .45 }, gg);
    // backplate screws
    [[8, 8], [gpuW - 8, 8], [8, gpuH - 8], [gpuW - 8, gpuH - 8]].forEach(([sx, sy]) =>
      el('circle', { cx: sx, cy: sy, r: 2.2, fill: '#2b3547' }, gg));

    const hasModels = g.segments.length > 0;
    // SM utilisation gauge — top-left corner, mirrors the CPU bar
    const hwg = (hw.gpus || []).find(x => x.index === g.index);
    if (hwg && hwg.util_pct != null) {
      const uF = Math.min(1, hwg.util_pct / 100);
      const uC = uF > .85 ? 'var(--red)' : uF > .6 ? 'var(--yellow)' : 'var(--accent)';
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
    // two fans
    const fanY = gpuH / 2 + 12;
    [gpuW * 0.13, gpuW * 0.36].forEach(fx => {
      const fg = el('g', { transform: `translate(${fx},${fanY})`, class: 'fan' + (hasModels ? ' on' : '') }, gg);
      el('circle', { r: 34, class: 'fan' + (hasModels ? ' on' : ''), 'stroke-width': 1.4 }, fg);
      const blades = el('g', { class: 'blades' }, fg);
      for (let b = 0; b < 7; b++) {
        el('path', { d: 'M0 0 C 7 -12 20 -14 27 -8 C 18 -6 9 -3 0 0 Z', fill: '#2b3547',
                     transform: `rotate(${b * 51.4})` }, blades);
      }
      el('circle', { r: 7, fill: '#232b3a', stroke: '#39435a' }, fg);
      el('circle', { r: 2.4, fill: hasModels ? 'var(--accent)' : '#39435a' }, fg);
    });

    // shroud header: name + stats (right zone)
    const rx = gpuW * 0.56;
    txt(gg, rx, 24, `GPU ${g.index}`, 'mch-title');
    txt(gg, rx, 42, shortGpu(g.name), 'mch-big');
    const usedPct = g.pct;
    txt(gg, gpuW - 18, 24, `${fmtGB(g.used_gb + g.system_gb)} / ${fmtGB(g.capacity_gb)} GiB`, 'mch-label', 'end');
    txt(gg, gpuW - 18, 40, `${usedPct.toFixed(0)}%`, 'mch-cap', 'end')
      .style.fill = usedPct > 95 ? 'var(--red)' : usedPct > 80 ? 'var(--yellow)' : 'var(--fg2)';

    // docked model chips — scale to fit, wrap to a second row if needed
    const docked = [...new Set(g.segments.map(s => s.model))];
    const shorts = docked.map(mn => (opts.displayName || (n => n.split(':')[0].split('/').pop()))(mn));
    const chipW = s => Math.min(150, 34 + Math.min(s.length, 18) * 6.4);
    const maxX = gpuW - 16;
    let cx = rx, cy = 44, i = 0;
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
      r.addEventListener('mouseenter', e => segHover(e, s, `GPU ${g.index}`));
      r.addEventListener('mousemove', e => segHover(e, s, `GPU ${g.index}`));
      r.addEventListener('mouseleave', e => segHover(e, s, `GPU ${g.index}`));
      if (w > 62 && s.gb > 0.3) {
        const first = s.model && !segs.slice(0, segs.indexOf(s)).some(p => p.model === s.model);
        const lbl = s.model
          ? (first ? `${(opts.displayName || (n => n.split(':')[0].split('/').pop()))(s.model)} ${fmtSize(s.gb)}`
                   : `${s.part} ${fmtSize(s.gb)}`)
          : `sys ${fmtSize(s.gb)}`;
        const t = txt(segG, bx + bw * acc / total + w / 2, by + bh / 2 + 3, lbl, 'seg-label', 'middle');
        t.style.fill = s.model ? inkFor(fill) : 'rgba(255,255,255,.55)';
      }
      acc += s.gb;
    }
    // "free" remainder text inside the bar if there's room
    const free = g.capacity_gb - g.system_gb - g.used_gb;
    const freeW = bw * free / total;
    if (freeW > 50) {
      txt(segG, bx + bw * acc / total + freeW / 2, by + bh / 2 + 3,
          `${fmtSize(free)} free`, 'seg-label').style.fill = 'rgba(160,170,190,.4)';
    }
    if (usedPct > 100) {
      el('rect', { x: -1.5, y: -1.5, width: gpuW + 3, height: gpuH + 3, rx: 11,
                   fill: 'none', stroke: 'var(--red)', 'stroke-width': 1.6,
                   'stroke-dasharray': '6 4', opacity: .8 }, gg);
    }
  });

  // ---------------- PSU hint bottom-left
  const psuY = gpuY0 + gpus.length * (gpuH + gpuGap) + 6;
  if (psuY + 60 < vh) {
    const psu = el('g', { transform: `translate(${gpuX0},${psuY})` }, board);
    clickable(psu, { kind: 'psu' });
    el('rect', { x: 0, y: 0, width: 200, height: 52, rx: 8, class: 'dev-frame' }, psu);
    for (let i = 0; i < 12; i++) {
      el('rect', { x: 14 + (i % 6) * 9, y: 12 + Math.floor(i / 6) * 12, width: 5, height: 8, rx: 1, fill: '#232b3a' }, psu);
    }
    txt(psu, 82, 24, 'PSU', 'mch-cap');
    txt(psu, 82, 38, 'powering the fit', 'mch-cap');
  }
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
