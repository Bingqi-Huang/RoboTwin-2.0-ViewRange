/* RoboTwin 2.0-ViewRange project page.
 * Plain ES2020, no dependencies. Scores come from data/leaderboard.json, speed
 * measurements from data/acceleration.json, camera bounds from data/camera_ranges.json. */
(() => {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const LEADERBOARD_URL = './data/leaderboard.json';
  const ACCEL_URL = './data/acceleration.json';
  const RANGES_URL = './data/camera_ranges.json';

  const GROUPS = [
    { key: 'normal', label: 'Normal', color: '#222a35' },
    { key: 'training_range', label: 'Training Range', color: '#3f8fd8' },
    { key: 'held_out', label: 'Held Out', color: '#9cc5ec' },
    { key: 'near', label: 'Near', color: '#f0c677' },
    { key: 'middle', label: 'Middle', color: '#e39d34' },
    { key: 'far', label: 'Far', color: '#b1650f' },
  ];
  const NEW_MEAN = { key: 'new_cameras', label: 'New (mean)', color: '#1c66ad' };
  const OFFICIAL = { key: 'official', label: 'Official RoboTwin 2.0-Plus', color: '#7d899a' };
  const GROUP_COLOR = Object.fromEntries(GROUPS.map((g) => [g.key, g.color]));

  const ZERO_SHOT = 'Zero-Shot';
  const SFT = 'ViewRange SFT';
  const SERIES = [
    { key: 'official', short: 'Official', label: 'Official Checkpoint (Zero-Shot)', color: '#7d899a', shape: 'circle', dash: '5 4' },
    { key: 'tuned', short: SFT, label: 'ViewRange Multi-View SFT', color: '#a3195b', shape: 'diamond', dash: '' },
  ];
  // Assigned to base models in data order and kept when the view is filtered.
  const BASE_COLORS = ['#6a4ce2', '#00997d', '#8a5a00', '#e0609a'];
  const AXES = [
    { key: 'distance', label: 'Distance' },
    { key: 'azimuth', label: 'Azimuth' },
    { key: 'elevation', label: 'Elevation' },
    { key: 'rotation', label: 'Rotation' },
  ];
  const REGIONS = [
    { key: 'new_cameras', label: 'New Cameras' },
    { key: 'training_range', label: 'Training Range' },
    { key: 'held_out', label: 'Held Out' },
  ];

  const state = {
    tab: 'full',
    track: 'all',
    query: '',
    showCI: false,
    category: { full: 'all', compact: 'all', paired: 'all' },
    sort: {
      full: { key: 'new_cameras', dir: 'desc' },
      compact: { key: 'new_cameras', dir: 'desc' },
    },
    region: 'new_cameras',
    curveBase: 'All',
    axis: 'distance',
  };
  const store = { board: null, full: [], compact: [], bases: [], accel: null, ranges: null };

  /* ---------- Small helpers ---------- */

  const $ = (id) => document.getElementById(id);
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const fmt = (v, digits = 1) => (isNum(v) ? v.toFixed(digits) : '–');
  const fmtInt = (v) => (isNum(v) ? Math.round(v).toLocaleString('en-US') : '–');
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  function signed(v, digits = 1) {
    if (!isNum(v)) return '–';
    const body = Math.abs(v).toFixed(digits);
    if (Number(body) === 0) return body;
    return (v > 0 ? '+' : '−') + body;
  }

  function append(node, kids) {
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }

  function setAttrs(node, attrs) {
    for (const [name, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (name.startsWith('on') && typeof value === 'function') {
        node.addEventListener(name.slice(2), value);
      } else if (name === 'style' && typeof value === 'object') {
        Object.assign(node.style, value);
      } else {
        node.setAttribute(name, value === true ? '' : String(value));
      }
    }
    return node;
  }

  const el = (tag, attrs, ...kids) => append(setAttrs(document.createElement(tag), attrs), kids);
  const svg = (tag, attrs, ...kids) => append(setAttrs(document.createElementNS(SVG_NS, tag), attrs), kids);

  function replace(node, ...kids) {
    if (!node) return;
    node.textContent = '';
    append(node, kids);
  }

  function bindText(values) {
    document.querySelectorAll('[data-bind]').forEach((node) => {
      const value = values[node.dataset.bind];
      if (value !== undefined) node.textContent = value;
    });
  }

  async function loadJSON(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function loadErrorNotice(file, error) {
    const local = window.location.protocol === 'file:';
    const help = local
      ? el('p', null, 'Browsers block data loading on pages opened directly from disk. From the repository root, run ',
        el('code', null, 'python -m http.server 8000 --directory docs'),
        ' and open ', el('code', null, 'http://localhost:8000'), '.')
      : el('p', null, `The request failed (${error && error.message ? error.message : 'unknown error'}). Reload the page, or open `,
        el('a', { href: `./data/${file}` }, `data/${file}`), ' directly.');
    return el('div', { class: 'notice notice-error', role: 'alert', style: { margin: '20px' } },
      el('p', null, el('b', null, `Could not load data/${file}.`)), help);
  }

  function onWidthChange(node, callback) {
    if (!node || typeof ResizeObserver === 'undefined') return;
    let last = Math.round(node.clientWidth);
    new ResizeObserver(() => {
      const width = Math.round(node.clientWidth);
      if (width === last || width === 0) return;
      last = width;
      callback();
    }).observe(node);
  }

  function marker(shape, x, y, color, r = 4.5) {
    if (shape === 'square') {
      return svg('rect', { x: x - r + 0.4, y: y - r + 0.4, width: 2 * r - 0.8, height: 2 * r - 0.8, fill: color });
    }
    if (shape === 'diamond') {
      const d = r + 1.2;
      return svg('path', { d: `M${x} ${y - d}L${x + d} ${y}L${x} ${y + d}L${x - d} ${y}Z`, fill: color });
    }
    return svg('circle', { cx: x, cy: y, r, fill: color });
  }

  function seriesIcon(series) {
    return svg('svg', { width: 30, height: 14, viewBox: '0 0 30 14', 'aria-hidden': 'true' },
      svg('line', { x1: 0, x2: 30, y1: 7, y2: 7, stroke: series.color, 'stroke-width': 2, 'stroke-dasharray': series.dash || null }),
      marker(series.shape, 15, 7, series.color));
  }

  /* ---------- Data preparation ---------- */

  function trackOf(text) {
    const match = /^Track\s+([AB])\b/i.exec(text || '');
    return match ? match[1].toUpperCase() : null;
  }

  function trainingOf(text) {
    if (/zero-shot/i.test(text || '')) return ZERO_SHOT;
    return /\bSFT\b/i.test(text || '') ? SFT : text || '';
  }

  const safeUrl = (url) => (/^https:\/\//i.test(url || '') ? url : null);

  function normalizeModels(models) {
    const rows = (Array.isArray(models) ? models : []).map((m) => {
      const groups = (m.viewrange && m.viewrange.groups) || {};
      return {
        model: m.model || '',
        family: m.family || '',
        category: m.category || '',
        weights: m.base_weights || '',
        weightsUrl: safeUrl(m.base_weights_url),
        training: trainingOf(m.training_regime),
        trainingText: m.training_regime || '',
        track: trackOf(m.submission_track),
        trackText: m.submission_track || '',
        cells: { ...groups, official: m.official_camera_viewpoints || null },
        meta: m.viewrange || {},
      };
    });
    const newRate = (row) => (row.cells.new_cameras ? row.cells.new_cameras.rate : -Infinity);
    // Competition ranking: equal New (mean) scores share a rank.
    rows.forEach((row) => {
      row.rank = 1 + rows.filter((other) => newRate(other) > newRate(row) + 1e-9).length;
    });
    return rows;
  }

  // Each base model pairs its released checkpoint with the fine-tuned model built on the same weights.
  function buildBases(board, rows) {
    const paired = (board.full_tier && board.full_tier.paired_viewrange_sft_minus_official) || {};
    return Object.keys(paired).map((name, i) => {
      const official = rows.find((r) => r.model === name) || null;
      const tuned = official ? rows.find((r) => r.training === SFT && r.weights === official.weights) || null : null;
      return { name, color: BASE_COLORS[i % BASE_COLORS.length], official, tuned, delta: paired[name] };
    });
  }

  function tierInfo(rows) {
    const meta = rows.length ? rows[0].meta : {};
    const perTask = meta.n_episodes / (meta.n_tasks * GROUPS.length);
    return { tasks: meta.n_tasks, episodes: meta.n_episodes, perTask, models: rows.length };
  }

  function bindBoard() {
    const full = tierInfo(store.full);
    const compact = tierInfo(store.compact);
    const names = new Set([...store.full, ...store.compact].map((r) => r.model));
    const values = { 'groups.count': String(GROUPS.length), 'models.count': String(names.size) };
    for (const [name, t] of [['full', full], ['compact', compact]]) {
      if (!isNum(t.tasks) || !isNum(t.perTask)) continue;
      const product = `${t.tasks} × ${t.perTask} × ${GROUPS.length} = ${fmtInt(t.episodes)}`;
      values[`${name}.tasks`] = String(t.tasks);
      values[`${name}.episodes`] = fmtInt(t.episodes);
      values[`${name}.formula`] = `${product} episodes`;
      values[`${name}.tab`] = `${t.models} models, ${product} eps`;
    }
    bindText(values);
  }

  /* ---------- Leaderboard tables ---------- */

  const SCORE_COLUMNS = [...GROUPS, NEW_MEAN];
  const MODEL_COLUMNS = [
    { key: 'model', label: 'Model', type: 'text', id: true },
    { key: 'weights', label: 'Base Weights', type: 'text' },
    { key: 'training', label: 'Training', type: 'text' },
    { key: 'track', label: 'Track', type: 'text' },
    ...SCORE_COLUMNS.map((c) => ({ ...c, type: 'score' })),
  ];
  const RANK_COLUMN = { key: 'rank', label: 'Rank', type: 'rank' };
  const COLUMNS = {
    full: [RANK_COLUMN, ...MODEL_COLUMNS, { ...OFFICIAL, type: 'score' }],
    compact: [RANK_COLUMN, { key: 'category', label: 'Category', type: 'text' }, ...MODEL_COLUMNS],
  };
  const FILTER_KEY = { full: 'family', compact: 'category' };

  function sortValue(row, column) {
    if (column.type === 'score') {
      const cell = row.cells[column.key];
      return cell && isNum(cell.rate) ? cell.rate : null;
    }
    return row[column.key];
  }

  function sortRows(rows, tab) {
    const { key, dir } = state.sort[tab];
    const column = COLUMNS[tab].find((c) => c.key === key) || COLUMNS[tab][0];
    const sign = dir === 'asc' ? 1 : -1;
    return [...rows].sort((a, b) => {
      const va = sortValue(a, column);
      const vb = sortValue(b, column);
      if (va === null && vb === null) return a.rank - b.rank;
      if (va === null) return 1;
      if (vb === null) return -1;
      const diff = column.type === 'text' ? String(va).localeCompare(String(vb)) : va - vb;
      return diff !== 0 ? sign * diff : a.rank - b.rank;
    });
  }

  function filterRows(rows, tab) {
    const filterKey = FILTER_KEY[tab];
    const terms = state.query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return rows.filter((row) => {
      if (state.track !== 'all' && row.track !== state.track) return false;
      if (state.category[tab] !== 'all' && row[filterKey] !== state.category[tab]) return false;
      const text = [row.model, row.family, row.category, row.weights, row.training, row.trainingText, row.trackText].join(' ').toLowerCase();
      return terms.every((term) => text.includes(term));
    });
  }

  function scoreDigits(tab, key) {
    if (tab === 'compact' && key !== 'new_cameras' && !state.showCI) return 0;
    return 1;
  }

  function scoreCell(row, column, tab) {
    const cell = row.cells[column.key];
    const rate = cell ? cell.rate : null;
    const digits = scoreDigits(tab, column.key);
    return el('td', { class: `num${column.key === 'new_cameras' ? ' col-new' : ''}` },
      el('div', { class: 'val' }, fmt(rate, digits)),
      state.showCI && cell ? el('div', { class: 'ci' }, `[${fmt(cell.ci_lo)}, ${fmt(cell.ci_hi)}]`) : null,
      el('div', { class: 'bar', 'aria-hidden': 'true' },
        el('span', { style: { width: `${isNum(rate) ? clamp(rate, 0, 100) : 0}%`, background: column.color } })));
  }

  // Repository names are long, so allow line breaks after separators.
  const breakable = (text) => text.split(/(?<=[/_])/).flatMap((part, i) => (i ? [el('wbr'), part] : [part]));

  function trainingBadge(row) {
    const kind = { [ZERO_SHOT]: 'zero', [SFT]: 'sft' }[row.training];
    return el('span', { class: `badge${kind ? ` badge-${kind}` : ''}`, title: row.trainingText }, row.training || '–');
  }

  function textCell(row, column) {
    if (column.type === 'rank') return el('td', { class: 'rank' }, row.rank);
    if (column.key === 'track') {
      return el('td', null, row.track
        ? el('span', { class: `badge badge-${row.track.toLowerCase()}`, title: row.trackText }, `Track ${row.track}`)
        : '–');
    }
    if (column.key === 'training') return el('td', null, trainingBadge(row));
    if (column.key === 'weights') {
      return el('td', { class: 'weights' }, row.weightsUrl
        ? el('a', { href: row.weightsUrl, target: '_blank', rel: 'noopener' }, breakable(row.weights))
        : breakable(row.weights || '–'));
    }
    if (column.id) return el('th', { scope: 'row', class: 'col-id' }, row.model);
    return el('td', { class: 'cat' }, row[column.key]);
  }

  function headerCell(column, tab) {
    const sort = state.sort[tab];
    const active = sort.key === column.key;
    const classes = [];
    if (column.type === 'score') classes.push('num');
    if (column.key === 'new_cameras') classes.push('col-new');
    if (column.id) classes.push('col-id');
    return el('th', {
      scope: 'col',
      class: classes.join(' ') || null,
      'aria-sort': active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none',
    }, el('button', {
      type: 'button',
      class: 'sort-btn',
      'data-sort': column.key,
      style: column.type === 'score' ? { borderBottomColor: column.color } : null,
      onclick: () => changeSort(tab, column),
    }, el('span', null, column.label),
    el('span', { class: 'arrow', 'aria-hidden': 'true' }, active ? (sort.dir === 'asc' ? '▲' : '▼') : '↕')));
  }

  function changeSort(tab, column) {
    const sort = state.sort[tab];
    if (sort.key === column.key) {
      sort.dir = sort.dir === 'asc' ? 'desc' : 'asc';
    } else {
      sort.key = column.key;
      sort.dir = column.type === 'score' ? 'desc' : 'asc';
    }
    const scroller = document.querySelector('#lb-content .table-scroll');
    const left = scroller ? scroller.scrollLeft : 0;
    renderLeaderboard();
    const next = document.querySelector('#lb-content .table-scroll');
    if (next) next.scrollLeft = left;
    const button = document.querySelector(`#lb-content [data-sort="${column.key}"]`);
    if (button) button.focus({ preventScroll: true });
  }

  function compactNote() {
    const t = tierInfo(store.compact);
    const first = store.compact[0];
    const axes = first && first.meta.axes ? first.meta.axes.new_cameras : null;
    const total = axes ? AXES.reduce((sum, a) => sum + (axes[a.key] ? axes[a.key].n : 0), 0) : 0;
    const weights = total
      ? AXES.map((a) => `${Math.round((100 * (axes[a.key] ? axes[a.key].n : 0)) / total)}% ${a.key}`).join(' / ')
      : '';
    return el('div', { class: 'notice' },
      el('p', null, el('b', null, 'Screening tier. '),
        `A strict subset of the Full Tier: the first ${t.perTask} episodes of ${t.tasks} stratified tasks. `,
        'Its 95% CIs are wider, so small gaps between models are not reliable.'),
      weights ? el('p', null, `Axis weights in each perturbed group: ${weights}.`) : null);
  }

  function renderScores(tab) {
    const all = store[tab];
    const rows = sortRows(filterRows(all, tab), tab);
    const columns = COLUMNS[tab];
    replace($('lb-note'), tab === 'compact' ? compactNote() : null);

    const body = rows.length
      ? rows.map((row) => el('tr', null,
        columns.map((c) => (c.type === 'score' ? scoreCell(row, c, tab) : textCell(row, c)))))
      : el('tr', null, el('td', { colspan: columns.length, class: 'empty' }, 'No models match these filters.'));
    replace($('lb-content'), el('div', { class: 'table-scroll', tabindex: '0', role: 'region', 'aria-label': 'Leaderboard table' },
      el('table', { class: 'lb-table' },
        el('thead', null, el('tr', null, columns.map((c) => headerCell(c, tab)))),
        el('tbody', null, body))));
    replace($('lb-count'), `Showing ${rows.length} of ${all.length} models. Rank follows New (mean) within the tier. Ties share a rank.`);
  }

  /* ---------- Fine-tuning impact ---------- */

  function deltaClass(cell) {
    if (cell.ci_lo > 0) return 'pos';
    if (cell.ci_hi < 0) return 'neg';
    return 'null';
  }

  function deltaCell(cell, limit, extraClass) {
    const cls = `num${extraClass ? ` ${extraClass}` : ''}`;
    if (!cell || !isNum(cell.diff_pp)) return el('td', { class: cls }, '–');
    const kind = deltaClass(cell);
    const pos = (v) => 50 + (50 * clamp(v, -limit, limit)) / limit;
    const zero = pos(0);
    const at = pos(cell.diff_pp);
    return el('td', { class: cls },
      el('div', { class: `delta ${kind}` }, signed(cell.diff_pp)),
      el('div', { class: 'ci' }, `[${signed(cell.ci_lo)}, ${signed(cell.ci_hi)}]`),
      el('div', { class: 'dbar', 'aria-hidden': 'true' },
        el('i', { class: `fill ${kind}-bg`, style: { left: `${Math.min(zero, at)}%`, width: `${Math.abs(at - zero)}%` } }),
        el('i', { class: `whisk ${kind}-bg`, style: { left: `${pos(cell.ci_lo)}%`, width: `${pos(cell.ci_hi) - pos(cell.ci_lo)}%` } })));
  }

  function deltaTable(bases, columns, getCell, className, label) {
    const cells = bases.flatMap((base) => columns.map((c) => getCell(base, c.key))).filter(Boolean);
    const limit = Math.max(1, ...cells.flatMap((c) => [Math.abs(c.ci_lo), Math.abs(c.ci_hi), Math.abs(c.diff_pp)]).filter(isNum));
    const extra = (c) => (c.key === 'new_cameras' ? 'col-new' : '');
    const heads = columns.map((c) => el('th', {
      scope: 'col',
      class: `num ${extra(c)}`,
      style: c.color ? { borderBottomColor: c.color } : null,
    }, c.label));
    const rows = bases.map((base) => el('tr', null,
      el('th', { scope: 'row' }, base.name),
      columns.map((c) => deltaCell(getCell(base, c.key), limit, extra(c)))));
    const table = el('table', { class: `paired-table ${className}` },
      el('thead', null, el('tr', null, el('th', { scope: 'col' }, 'Base model'), heads)),
      el('tbody', null, rows));
    return el('div', { class: 'table-scroll', tabindex: '0', role: 'region', 'aria-label': label }, table);
  }

  const groupDelta = (base, key) => (base.delta && base.delta.groups ? base.delta.groups[key] : null);
  function axisDelta(base, region, axis) {
    const axes = base.delta && base.delta.axes ? base.delta.axes[region] : null;
    return axes ? axes[axis] : null;
  }

  function chosenBases() {
    const chosen = state.category.paired;
    return store.bases.filter((b) => chosen === 'all' || b.name === chosen);
  }

  function drawAxisChart() {
    const host = $('axis-delta-chart');
    const tip = $('axis-delta-tip');
    if (!host || !host.clientWidth) return;
    if (tip) tip.hidden = true;
    const bases = chosenBases();
    const region = REGIONS.find((r) => r.key === state.region) || REGIONS[0];
    const W = Math.max(280, Math.floor(host.clientWidth));
    const H = 340;
    const m = { l: 44, r: 8, t: 26, b: 30 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    // One scale for every region and model, so switching views keeps bar lengths comparable.
    const ends = store.bases.flatMap((b) => REGIONS.flatMap((r) => AXES.flatMap((a) => {
      const cell = axisDelta(b, r.key, a.key);
      return cell ? [cell.ci_lo, cell.ci_hi] : [];
    }))).filter(isNum);
    const lo = Math.floor(Math.min(0, ...ends) / 25) * 25;
    const hi = Math.ceil(Math.max(25, ...ends) / 25) * 25;
    const y = (v) => m.t + ph * ((hi - v) / (hi - lo));
    const step = pw / AXES.length;
    const slot = Math.min(64, (step * 0.84) / Math.max(1, bases.length));
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': `Change in success rate by camera axis, ${region.label}` });

    for (let tick = lo; tick <= hi; tick += 25) {
      root.append(
        svg('line', { x1: m.l, x2: m.l + pw, y1: y(tick), y2: y(tick), stroke: tick === 0 ? '#5f6c82' : '#e1e6ee' }),
        svg('text', { x: m.l - 7, y: y(tick) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#46536a' }, signed(tick, 0)));
    }
    root.append(svg('text', { x: 0, y: 13, 'font-size': 12, fill: '#46536a' }, 'Change in success (percentage points)'));

    AXES.forEach((axis, i) => {
      const center = m.l + (i + 0.5) * step;
      root.append(svg('text', { x: center, y: H - 9, 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 600, fill: '#16202e' }, axis.label));
      bases.forEach((base, k) => {
        const cell = axisDelta(base, region.key, axis.key);
        if (!cell || !isNum(cell.diff_pp)) return;
        const x = center + (k - bases.length / 2) * slot;
        const top = Math.min(y(0), y(cell.diff_pp));
        const hit = svg('rect', {
          class: 'hit', x, y: m.t, width: slot, height: ph, tabindex: '0', role: 'img',
          'aria-label': `${axis.label}, ${base.name}: ${signed(cell.diff_pp)} points, 95% CI ${signed(cell.ci_lo)} to ${signed(cell.ci_hi)}`,
        });
        root.append(
          svg('rect', { x: x + 1.5, y: top, width: Math.max(2, slot - 3), height: Math.max(1, Math.abs(y(cell.diff_pp) - y(0))), fill: base.color }),
          svg('line', { x1: x + slot / 2, x2: x + slot / 2, y1: y(cell.ci_lo), y2: y(cell.ci_hi), stroke: '#16202e', 'stroke-width': 1.4 }),
          hit);
        bindTip(tip, hit, () => [
          el('p', null, `${axis.label}, ${region.label}`),
          el('div', null, el('span', null, base.name)),
          el('div', null, el('span', null, 'Official'), el('b', null, fmt(cell.rate_a))),
          el('div', null, el('span', null, 'ViewRange SFT'), el('b', null, fmt(cell.rate_b))),
          el('div', null, el('span', null, 'Change'), el('span', null, el('b', null, signed(cell.diff_pp)), ' ', el('em', null, `[${signed(cell.ci_lo)}, ${signed(cell.ci_hi)}]`))),
        ]);
      });
    });
    replace(host, root);
  }

  function renderPaired() {
    const bases = chosenBases();
    const region = REGIONS.find((r) => r.key === state.region) || REGIONS[0];
    replace($('lb-note'));
    replace($('lb-content'),
      el('div', { class: 'paired-block' },
        el('h3', null, 'ViewRange SFT − Official by camera group'),
        el('p', null, 'Change in success rate on the same Full Tier episodes, in percentage points, with 95% bootstrap CIs.'),
        deltaTable(bases, SCORE_COLUMNS, groupDelta, 'groups', 'ViewRange SFT minus official checkpoint by camera group')),
      el('div', { class: 'paired-block' },
        el('h3', null, 'ViewRange SFT − Official by camera axis'),
        el('p', null, 'Choose a camera region. Vertical lines on the bars show 95% CIs.'),
        el('div', { class: 'seg', role: 'group', 'aria-label': 'Camera region' },
          REGIONS.map((r) => el('button', {
            type: 'button',
            'data-region': r.key,
            'aria-pressed': r.key === region.key ? 'true' : 'false',
            onclick: () => {
              state.region = r.key;
              renderPaired();
              const button = document.querySelector(`#lb-content [data-region="${r.key}"]`);
              if (button) button.focus({ preventScroll: true });
            },
          }, r.label))),
        el('div', { class: 'legend' }, bases.map((b) => el('span', null,
          el('i', { class: 'swatch', style: { background: b.color, marginRight: '0' } }), b.name))),
        el('div', { class: 'axis-chart' },
          el('div', { id: 'axis-delta-chart' }),
          el('div', { class: 'chart-tip', id: 'axis-delta-tip', role: 'status', hidden: true })),
        deltaTable(bases, AXES, (base, axis) => axisDelta(base, region.key, axis), 'axes', `ViewRange SFT minus official checkpoint by camera axis, ${region.label}`)));
    drawAxisChart();
    replace($('lb-count'), el('span', { class: 'key' },
      el('span', null, el('b', { class: 'delta pos' }, 'Green'), ' gain, CI above zero'),
      el('span', null, el('b', { class: 'delta neg' }, 'Red'), ' loss, CI below zero'),
      el('span', null, el('b', { class: 'delta null' }, 'Gray'), ' CI includes zero')));
  }

  function renderLeaderboard() {
    if (!store.board) return;
    if (state.tab === 'paired') renderPaired();
    else renderScores(state.tab);
  }

  function syncToolbar() {
    const paired = state.tab === 'paired';
    document.querySelectorAll('#lb-toolbar [data-tool]').forEach((node) => { node.hidden = paired; });
    const label = $('lb-category-label');
    if (label) label.textContent = { full: 'Family', compact: 'Category', paired: 'Base model' }[state.tab];
    const select = $('lb-category');
    if (!select) return;
    const options = paired
      ? store.bases.map((b) => b.name)
      : [...new Set(store[state.tab].map((r) => r[FILTER_KEY[state.tab]]).filter(Boolean))];
    replace(select, el('option', { value: 'all' }, 'All'), options.map((o) => el('option', { value: o }, o)));
    select.value = state.category[state.tab];
  }

  /* ---------- Chart tooltips ---------- */

  function placeTip(tip, target, content) {
    const host = tip ? tip.parentElement : null;
    if (!host) return;
    replace(tip, content);
    tip.hidden = false;
    const hostBox = host.getBoundingClientRect();
    const box = target.getBoundingClientRect();
    const center = box.left - hostBox.left + box.width / 2;
    const roomRight = hostBox.width - (center + box.width / 2);
    const preferred = roomRight > tip.offsetWidth + 16
      ? center + box.width / 2 + 4
      : center - box.width / 2 - tip.offsetWidth - 4;
    tip.style.left = `${clamp(preferred, 8, Math.max(8, hostBox.width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${box.top - hostBox.top + 24}px`;
  }

  function bindTip(tip, target, content, guide) {
    const show = () => {
      if (guide) guide.classList.add('on');
      placeTip(tip, target, content());
    };
    const hide = () => {
      if (guide) guide.classList.remove('on');
      if (tip) tip.hidden = true;
    };
    target.addEventListener('pointerenter', show);
    target.addEventListener('pointerleave', (event) => { if (event.pointerType !== 'touch') hide(); });
    target.addEventListener('focus', show);
    target.addEventListener('blur', hide);
  }

  /* ---------- Degradation curves ---------- */

  function drawCurve(holder, base, single) {
    const W = Math.max(280, Math.floor(holder.clientWidth));
    const H = single ? 400 : 280;
    const m = { l: 38, r: 10, t: 24, b: 42 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const step = pw / GROUPS.length;
    const x = (i) => m.l + (i + 0.5) * step;
    const y = (v) => m.t + ph * (1 - v / 100);
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': `${base.name}: success rate by camera group` });

    const firstNew = GROUPS.findIndex((g) => g.key === 'near');
    root.append(
      svg('rect', { x: m.l + firstNew * step, y: m.t, width: (GROUPS.length - firstNew) * step, height: ph, fill: '#fdf5e6' }),
      svg('text', { x: m.l + pw - 6, y: m.t + 16, 'text-anchor': 'end', 'font-size': 12, fill: '#74420a' }, 'New cameras'));
    for (const tick of [0, 25, 50, 75, 100]) {
      root.append(
        svg('line', { x1: m.l, x2: m.l + pw, y1: y(tick), y2: y(tick), stroke: tick === 0 ? '#98a4b5' : '#e1e6ee' }),
        svg('text', { x: m.l - 7, y: y(tick) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#46536a' }, tick));
    }
    root.append(svg('text', { x: 0, y: 13, 'font-size': 12, fill: '#46536a' }, 'Success (%)'));
    GROUPS.forEach((g, i) => {
      root.append(svg('text', { x: x(i), y: H - m.b + 17, 'text-anchor': 'middle', 'font-size': 12, fill: '#16202e' },
        g.label.split(' ').map((word, k) => svg('tspan', { x: x(i), dy: k === 0 ? 0 : 14 }, word))));
    });

    // The two series sit slightly apart so that close values stay readable.
    const dodge = Math.min(5, step * 0.08);
    SERIES.forEach((series, r) => {
      const row = base[series.key];
      if (!row) return;
      const points = GROUPS.map((g, i) => {
        const cell = row.cells[g.key];
        return cell && isNum(cell.rate) ? { px: x(i) + (r === 0 ? -dodge : dodge), cell } : null;
      }).filter(Boolean);
      const path = points.map((p, i) => `${i ? 'L' : 'M'}${p.px.toFixed(1)} ${y(p.cell.rate).toFixed(1)}`).join('');
      root.append(svg('path', { d: path, fill: 'none', stroke: series.color, 'stroke-width': 2.2, 'stroke-dasharray': series.dash || null }));
      for (const p of points) {
        if (single && isNum(p.cell.ci_lo) && isNum(p.cell.ci_hi)) {
          root.append(svg('line', { x1: p.px, x2: p.px, y1: y(p.cell.ci_lo), y2: y(p.cell.ci_hi), stroke: series.color, 'stroke-width': 1.4 }));
        }
        root.append(marker(series.shape, p.px, y(p.cell.rate), series.color));
      }
    });

    GROUPS.forEach((g, i) => {
      const guide = svg('line', { class: 'guide', x1: x(i), x2: x(i), y1: m.t, y2: m.t + ph });
      const cells = SERIES.map((series) => ({ series, cell: base[series.key] ? base[series.key].cells[g.key] : null })).filter((s) => s.cell);
      const hit = svg('rect', {
        class: 'hit', x: m.l + i * step, y: m.t, width: step, height: ph, tabindex: '0', role: 'img',
        'aria-label': `${g.label}: ${cells.map((s) => `${s.series.label} ${fmt(s.cell.rate)}`).join(', ')}`,
      });
      bindTip($('curve-tip'), hit, () => [
        el('p', null, `${base.name}, ${g.label}`),
        cells.map((s) => el('div', null, el('span', null, s.series.short),
          el('span', null, el('b', null, fmt(s.cell.rate)), ' ', el('em', null, `[${fmt(s.cell.ci_lo)}, ${fmt(s.cell.ci_hi)}]`)))),
      ], guide);
      root.append(guide, hit);
    });
    holder.append(root);
  }

  function renderCurves() {
    const host = $('curve-panels');
    if (!host || !store.bases.length) return;
    const tip = $('curve-tip');
    if (tip) tip.hidden = true;
    const chosen = store.bases.filter((b) => b.name === state.curveBase);
    const single = chosen.length === 1;
    const bases = single ? chosen : store.bases;
    host.classList.toggle('multi', !single);
    const holders = bases.map((base) => el('div', null, el('h4', null, base.name)));
    replace(host, holders);
    holders.forEach((holder, i) => drawCurve(holder, bases[i], single));
    replace($('curve-legend'),
      SERIES.map((series) => el('span', null, seriesIcon(series), series.label)),
      single ? el('span', null, 'Vertical lines show 95% CIs') : null);
  }

  function renderCurveButtons() {
    const host = $('curve-base');
    if (!host) return;
    const buttons = ['All', ...store.bases.map((b) => b.name)].map((name) => el('button', {
      type: 'button',
      'data-value': name,
      'aria-pressed': name === state.curveBase ? 'true' : 'false',
      onclick: () => {
        state.curveBase = name;
        buttons.forEach((b) => b.setAttribute('aria-pressed', b.dataset.value === name ? 'true' : 'false'));
        renderCurves();
      },
    }, name));
    replace(host, buttons);
  }

  /* ---------- Acceleration ---------- */

  const tierById = (id) => store.accel.comparison_tiers.find((t) => t.id === id) || null;
  const shortName = (tier) => tier.name.replace(/\s*\([^)]*\)\s*$/, '');
  const isEstimate = (tier) => /^Estimated/i.test(tier.note || '');
  const ACCENT_TIER = /^viewrange_/;

  function tierHardware(tier) {
    const gpus = /\d+(?:\+\d+)? GPUs?/.exec(tier.config || '');
    if (gpus) return gpus[0];
    return /1 Worker/i.test(tier.name) ? '1 worker' : '';
  }

  // Wall time on parity36 is stated in the tier's speedup or note text.
  function paritySeconds(tier) {
    const text = `${tier.speedup_vs_stage1_batched || ''} ${tier.note || ''}`;
    if (!/parity36/.test(`${text} ${tier.time_15k_str || ''}`)) return null;
    const match = /([\d,]+(?:\.\d+)?) s(?![\w/])/.exec(text);
    return match ? Number(match[1].replace(/,/g, '')) : null;
  }

  function drawBars(hostId, tipId, label, rows) {
    const host = $(hostId);
    const tip = $(tipId);
    if (!host || !host.clientWidth) return;
    if (tip) tip.hidden = true;
    const W = Math.max(260, Math.floor(host.clientWidth));
    const rowH = 66;
    const H = rows.length * rowH;
    const room = 12 + 7.6 * Math.max(...rows.filter((r) => isNum(r.value)).map((r) => r.text.length));
    const max = Math.max(...rows.map((r) => (isNum(r.high) ? r.high : r.value || 0)));
    const x = (v) => ((W - room) * v) / max;
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': label });
    rows.forEach((row, i) => {
      const top = i * rowH;
      const barY = top + 38;
      const title = svg('text', { x: 0, y: top + 14, 'font-size': 14, 'font-weight': 600, fill: '#16202e' }, shortName(row.tier));
      const hit = svg('rect', {
        class: 'hit', x: 0, y: top, width: W, height: rowH - 6, tabindex: '0', role: 'img',
        'aria-label': `${shortName(row.tier)}, ${row.setting}: ${row.text}`,
      });
      root.append(svg('text', { x: 0, y: top + 31, 'font-size': 12.5, fill: '#46536a' }, row.setting));
      if (isNum(row.value)) {
        const end = x(row.value);
        root.append(svg('rect', { x: 0, y: barY, width: Math.max(2, end), height: 15, rx: 2, fill: row.accent ? '#1c66ad' : '#8a96a8' }));
        if (isNum(row.low) && isNum(row.high)) {
          root.append(svg('path', { d: `M${x(row.low)} ${barY + 7.5}H${x(row.high)}M${x(row.low)} ${barY + 3}v9M${x(row.high)} ${barY + 3}v9`, stroke: '#16202e', 'stroke-width': 1.4, fill: 'none' }));
        }
        root.append(svg('text', { x: Math.max(end, isNum(row.high) ? x(row.high) : 0) + 8, y: barY + 12.5, 'font-size': 13.5, 'font-weight': 700, fill: '#16202e' }, row.text));
      } else {
        root.append(
          svg('line', { x1: 0.5, x2: 0.5, y1: barY, y2: barY + 15, stroke: '#8a96a8' }),
          svg('text', { x: 8, y: barY + 12.5, 'font-size': 13, fill: '#46536a' }, row.text));
      }
      root.append(hit, safeUrl(row.tier.url)
        ? svg('a', { href: row.tier.url, target: '_blank', rel: 'noopener' }, title)
        : title);
      bindTip(tip, hit, () => [
        el('p', null, shortName(row.tier)),
        [['Result', row.text], ['vs Stage 1 batched', row.tier.speedup_vs_stage1_batched], ['vs Vanilla', row.tier.speedup_vs_vanilla]]
          .filter(([, value]) => value && value !== '-')
          .map(([name, value]) => el('div', null, el('span', null, name), el('b', null, value))),
      ]);
    });
    replace(host, root);
  }

  function renderAccelCharts() {
    const { summary, comparison_tiers: tiers } = store.accel;
    const range = summary.viewrange_6gpu_eps_per_hour_range || [];
    drawBars('accel-throughput', 'accel-throughput-tip', 'Evaluation throughput in episodes per hour', tiers.map((tier) => {
      const isFull = tier.id === 'viewrange_engine_full';
      const workload = /parity36/.test(tier.time_15k_str) ? 'parity36' : (isFull ? 'Full Tier' : '');
      const published = !isNum(tier.eps_per_hour);
      const status = published ? 'published, static-camera qpos, over its own baseline' : (isEstimate(tier) ? 'estimated' : 'measured');
      let text = `${isEstimate(tier) ? '~' : ''}${fmt(tier.eps_per_hour, tier.eps_per_hour % 1 ? 2 : 0)}`;
      if (published) text = tier.speedup_vs_vanilla;
      else if (isFull && range.length === 2) text = range.map(fmtInt).join('-');
      return {
        tier,
        value: published ? null : tier.eps_per_hour,
        low: isFull ? range[0] : null,
        high: isFull ? range[1] : null,
        text,
        setting: [tierHardware(tier), workload, status].filter(Boolean).join(', '),
        accent: ACCENT_TIER.test(tier.id),
      };
    }));
    drawBars('accel-parity', 'accel-parity-tip', 'Wall time on parity36 in seconds', tiers
      .map((tier) => ({ tier, value: paritySeconds(tier) }))
      .filter((row) => isNum(row.value))
      .map(({ tier, value }) => {
        const speedup = /^\d+(?:\.\d+)?x/.exec(tier.speedup_vs_stage1_batched || '');
        return {
          tier,
          value,
          text: `${value.toLocaleString('en-US', { minimumFractionDigits: 1 })} s${speedup && ACCENT_TIER.test(tier.id) ? ` (${speedup[0]})` : ''}`,
          setting: [tierHardware(tier), 'measured'].join(', '),
          accent: ACCENT_TIER.test(tier.id),
        };
      }));
  }

  function renderAccelTable() {
    const { summary, comparison_tiers: tiers } = store.accel;
    const range = summary.viewrange_6gpu_eps_per_hour_range || [];
    const throughput = (tier) => {
      if (!isNum(tier.eps_per_hour)) return '–';
      if (tier.id === 'viewrange_engine_full' && range.length === 2) return `${range.map(fmtInt).join('-')} eps/h`;
      return `${isEstimate(tier) ? '~' : ''}${fmt(tier.eps_per_hour, tier.eps_per_hour % 1 ? 2 : 0)} eps/h${isEstimate(tier) ? ' (est.)' : ''}`;
    };
    const dash = (text) => (!text || text === '-' ? '–' : text);
    const titles = ['System', 'Configuration', 'Throughput', 'Wall time', 'vs Stage 1 batched', 'vs Vanilla RoboTwin 2.0'];
    const rows = tiers.map((tier) => el('tr', null,
      el('th', { scope: 'row' }, safeUrl(tier.url)
        ? el('a', { href: tier.url, target: '_blank', rel: 'noopener' }, tier.name)
        : tier.name),
      el('td', null, tier.config, el('small', null, tier.note)),
      el('td', { class: 'num' }, throughput(tier)),
      el('td', { class: 'num' }, tier.time_15k_str),
      el('td', { class: 'num' }, dash(tier.speedup_vs_stage1_batched)),
      el('td', { class: 'num' }, dash(tier.speedup_vs_vanilla))));
    replace($('accel-table'), el('div', { class: 'table-scroll', tabindex: '0', role: 'region', 'aria-label': 'Evaluation speed comparison' },
      el('table', { class: 'accel-table' },
        el('thead', null, el('tr', null, titles.map((t) => el('th', { scope: 'col' }, t)))),
        el('tbody', null, rows))));
  }

  function renderMicro() {
    replace($('accel-micro'), (store.accel.microbenchmarks || []).map((item) => {
      // Split "96.8% reduction in ..." into the figure and what it measures.
      const match = /^([\d.]+[%x](?:-[\d.]+[%x])?)\s*(.*)$/.exec(item.metric) || [null, item.metric, ''];
      return el('article', null,
        el('p', { class: 'figure' }, match[1], ' ', match[2] ? el('small', null, match[2]) : null),
        el('h4', null, item.label),
        el('p', null, item.detail));
    }));
  }

  function renderAcceleration() {
    const s = store.accel.summary;
    const speedup = `${s.speedup_vs_batched_baseline_parity36}x`;
    const perGpuSpeedup = s.speedup_vs_batched_baseline_parity36_per_gpu || 3.06;
    const hours = s.viewrange_full_15k_hours;
    const range = (s.viewrange_6gpu_eps_per_hour_range || []).map(fmtInt).join('-');
    const perGpuRange = (s.viewrange_per_gpu_eps_per_hour_range || [387, 425]).map(fmtInt).join('-');
    bindText({
      'accel.speedup': speedup,
      'accel.per_gpu': `~${perGpuRange}`,
      'accel.hours': `~${hours.toFixed(1)} h`,
      'accel.hours_short': `~${hours}h`,
    });
    const tiles = [
      [speedup, `faster than Stage 1 batched on parity36 (~${perGpuSpeedup}x per GPU)`],
      [[perGpuRange, el('small', null, ' eps/h')], 'per GPU on Full Tier ee episodes (scales across 1 to N GPUs)'],
      [`~${hours.toFixed(1)} h`, `for all 15,000 Full Tier episodes (6-GPU ref: ${range} eps/h)`],
      [[`~${Math.round(s.speedup_vs_vanilla_per_gpu_est)}x`, el('small', null, ' / GPU')], `over one Vanilla RoboTwin 2.0 worker (~${Math.round(s.speedup_vs_vanilla_total_est)}x on 6-GPU ref, est.)`],
    ];
    replace($('accel-kpis'), tiles.map(([value, text]) => el('div', null, el('dt', null, text), el('dd', null, value))));
    const base = tierById('stage1_batched');
    const engine = tierById('viewrange_engine_411');
    if (base && engine) {
      replace($('accel-parity-note'), `The parity36 benchmark used ${tierHardware(base)} for the baseline and ${tierHardware(engine)} for the ViewRange reference run (${speedup} total, ~${perGpuSpeedup}x per GPU). The ViewRange engine itself runs on 1 or any N GPUs.`);
    }
    renderAccelCharts();
    renderAccelTable();
    renderMicro();
  }

  /* ---------- Camera protocol explorer ---------- */

  function axisSpec(axis) {
    const raw = store.ranges && store.ranges.axes ? store.ranges.axes[axis] : null;
    if (!raw) return null;
    const bands = raw.bands || raw.bands_abs_deg || raw.bands_deg || {};
    return {
      axis,
      nominal: isNum(raw.nominal) ? raw.nominal : 0,
      deadband: isNum(raw.nominal_deadband) ? raw.nominal_deadband : null,
      signed: raw.signed === true,
      angles: raw.independent_axes || [],
      training: raw.training_range || raw.training_range_abs_deg || raw.training_range_deg,
      held: raw.held_out || raw.held_out_abs_deg || raw.held_out_deg,
      near: bands.near,
      middle: bands.middle,
      far: bands.far,
    };
  }

  const axisValue = (axis, v) => (axis === 'distance' ? `${v.toFixed(2)}×` : `${v}°`);

  function axisNumber(axis, v) {
    return axis === 'distance' ? v.toFixed(2) : String(v);
  }

  function subtract(pieces, cut) {
    if (!cut) return pieces;
    return pieces.flatMap(([a, b]) => {
      if (cut[1] <= a || cut[0] >= b) return [[a, b]];
      const out = [];
      if (cut[0] > a) out.push([a, cut[0]]);
      if (cut[1] < b) out.push([cut[1], b]);
      return out;
    });
  }

  const deadbandOf = (spec) => (spec.deadband === null ? null : [spec.nominal - spec.deadband, spec.nominal + spec.deadband]);
  const trainingPieces = (spec) => subtract(subtract([spec.training], spec.held), deadbandOf(spec));

  function segmentsOf(spec) {
    return [
      ...trainingPieces(spec).map((span) => ({ key: 'training_range', span })),
      { key: 'held_out', span: spec.held },
      { key: 'near', span: spec.near },
      { key: 'middle', span: spec.middle },
      { key: 'far', span: spec.far },
    ];
  }

  // Greedy label layout: move a label to the next row when it would touch its neighbor.
  function layoutRows(items, width, gap = 6) {
    const edges = [];
    return [...items].sort((a, b) => a.x - b.x).map((item) => {
      const half = (item.text.length * 7) / 2;
      const cx = clamp(item.x, half, width - half);
      let row = edges.findIndex((edge) => cx - half >= edge + gap);
      if (row < 0) { row = edges.length; }
      edges[row] = cx + half;
      return { ...item, cx, row };
    });
  }

  function drawBand(spec) {
    const host = $('axis-band');
    if (!host) return;
    const W = Math.max(280, Math.floor(host.clientWidth));
    const pad = 14;
    const isDistance = spec.axis === 'distance';
    const lo = isDistance ? spec.training[0] - 0.04 : 0;
    const hi = spec.far[1];
    const x = (v) => pad + ((v - lo) / (hi - lo)) * (W - 2 * pad);
    const segments = segmentsOf(spec);

    const widest = trainingPieces(spec).reduce((best, p) => (p[1] - p[0] > best[1] - best[0] ? p : best));
    const names = layoutRows([
      { x: x(spec.nominal), text: 'Normal', key: 'normal' },
      { x: (x(widest[0]) + x(widest[1])) / 2, text: 'Training Range', key: 'training_range' },
      ...segments.filter((s) => s.key !== 'training_range').map((s) => ({
        x: (x(s.span[0]) + x(s.span[1])) / 2,
        text: GROUPS.find((g) => g.key === s.key).label,
        key: s.key,
      })),
    ], W);
    const bounds = [...new Set([spec.nominal, ...segments.flatMap((s) => s.span)].map((v) => Number(v.toFixed(4))))];
    const ticks = layoutRows(bounds.map((v) => ({ x: x(v), text: axisValue(spec.axis, v) })), W);

    const nameRows = 1 + Math.max(...names.map((n) => n.row));
    const tickRows = 1 + Math.max(...ticks.map((t) => t.row));
    const top = nameRows * 19 + 10;
    const barH = 42;
    const bottom = top + barH;
    const H = bottom + 14 + tickRows * 18;
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${spec.axis} ranges by camera group. Exact spans are in the table below.` });

    root.append(svg('rect', { x: pad, y: top, width: W - 2 * pad, height: barH, fill: '#eef1f5' }));
    for (const s of segments) {
      const x0 = x(s.span[0]);
      const width = x(s.span[1]) - x0;
      if (s.key === 'held_out') {
        root.append(svg('rect', { x: x0 + 1, y: top + 1, width: Math.max(1, width - 2), height: barH - 2, fill: '#ffffff', stroke: GROUP_COLOR.training_range, 'stroke-width': 2, 'stroke-dasharray': '5 3' }));
      } else {
        root.append(svg('rect', { x: x0, y: top, width, height: barH, fill: GROUP_COLOR[s.key], stroke: '#ffffff', 'stroke-width': 1 }));
      }
    }
    const nx = x(spec.nominal);
    root.append(svg('line', { x1: nx, x2: nx, y1: top - 4, y2: bottom + 4, stroke: GROUP_COLOR.normal, 'stroke-width': 3 }));

    // Draw every leader line first, so label halos cover any line passing behind them.
    const nameY = (n) => top - 10 - n.row * 19;
    const tickY = (t) => bottom + 20 + t.row * 18;
    for (const n of names) {
      if (n.row > 0) root.append(svg('line', { x1: n.x, x2: n.x, y1: nameY(n) + 4, y2: top - 2, stroke: '#b9c3d1' }));
    }
    for (const t of ticks) {
      root.append(svg('line', { x1: t.x, x2: t.x, y1: bottom, y2: tickY(t) - 11, stroke: '#98a4b5' }));
    }
    const halo = { 'text-anchor': 'middle', stroke: '#ffffff', 'stroke-width': 4, 'paint-order': 'stroke' };
    for (const n of names) {
      root.append(svg('text', { ...halo, x: n.cx, y: nameY(n), 'font-size': 13, 'font-weight': 600, fill: '#16202e' }, n.text));
    }
    for (const t of ticks) {
      root.append(svg('text', { ...halo, x: t.cx, y: tickY(t), 'font-size': 12, fill: '#46536a' }, t.text));
    }
    replace(host, root);
  }

  function polyline(points, attrs) {
    return svg('path', { d: points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(''), fill: 'none', ...attrs });
  }

  function arcPoints(from, to, project) {
    return Array.from({ length: 25 }, (_, i) => project(from + ((to - from) * i) / 24));
  }

  const strokeFor = (key) => (key === 'held_out'
    ? { stroke: GROUP_COLOR.training_range, 'stroke-width': 2, 'stroke-dasharray': '3 3' }
    : { stroke: GROUP_COLOR[key], 'stroke-width': 7 });

  function drawSchematic(spec) {
    const host = $('axis-schematic');
    const cfg = store.ranges;
    if (!host || !cfg || !cfg.nominal_head_camera) return;
    const [px, py, pz] = cfg.nominal_head_camera.position;
    const rise = pz - cfg.table_surface_z;
    const run = Math.hypot(px, py);
    const dist = Math.hypot(rise, run);
    const base = Math.atan2(rise, run);
    const rad = (deg) => (deg * Math.PI) / 180;
    const label = (x, y, text, anchor = 'middle', fill = '#16202e') => svg('text', { x, y, 'text-anchor': anchor, 'font-size': 13, fill }, text);
    const root = svg('svg', { width: 320, height: 240, viewBox: '0 0 320 240', role: 'img' });
    const segments = segmentsOf(spec);

    if (spec.axis === 'azimuth') {
      root.setAttribute('aria-label', 'Top view: the camera orbits the tabletop pivot to both sides of its normal position.');
      const c = [160, 74];
      const project = (deg) => [c[0] + 112 * Math.sin(rad(deg)), c[1] + 112 * Math.cos(rad(deg))];
      root.append(svg('rect', { x: 92, y: 30, width: 136, height: 80, rx: 4, fill: '#eef1f5', stroke: '#b9c3d1' }));
      for (const s of segments) {
        for (const sign of [-1, 1]) {
          root.append(polyline(arcPoints(sign * s.span[0], sign * s.span[1], project), strokeFor(s.key)));
        }
      }
      const normal = project(0);
      root.append(
        svg('line', { x1: c[0], y1: c[1], x2: normal[0], y2: normal[1], stroke: '#7d899a', 'stroke-dasharray': '4 4' }),
        svg('circle', { cx: c[0], cy: c[1], r: 4, fill: '#16202e' }), label(c[0], c[1] - 11, 'Pivot'),
        svg('circle', { cx: normal[0], cy: normal[1], r: 7, fill: GROUP_COLOR.normal, stroke: '#ffffff', 'stroke-width': 2 }),
        label(normal[0], normal[1] + 24, 'Normal'), label(160, 18, 'Top view', 'middle', '#46536a'));
    } else if (spec.axis === 'rotation') {
      root.setAttribute('aria-label', 'The camera rotates about its own yaw, pitch and roll axes at the same time.');
      const c = [148, 138];
      const axes = [
        { end: [148, 38], name: 'yaw', at: [148, 28], anchor: 'middle', ring: [148, 66, 22, 8] },
        { end: [52, 178], name: 'pitch', at: [46, 198], anchor: 'middle', ring: [80, 166, 9, 20] },
        { end: [262, 178], name: 'roll', at: [270, 198], anchor: 'middle', ring: [228, 166, 9, 20] },
      ];
      for (const a of axes) {
        root.append(
          svg('line', { x1: c[0], y1: c[1], x2: a.end[0], y2: a.end[1], stroke: '#7d899a', 'stroke-width': 1.5 }),
          svg('ellipse', { cx: a.ring[0], cy: a.ring[1], rx: a.ring[2], ry: a.ring[3], fill: 'none', stroke: GROUP_COLOR.training_range, 'stroke-width': 3 }),
          label(a.at[0], a.at[1], a.name, a.anchor));
      }
      root.append(
        svg('rect', { x: c[0] - 24, y: c[1] - 16, width: 48, height: 32, rx: 5, fill: GROUP_COLOR.normal }),
        svg('circle', { cx: c[0], cy: c[1], r: 8, fill: '#ffffff' }),
        label(160, 230, `Each angle up to ${axisValue(spec.axis, spec.far[1])}`, 'middle', '#46536a'));
    } else {
      const isDistance = spec.axis === 'distance';
      root.setAttribute('aria-label', isDistance
        ? 'Side view: the camera moves along its line to the tabletop pivot.'
        : 'Side view: the camera orbits upward around the tabletop pivot.');
      const c = [222, 206];
      const scale = isDistance ? 178 / (spec.far[1] * rise) : 190 / dist;
      const at = (factor, deg) => [
        c[0] - factor * dist * scale * Math.cos(base + rad(deg)),
        c[1] - factor * dist * scale * Math.sin(base + rad(deg)),
      ];
      root.append(svg('rect', { x: 110, y: c[1], width: 190, height: 9, rx: 2, fill: '#dfe4ec' }));
      for (const s of segments) {
        const points = isDistance
          ? [at(s.span[0], 0), at(s.span[1], 0)]
          : arcPoints(s.span[0], s.span[1], (deg) => at(1, deg));
        root.append(polyline(points, strokeFor(s.key)));
      }
      const normal = at(1, 0);
      const lineEnd = isDistance ? at(spec.training[0], 0) : normal;
      root.append(
        svg('line', { x1: c[0], y1: c[1], x2: lineEnd[0], y2: lineEnd[1], stroke: '#7d899a', 'stroke-dasharray': '4 4' }),
        svg('circle', { cx: c[0], cy: c[1], r: 4, fill: '#16202e' }), label(c[0] + 10, c[1] - 8, 'Pivot', 'start'),
        svg('circle', { cx: normal[0], cy: normal[1], r: 7, fill: GROUP_COLOR.normal, stroke: '#ffffff', 'stroke-width': 2 }),
        label(normal[0] - 14, normal[1] + 5, 'Normal', 'end'), label(c[0], 232, 'Side view', 'middle', '#46536a'));
    }
    replace(host, root);
  }

  function axisDescription(spec) {
    if (spec.axis === 'distance') {
      const [a, b] = deadbandOf(spec) || [spec.nominal, spec.nominal];
      return `The camera moves along its line to the tabletop pivot. Values are multiples of the normal distance. Training skips a small gap around the normal distance, ${a.toFixed(2)}–${b.toFixed(2)}.`;
    }
    if (spec.axis === 'azimuth') return 'The camera orbits the tabletop pivot about the vertical axis. Values are magnitudes. The sign is random, with equal chance for each side.';
    if (spec.axis === 'elevation') return 'The camera orbits upward only, and the horizon stays level. Values are degrees above the normal elevation.';
    return `The camera turns in place about its own axes. All ${spec.angles.length} angles (${spec.angles.join(', ')}) change at the same time, each with its own magnitude and random sign.`;
  }

  function renderSpans(spec) {
    const n = (v) => axisNumber(spec.axis, v);
    const unit = spec.axis === 'distance' ? '×' : '°';
    const closed = (s) => `[${n(s[0])}, ${n(s[1])}]`;
    const open = (s) => `(${n(s[0])}, ${n(s[1])}]`;
    const dead = deadbandOf(spec);
    const prefix = spec.signed ? '±' : (spec.axis === 'elevation' ? '+' : '');
    const rows = [
      ['normal', spec.axis === 'rotation' ? '(0, 0, 0)' : n(spec.nominal), 'Unperturbed head camera'],
      ['training_range', `${prefix}${closed(spec.training)} without ${closed(spec.held)}${dead ? ` and ${closed(dead)}` : ''}`, 'Allowed in training'],
      ['held_out', `${prefix}${closed(spec.held)}`, 'Inside the range, never trained on'],
      ['near', `${prefix}${open(spec.near)}`, 'New, just beyond training'],
      ['middle', `${prefix}${open(spec.middle)}`, 'New, further out'],
      ['far', `${prefix}${open(spec.far)}`, 'New, furthest from training'],
    ];
    const body = rows.map(([key, span, role]) => {
      const swatch = el('span', { class: `swatch${key === 'held_out' ? ' held' : ''}`, style: { background: GROUP_COLOR[key] } });
      const name = GROUPS.find((g) => g.key === key).label;
      return el('tr', null,
        el('th', { scope: 'row' }, swatch, name),
        el('td', { style: { fontVariantNumeric: 'tabular-nums' } }, span),
        el('td', null, role));
    });
    replace($('axis-spans'), simpleTable(['Camera group', `Span (${unit})`, 'Role'], body));
  }

  function simpleTable(titles, bodyRows) {
    const heads = titles.map((title) => el('th', { scope: 'col' }, title));
    return el('table', null,
      el('thead', null, el('tr', null, heads)),
      el('tbody', null, bodyRows));
  }

  function renderAxis() {
    const spec = axisSpec(state.axis);
    if (!spec || !spec.training || !spec.held || !spec.near || !spec.middle || !spec.far) return;
    const text = axisDescription(spec);
    replace($('axis-desc'), text);
    drawBand(spec);
    drawSchematic(spec);
    renderSpans(spec);
  }

  const looseNumber = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

  function renderGeometry() {
    const cfg = store.ranges;
    const cam = cfg.nominal_head_camera || {};
    const official = cfg.official_robotwin_plus_camera_viewpoints || {};
    const spec = Object.fromEntries(AXES.map((a) => [a.key, axisSpec(a.key)]));
    const z = cfg.table_surface_z;
    const biases = Object.entries(cfg.task_table_z_bias || {});
    const vector = (v) => (Array.isArray(v) ? `[${v.join(', ')}]` : '–');
    const distanceRange = official.distance ? official.distance.range : null;
    const rotationRange = official.rotation ? official.rotation.range_deg : null;
    const maxOf = (axis) => (spec[axis] && spec[axis].far ? spec[axis].far[1] : null);

    const facts = [
      ['Robot', el('code', null, cfg.embodiment)],
      ['Tabletop pivot', `z = ${z} m`],
      ...biases.map(([task, bias]) => [el('code', null, task), `${signed(bias, 1)} m, pivot z = ${(z + bias).toFixed(2)} m`]),
      ['Camera position', `${vector(cam.position)} m`],
      ['Viewing direction', vector(cam.forward)],
      ['Image and vertical FOV', `${cam.width} × ${cam.height}, ${cam.fovy_deg}°`],
      ['Minimum safe camera height', `${cfg.min_safe_camera_z} m`],
      ['Camera mount', el('code', null, `hide_camera_mount: ${cfg.hide_camera_mount}`)],
    ];
    replace($('geometry-spec'), facts.map(([name, value]) => el('div', null, el('dt', null, name), el('dd', null, value))));

    const visible = (hidden) => (hidden ? 'Hidden' : 'Visible');
    const orbitOn = official.orbit ? official.orbit.enabled : false;
    const rows = [
      ['Camera mount', visible(official.hide_camera_mount), visible(cfg.hide_camera_mount)],
      ['Distance pivot', `z = ${official.legacy_pivot_z} m, below the tabletop`, `z = ${z} m, on the tabletop`],
      ['Distance factor', distanceRange ? `[${distanceRange.map(looseNumber).join(', ')}]` : '–',
        `[${spec.distance.training.map((v) => v.toFixed(2)).join(', ')}] in training, up to ${maxOf('distance').toFixed(2)} in evaluation`],
      ['Orbit around the table', orbitOn ? 'Enabled' : 'Disabled', `Azimuth to ±${maxOf('azimuth')}°, elevation to +${maxOf('elevation')}°`],
      ['Camera rotation', rotationRange ? `[${rotationRange.join(', ')}]°, ${official.rotation.frame} axes` : '–',
        `Up to ±${maxOf('rotation')}° on each local axis`],
      ['Train and test split', 'One distribution', `${GROUPS.length} groups, with held-out and new cameras`],
    ];
    const body = rows.map(([name, a, b]) => el('tr', null,
      el('th', { scope: 'row' }, name),
      el('td', null, a),
      el('td', null, b)));
    replace($('official-compare'), simpleTable(['Property', 'Official RoboTwin 2.0-Plus', 'ViewRange'], body));

    const values = {
      'axes.count': String(Object.keys(cfg.axes || {}).length),
      'official.pivot': `z = ${official.legacy_pivot_z} m`,
      'vr.distance': `${maxOf('distance').toFixed(2)}×`,
      'vr.azimuth': `±${maxOf('azimuth')}°`,
      'vr.elevation': `+${maxOf('elevation')}°`,
      'vr.rotation': `±${maxOf('rotation')}°`,
      'vr.pivot': `z = ${z} m`,
      'camera.resolution': `${cam.width} × ${cam.height}`,
    };
    if (distanceRange) values['official.distance'] = `[${distanceRange.map(looseNumber).join(', ')}]`;
    if (rotationRange) values['official.rotation'] = `${rotationRange[1]}°`;
    bindText(values);
  }

  /* ---------- Page controls ---------- */

  function initTabs(list, onSelect) {
    if (!list) return;
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const select = (tab, focus) => {
      tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute('aria-selected', on ? 'true' : 'false');
        t.tabIndex = on ? 0 : -1;
      });
      if (focus) tab.focus();
      onSelect(tab.dataset.value, tab, tabs);
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => select(tab, false));
      tab.addEventListener('keydown', (event) => {
        const last = tabs.length - 1;
        const target = {
          ArrowRight: i === last ? 0 : i + 1,
          ArrowLeft: i === 0 ? last : i - 1,
          Home: 0,
          End: last,
        }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        select(tabs[target], true);
      });
    });
  }

  function initLeaderboardControls() {
    initTabs($('lb-tabs'), (value, tab) => {
      state.tab = value;
      const panel = $('lb-panel');
      if (panel) panel.setAttribute('aria-labelledby', tab.id);
      syncToolbar();
      renderLeaderboard();
    });
    const track = $('lb-track');
    if (track) track.addEventListener('change', () => { state.track = track.value; renderLeaderboard(); });
    const category = $('lb-category');
    if (category) category.addEventListener('change', () => { state.category[state.tab] = category.value; renderLeaderboard(); });
    const search = $('lb-search');
    if (search) search.addEventListener('input', () => { state.query = search.value; renderLeaderboard(); });
    const ci = $('lb-ci');
    if (ci) ci.addEventListener('change', () => { state.showCI = ci.checked; renderLeaderboard(); });

    // Browsers may restore form values after a reload.
    if (track) state.track = track.value;
    if (search) state.query = search.value;
    if (ci) state.showCI = ci.checked;
  }

  function initNav() {
    const toggle = $('nav-toggle');
    const menu = $('nav-menu');
    const links = [...document.querySelectorAll('.nav-links a')];
    if (toggle && menu) {
      const setOpen = (open) => {
        menu.classList.toggle('open', open);
        toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      };
      toggle.addEventListener('click', () => setOpen(!menu.classList.contains('open')));
      links.forEach((link) => link.addEventListener('click', () => setOpen(false)));
      document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && menu.classList.contains('open')) { setOpen(false); toggle.focus(); }
      });
    }
    if (typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        const link = links.find((a) => a.getAttribute('href') === `#${entry.target.id}`);
        if (!link) return;
        if (entry.isIntersecting) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
      });
    }, { rootMargin: '-35% 0px -64% 0px' });
    document.querySelectorAll('main > section[id]').forEach((section) => observer.observe(section));
  }

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const area = el('textarea', { style: { position: 'fixed', top: '0', opacity: '0' } });
    area.value = text;
    document.body.append(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    if (!ok) throw new Error('copy failed');
  }

  function initCode() {
    document.querySelectorAll('.code').forEach((block) => {
      const code = block.querySelector('code');
      if (!code) return;
      const button = el('button', { type: 'button', class: 'copy', 'aria-live': 'polite' }, 'Copy');
      let timer = 0;
      button.addEventListener('click', async () => {
        let message = 'Copied';
        try {
          await copyText(code.textContent || '');
        } catch (error) {
          message = 'Copy failed';
        }
        button.textContent = message;
        window.clearTimeout(timer);
        timer = window.setTimeout(() => { button.textContent = 'Copy'; }, 1800);
      });
      block.append(button);
    });
    document.querySelectorAll('[role="tablist"][data-panels]').forEach((list) => {
      initTabs(list, (value, _tab, tabs) => {
        tabs.forEach((t) => {
          const panel = $(t.dataset.value);
          if (panel) panel.hidden = t.dataset.value !== value;
        });
      });
    });
  }

  function initLightbox() {
    const dialog = $('lightbox');
    const img = $('lightbox-img');
    const stage = $('lightbox-stage');
    const title = $('lightbox-title');
    const readout = $('lightbox-scale');
    if (!dialog || !img || !stage || typeof dialog.showModal !== 'function') {
      // Without <dialog> support, open the image file itself.
      document.querySelectorAll('.shot-btn').forEach((button) => {
        button.addEventListener('click', () => window.open(button.dataset.full, '_blank', 'noopener'));
      });
      return;
    }
    let zoom = 1;
    const apply = () => {
      if (!img.naturalWidth || !img.naturalHeight) return;
      const fit = Math.min((stage.clientWidth - 24) / img.naturalWidth, (stage.clientHeight - 24) / img.naturalHeight);
      img.style.width = `${Math.max(1, img.naturalWidth * fit * zoom)}px`;
      img.style.cursor = zoom > 1 ? 'zoom-out' : 'zoom-in';
      if (readout) readout.textContent = `${Math.round(zoom * 100)}%`;
    };
    const setZoom = (value) => { zoom = clamp(value, 1, 5); apply(); };

    document.querySelectorAll('.shot-btn').forEach((button) => {
      button.addEventListener('click', () => {
        const thumb = button.querySelector('img');
        zoom = 1;
        img.alt = thumb ? thumb.alt : '';
        if (title) title.textContent = button.dataset.title || '';
        img.src = button.dataset.full || '';
        dialog.showModal();
        apply();
      });
    });
    img.addEventListener('load', apply);
    img.addEventListener('click', () => setZoom(zoom > 1 ? 1 : 2.5));
    window.addEventListener('resize', () => { if (dialog.open) apply(); });
    const zoomIn = $('lightbox-in');
    const zoomOut = $('lightbox-out');
    const close = $('lightbox-close');
    if (zoomIn) zoomIn.addEventListener('click', () => setZoom(zoom + 0.5));
    if (zoomOut) zoomOut.addEventListener('click', () => setZoom(zoom - 0.5));
    if (close) close.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
  }

  /* ---------- Startup ---------- */

  async function startLeaderboard() {
    try {
      const board = await loadJSON(LEADERBOARD_URL);
      store.full = normalizeModels(board.full_tier && board.full_tier.models);
      store.compact = normalizeModels(board.compact_tier && board.compact_tier.models);
      store.bases = buildBases(board, store.full);
      store.board = board;
      bindBoard();
      syncToolbar();
      renderLeaderboard();
      onWidthChange($('lb-content'), drawAxisChart);
      renderCurveButtons();
      renderCurves();
      onWidthChange($('curve-panels'), renderCurves);
    } catch (error) {
      console.error('leaderboard.json', error);
      replace($('lb-content'), loadErrorNotice('leaderboard.json', error));
      replace($('curve-panels'), el('p', { class: 'loading' }, 'The chart appears once the leaderboard data loads.'));
    }
  }

  async function startAcceleration() {
    try {
      store.accel = await loadJSON(ACCEL_URL);
      renderAcceleration();
      onWidthChange($('accel-throughput'), renderAccelCharts);
    } catch (error) {
      console.error('acceleration.json', error);
      replace($('accel-throughput'), loadErrorNotice('acceleration.json', error));
    }
  }

  async function startProtocol() {
    try {
      store.ranges = await loadJSON(RANGES_URL);
      renderGeometry();
      renderAxis();
      onWidthChange($('axis-band'), renderAxis);
    } catch (error) {
      console.error('camera_ranges.json', error);
      replace($('axis-band'), loadErrorNotice('camera_ranges.json', error));
    }
  }

  function start() {
    initNav();
    initCode();
    initLightbox();
    initLeaderboardControls();
    initTabs($('axis-tabs'), (value, tab) => {
      state.axis = value;
      const panel = $('axis-panel');
      if (panel) panel.setAttribute('aria-labelledby', tab.id);
      renderAxis();
    });
    startAcceleration();
    startLeaderboard();
    startProtocol();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
