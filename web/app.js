(function () {
  const G = window.PathGraph;
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const pct = x => (x * 100).toFixed(x < 0.1 ? 1 : 0) + '%';
  let state = null;

  function pickStart(g) {
    if (g.nodes.includes('Home')) return 'Home';
    const incoming = new Set(g.edges.map(e => e.to));
    return g.nodes.find(n => !incoming.has(n)) || g.nodes[0];
  }
  function pickGoal(g) {
    const named = g.nodes.find(n => /checkout|purchase|order|thank/i.test(n));
    if (named) return named;
    const ind = new Map(); g.edges.forEach(e => ind.set(e.to, (ind.get(e.to) || 0) + e.count));
    return [...ind].sort((a, b) => b[1] - a[1])[0][0];
  }

  function layout(g, start) {
    // Longest-path layering on the graph with its loops broken, so a typical journey reads left to right.
    // Keep the busiest steps pointing forward: add edges heaviest first, skipping any that would close a loop.
    const out = new Map(g.nodes.map(n => [n, []]));
    const reach = (u, t, seen = new Set()) => u === t || (!seen.has(u) && (seen.add(u), out.get(u).some(v => reach(v, t, seen))));
    [...g.edges].sort((x, y) => y.count - x.count).forEach(e => { if (e.to !== start && !reach(e.to, e.from)) out.get(e.from).push(e.to); });
    const back = new Set();
    const depth = new Map(g.nodes.map(n => [n, 0])), order = [], done = new Set();
    const topo = u => { done.add(u); for (const v of out.get(u)) if (!back.has(u + '\u2192' + v) && !done.has(v)) topo(v); order.push(u); };
    g.nodes.forEach(n => { if (!done.has(n)) topo(n); });
    order.reverse().forEach(u => { for (const v of out.get(u)) if (!back.has(u + '\u2192' + v)) depth.set(v, Math.max(depth.get(v), depth.get(u) + 1)); });
    const cols = new Map(); g.nodes.forEach(n => { const d = depth.get(n); if (!cols.has(d)) cols.set(d, []); cols.get(d).push(n); });
    const W = 760, H = 460, keys = [...cols.keys()].sort((a, b) => a - b), nc = keys.length, pos = new Map();
    keys.forEach((d, ci) => {
      const list = cols.get(d), x = nc === 1 ? W / 2 : 60 + ci * (W - 120) / (nc - 1);
      const shift = list.length === 1 && ci > 0 && ci < nc - 1 ? (ci % 2 ? -1 : 1) * 95 : 0;
      list.forEach((n, i) => pos.set(n, { x, y: (H - 40) * (i + 1) / (list.length + 1) + 20 + shift, depth: d }));
    });
    return pos;
  }

  function drawGraph(highlight) {
    const { g, pos, goal, start } = state, svg = $('graph');
    const maxC = Math.max(...g.edges.map(e => e.count));
    const on = new Set();
    if (highlight) for (let i = 0; i < highlight.length - 1; i++) on.add(highlight[i] + '\u2192' + highlight[i + 1]);
    const mk = (id, cls) => `<marker id="${id}" class="${cls}" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0,1L10,5L0,9z"/></marker>`;
    let s = `<defs>${mk('ah', 'ah')}${mk('ahh', 'ah hot')}</defs>`;
    const pairs = new Set(g.edges.map(e => e.from + '\u2192' + e.to));
    for (const e of g.edges) {
      const a = pos.get(e.from), b = pos.get(e.to), k = e.from + '\u2192' + e.to;
      const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1;
      const r = 30, ax = a.x + dx / len * r, ay = a.y + dy / len * r, bx = b.x - dx / len * (r + 4), by = b.y - dy / len * (r + 4);
      const back = b.depth <= a.depth, twin = pairs.has(e.to + '\u2192' + e.from);
      const bend = back ? 90 : twin ? 22 : (Math.abs(dy) < 4 && Math.abs(dx) > 200 ? 40 : 0);
      const mx = (ax + bx) / 2 - dy / len * bend, my = (ay + by) / 2 + dx / len * bend;
      const w = 1.2 + 4.5 * e.count / maxC, hot = on.has(k);
      s += `<g class="edge${hot ? ' hot' : ''}${highlight && !hot ? ' dim' : ''}"><path d="M${ax},${ay} Q${mx},${my} ${bx},${by}" stroke-width="${w}" marker-end="url(#${hot ? 'ahh' : 'ah'})"><title>${esc(e.from)} to ${esc(e.to)}: ${e.count} times (${pct(e.p)} of exits from ${esc(e.from)})</title></path>`;
      const lx = (ax + 2 * mx + bx) / 4, ly = (ay + 2 * my + by) / 4;
      s += `<text x="${lx}" y="${ly - 4}" class="elabel">${e.count}</text></g>`;
    }
    for (const n of g.nodes) {
      const p = pos.get(n), cls = n === goal ? 'goal' : n === start ? 'start' : '';
      const inPath = highlight && highlight.includes(n);
      s += `<g class="node ${cls}${highlight && !inPath ? ' dim' : ''}"><circle cx="${p.x}" cy="${p.y}" r="30"/><text x="${p.x}" y="${p.y + 4}">${esc(n.length > 11 ? n.slice(0, 10) + '\u2026' : n)}</text><title>${esc(n)}</title></g>`;
    }
    svg.innerHTML = s;
  }

  function stat(label, value, sub) { return `<div class="card stat"><div class="muted small">${label}</div><div class="num">${value}</div>${sub ? `<div class="muted small">${sub}</div>` : ''}</div>`; }

  function routes() {
    const a = $('from').value, b = $('to').value, { g } = state;
    const sp = G.shortest(g, a, b), lk = G.likeliest(g, a, b);
    if (!sp) { $('routes').innerHTML = `<p class="muted">No shopper went from ${esc(a)} to ${esc(b)} in this data.</p>`; drawGraph(null); return; }
    const chain = p => p.map(x => `<span class="pill">${esc(x)}</span>`).join('<span class="arrow">\u203a</span>');
    $('routes').innerHTML =
      `<div class="route"><div class="muted small">Fewest steps · ${sp.length - 1} step${sp.length === 2 ? '' : 's'}</div><div class="chain">${chain(sp)}</div></div>` +
      `<div class="route best"><div class="muted small">Most likely route · ${pct(lk.p)} of shoppers on ${esc(a)} follow it</div><div class="chain">${chain(lk.path)}</div></div>`;
    drawGraph(lk.path);
  }

  function render(rows, label) {
    const g = G.build(rows), paths = G.journeys(rows), start = pickStart(g), goal = pickGoal(g);
    const sum = G.summary(rows, g, paths, goal);
    state = { g, pos: layout(g, start), start, goal };
    $('stats').innerHTML =
      stat('Shoppers', sum.sessions, label) +
      stat('Page visits recorded', sum.transitions, `${sum.pages} distinct pages`) +
      stat(`Reached ${esc(goal)}`, pct(sum.rate), `${sum.converted} of ${sum.sessions} shoppers`) +
      stat('Average journey', sum.avgLength.toFixed(1) + ' pages', 'including the first page');
    $('edges').innerHTML = '<tr><th>From</th><th>To</th><th>Times</th><th>Share of exits</th></tr>' +
      g.edges.slice(0, 8).map(e => `<tr><td>${esc(e.from)}</td><td>${esc(e.to)}</td><td>${e.count}</td><td><div class="bar"><span style="width:${(e.p * 100).toFixed(0)}%"></span></div>${pct(e.p)}</td></tr>`).join('');
    $('journeys').innerHTML = sum.common.slice(0, 6).map(([k, n]) =>
      `<div class="journey"><span class="count">${n}\u00d7</span><span>${k.split(' \u203a ').map(esc).join(' <span class="arrow">\u203a</span> ')}</span></div>`).join('');
    $('dropoff').innerHTML = sum.exits.length
      ? sum.exits.map(([p, n]) => `<div class="row between drop"><span>${esc(p)}</span><span class="muted">${n} shopper${n === 1 ? '' : 's'} left here</span></div>`).join('') +
        `<p class="muted small">Shoppers whose last recorded page was not ${esc(goal)}.</p>`
      : `<p class="muted">Every shopper in this data reached ${esc(goal)}.</p>`;
    const opts = g.nodes.slice().sort().map(n => `<option>${esc(n)}</option>`).join('');
    $('from').innerHTML = opts; $('to').innerHTML = opts;
    $('from').value = start; $('to').value = goal;
    routes();
  }

  function load(text, label) {
    try { render(G.parseCSV(text), label); }
    catch (err) { $('stats').innerHTML = `<div class="card error">${esc(err.message)}</div>`; }
  }

  $('from').addEventListener('change', routes);
  $('to').addEventListener('change', routes);
  $('loadSample').addEventListener('click', () => load(window.SAMPLE_CSV, 'Sample store data'));
  $('file').addEventListener('change', e => {
    const f = e.target.files[0]; if (!f) return;
    f.text().then(t => load(t, f.name));
  });
  load(window.SAMPLE_CSV, 'Sample store data');
})();
