// Graph analysis of e-commerce navigation logs (browser port of main.py).
(function (root) {
  function parseCSV(text) {
    const lines = text.replace(/\r/g, '').split('\n').map(l => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error('The file is empty.');
    const head = lines[0].split(',').map(h => h.trim().toLowerCase());
    const col = name => head.indexOf(name);
    const iu = col('userid'), ic = col('currentpage'), inx = col('nextpage'), it = col('timestamp');
    if (ic < 0 || inx < 0) throw new Error('The CSV needs CurrentPage and NextPage columns.');
    const rows = [];
    lines.slice(1).forEach((line, i) => {
      const c = line.split(',').map(x => x.trim());
      if (!c[ic] || !c[inx]) return;
      rows.push({ user: iu >= 0 ? c[iu] : 'all', from: c[ic], to: c[inx], time: it >= 0 ? c[it] : String(i).padStart(8, '0'), order: i });
    });
    if (!rows.length) throw new Error('No rows with both a current and a next page.');
    return rows;
  }

  function build(rows) {
    const nodes = new Set(), edges = new Map(), out = new Map();
    for (const r of rows) {
      nodes.add(r.from); nodes.add(r.to);
      const k = r.from + '\u2192' + r.to;
      edges.set(k, (edges.get(k) || 0) + 1);
      out.set(r.from, (out.get(r.from) || 0) + 1);
    }
    const list = [...edges].map(([k, n]) => {
      const [from, to] = k.split('\u2192');
      return { from, to, count: n, p: n / out.get(from) };
    }).sort((a, b) => b.count - a.count);
    return { nodes: [...nodes], edges: list, out };
  }

  function journeys(rows) {
    const byUser = new Map();
    for (const r of rows) { if (!byUser.has(r.user)) byUser.set(r.user, []); byUser.get(r.user).push(r); }
    const paths = [];
    for (const [user, rs] of byUser) {
      rs.sort((a, b) => a.time < b.time ? -1 : a.time > b.time ? 1 : a.order - b.order);
      const pages = [rs[0].from];
      for (const r of rs) { if (pages[pages.length - 1] !== r.from) pages.push(r.from); pages.push(r.to); }
      paths.push({ user, pages });
    }
    return paths;
  }

  function neighbours(g) {
    const adj = new Map(g.nodes.map(n => [n, []]));
    for (const e of g.edges) adj.get(e.from).push(e);
    return adj;
  }

  function shortest(g, a, b) {
    if (a === b) return [a];
    const adj = neighbours(g), prev = new Map([[a, null]]), q = [a];
    while (q.length) {
      const u = q.shift();
      for (const e of adj.get(u) || []) if (!prev.has(e.to)) {
        prev.set(e.to, u);
        if (e.to === b) { const p = [b]; let x = u; while (x !== null) { p.unshift(x); x = prev.get(x); } return p; }
        q.push(e.to);
      }
    }
    return null;
  }

  // Most likely route: Dijkstra on -log(probability), so the product of step probabilities is largest.
  function likeliest(g, a, b) {
    if (a === b) return { path: [a], p: 1 };
    const adj = neighbours(g), dist = new Map([[a, 0]]), prev = new Map(), done = new Set();
    while (true) {
      let u = null, best = Infinity;
      for (const [n, d] of dist) if (!done.has(n) && d < best) { best = d; u = n; }
      if (u === null) return null;
      if (u === b) break;
      done.add(u);
      for (const e of adj.get(u) || []) {
        const nd = best - Math.log(e.p);
        if (nd < (dist.has(e.to) ? dist.get(e.to) : Infinity)) { dist.set(e.to, nd); prev.set(e.to, u); }
      }
    }
    const path = [b]; let x = b; while (prev.has(x)) { x = prev.get(x); path.unshift(x); }
    return { path, p: Math.exp(-dist.get(b)) };
  }

  function summary(rows, g, paths, goal) {
    const converted = paths.filter(j => j.pages.includes(goal)).length;
    const exits = new Map();
    for (const j of paths) if (!j.pages.includes(goal)) { const last = j.pages[j.pages.length - 1]; exits.set(last, (exits.get(last) || 0) + 1); }
    const avg = paths.reduce((s, j) => s + j.pages.length, 0) / (paths.length || 1);
    const common = new Map();
    for (const j of paths) { const k = j.pages.join(' \u203a '); common.set(k, (common.get(k) || 0) + 1); }
    return {
      sessions: paths.length, transitions: rows.length, pages: g.nodes.length, converted,
      rate: paths.length ? converted / paths.length : 0, avgLength: avg,
      exits: [...exits].sort((a, b) => b[1] - a[1]),
      common: [...common].sort((a, b) => b[1] - a[1])
    };
  }

  const api = { parseCSV, build, journeys, shortest, likeliest, summary };
  if (typeof module !== 'undefined') module.exports = api; else root.PathGraph = api;
})(this);
