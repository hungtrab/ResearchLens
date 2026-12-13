'use strict';
// Draws the citation graph as SVG. The server sends each paper with its position (a spring layout), its PageRank
// and its Louvain community, and each citation as a pair of paper ids.

const COLORS = ['#3b6ea8', '#c8553d', '#4f9d69', '#8c5fa8', '#d19a2a', '#2f9c9c', '#b0487a', '#6b7f2a'];

function drawGraph(svg, graph, focusId, onClick) {
  const width = 1000, height = 520, pad = 40;
  const xs = graph.nodes.map(n => n.x), ys = graph.nodes.map(n => n.y);
  const scale = (v, lo, hi, size) => pad + (hi > lo ? (v - lo) / (hi - lo) : 0.5) * (size - 2 * pad);
  const maxRank = Math.max(...graph.nodes.map(n => n.pagerank), 1e-12);
  const nodes = {};
  graph.nodes.forEach(n => {
    nodes[n.id] = { ...n,
      cx: scale(n.x, Math.min(...xs), Math.max(...xs), width),
      cy: scale(n.y, Math.min(...ys), Math.max(...ys), height),
      r: 3 + 13 * Math.sqrt(n.pagerank / maxRank) };
  });

  // The eight communities with the most papers in view get a color; the others are gray.
  const sizes = {};
  graph.nodes.forEach(n => { sizes[n.community] = (sizes[n.community] || 0) + 1; });
  const ranked = Object.keys(sizes).sort((a, b) => sizes[b] - sizes[a]).slice(0, COLORS.length);
  const color = community => COLORS[ranked.indexOf(String(community))] || '#9aa5ab';

  const edges = graph.edges.map(e => {
    const a = nodes[e.source], b = nodes[e.target];
    const d = Math.hypot(b.cx - a.cx, b.cy - a.cy) || 1;
    const end = 1 - (b.r + 2) / d;  // stop the line at the edge of the cited paper's circle
    return `<line x1="${a.cx}" y1="${a.cy}" x2="${a.cx + (b.cx - a.cx) * end}" y2="${a.cy + (b.cy - a.cy) * end}"/>`;
  }).join('');

  const circles = Object.values(nodes).map(n => `
    <circle class="node${n.id === focusId ? ' focus' : ''}" data-id="${esc(n.id)}" cx="${n.cx}" cy="${n.cy}" r="${n.r}"
      fill="${color(n.community)}"><title>${esc(n.title)} (${n.year || ''})</title></circle>`).join('');

  // Name the three papers with the highest PageRank and the paper in focus. Labels go last so no circle covers them.
  const named = Object.values(nodes).sort((a, b) => b.pagerank - a.pagerank).slice(0, 3);
  if (focusId && !named.includes(nodes[focusId])) named.push(nodes[focusId]);
  const labels = named.map(n => {
    const left = n.cx > width / 2;  // a label on the right half reads leftwards, so it stays inside the picture
    return `<text x="${left ? n.cx - n.r - 3 : n.cx + n.r + 3}" y="${n.cy + 4}" text-anchor="${left ? 'end' : 'start'}">`
      + `${esc(short(n.title, 40))}</text>`;
  }).join('');

  svg.innerHTML = `
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z"/></marker></defs>
    <g class="edges">${edges}</g>${circles}${labels}`;
  svg.querySelectorAll('.node').forEach(g => {
    g.onclick = () => onClick(nodes[g.dataset.id]);
  });
}

// Draws the citation map of a recommendation list: saved papers, numbered suggestions and the papers that cite a saved
// paper together with a suggestion. Papers with a citation link in the map sit in a spring layout; the others wait in
// a row at the bottom, since only their text brought them into the list.
function drawLibraryGraph(svg, graph, onClick) {
  const width = 1000, height = 400, pad = 46, rowY = height - 26;
  const linked = graph.nodes.filter(n => n.linked), loose = graph.nodes.filter(n => !n.linked);
  const top = loose.length ? rowY - 54 : height - pad;
  const xs = linked.map(n => n.x), ys = linked.map(n => n.y);
  const scale = (v, lo, hi, from, to) => from + (hi > lo ? (v - lo) / (hi - lo) : 0.5) * (to - from);
  const radius = { saved: 11, suggestion: 11, linking: 5 };
  const nodes = {};
  linked.forEach(n => {
    nodes[n.id] = { ...n, r: radius[n.role],
      cx: scale(n.x, Math.min(...xs), Math.max(...xs), pad + 120, width - pad - 120),
      cy: scale(n.y, Math.min(...ys), Math.max(...ys), pad, top) };
  });
  const step = Math.min(70, (width - 2 * pad - 230) / Math.max(loose.length, 1));
  loose.forEach((n, i) => { nodes[n.id] = { ...n, r: radius[n.role], cx: pad + 230 + i * step, cy: rowY }; });

  const edges = graph.edges.map(e => {
    const a = nodes[e.source], b = nodes[e.target];
    const d = Math.hypot(b.cx - a.cx, b.cy - a.cy) || 1;
    const end = 1 - (b.r + 2) / d;
    return `<line x1="${a.cx}" y1="${a.cy}" x2="${a.cx + (b.cx - a.cx) * end}" y2="${a.cy + (b.cy - a.cy) * end}"/>`;
  }).join('');
  const what = { saved: 'Saved paper', suggestion: 'Suggestion', linking: 'Cites a saved paper and a suggestion' };
  const circles = Object.values(nodes).map(n => `
    <g class="map-node ${n.role}" data-id="${esc(n.id)}" tabindex="0" role="link" aria-label="${esc(n.title)}">
      <circle cx="${n.cx}" cy="${n.cy}" r="${n.r}"><title>${n.rank ? n.rank + '. ' : ''}${esc(n.title)} (${n.year || ''})
${what[n.role]}</title></circle>
      ${n.rank ? `<text class="rank" x="${n.cx}" y="${n.cy + 4}" text-anchor="middle">${n.rank}</text>` : ''}
    </g>`).join('');
  // Name the saved papers above their circles, kept inside the picture. Circles go on top, so a label never hides a
  // numbered suggestion.
  const labels = Object.values(nodes).filter(n => n.role === 'saved' && n.linked).map(n =>
    `<text class="label" x="${Math.min(Math.max(n.cx, pad + 95), width - pad - 95)}" y="${n.cy - n.r - 6}"
      text-anchor="middle">${esc(short(n.title, 30))}</text>`).join('');
  const row = loose.length
    ? `<line class="divider" x1="${pad}" y1="${rowY - 30}" x2="${width - pad}" y2="${rowY - 30}"/>
       <text class="row-label" x="${pad}" y="${rowY + 4}">No citation link here, found by text:</text>` : '';

  svg.innerHTML = `
    <defs><marker id="map-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z"/></marker></defs>
    ${row}<g class="edges">${edges}</g>${labels}${circles}`;
  svg.querySelectorAll('.map-node').forEach(g => {
    const open = () => onClick(nodes[g.dataset.id]);
    g.onclick = open;
    g.onkeydown = event => { if (event.key === 'Enter') open(); };
  });
}
