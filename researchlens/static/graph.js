'use strict';
// Draws the citation graph and the citation map of the recommendations page as SVG.

// The citation graph: the server sends each paper with its position (a spring layout), its PageRank and its Louvain
// community, and each citation as a pair of paper ids. Size shows PageRank and color the community.
const COLORS = ['#3b6ea8', '#c8553d', '#4f9d69', '#8c5fa8', '#d19a2a', '#2f9c9c', '#b0487a', '#6b7f2a'];

function drawGraph(svg, graph, focusIds, onClick) {
  const width = 1000, height = 560, pad = 40;
  const focus = new Set(focusIds);
  const xs = graph.nodes.map(n => n.x), ys = graph.nodes.map(n => n.y);
  const scale = (v, lo, hi, size) => pad + (hi > lo ? (v - lo) / (hi - lo) : 0.5) * (size - 2 * pad);
  const maxRank = Math.max(...graph.nodes.map(n => n.pagerank), 1e-12);
  const nodes = {};
  graph.nodes.forEach(n => {
    nodes[n.id] = { ...n,
      cx: scale(n.x, Math.min(...xs), Math.max(...xs), width),
      cy: scale(n.y, Math.min(...ys), Math.max(...ys), height),
      r: 4 + 16 * Math.sqrt(n.pagerank / maxRank) };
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
    return `<line data-from="${esc(a.id)}" data-to="${esc(b.id)}" x1="${a.cx}" y1="${a.cy}"
      x2="${a.cx + (b.cx - a.cx) * end}" y2="${a.cy + (b.cy - a.cy) * end}"/>`;
  }).join('');

  // Draw the big papers first, so the small ones stay clickable on top of them.
  const circles = Object.values(nodes).sort((a, b) => b.r - a.r).map(n => `
    <circle class="node${focus.has(n.id) ? ' focus' : ''}" data-id="${esc(n.id)}" cx="${n.cx}" cy="${n.cy}" r="${n.r}"
      fill="${color(n.community)}"><title>${esc(n.title)}${n.year ? ` (${n.year})` : ''}</title></circle>`).join('');

  // Name the papers in focus and the three with the highest PageRank. Labels go last so no circle covers them.
  const named = [...new Set([...Object.values(nodes).filter(n => focus.has(n.id)),
    ...Object.values(nodes).sort((a, b) => b.pagerank - a.pagerank).slice(0, 3)])];
  const labels = named.map(n => {
    const left = n.cx > width / 2;  // a label on the right half reads leftwards, so it stays inside the picture
    return `<text x="${left ? n.cx - n.r - 3 : n.cx + n.r + 3}" y="${n.cy + 4}" text-anchor="${left ? 'end' : 'start'}"
      class="${focus.has(n.id) ? 'focus' : ''}">${esc(short(n.title, 40))}</text>`;
  }).join('');

  svg.innerHTML = `
    <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z"/></marker></defs>
    <g class="edges">${edges}</g>${circles}${labels}`;
  svg.querySelectorAll('.node').forEach(c => {
    c.onclick = () => onClick(nodes[c.dataset.id]);
    // Hovering a paper shows only its own citations.
    c.onmouseenter = () => svg.querySelectorAll('.edges line').forEach(l => {
      l.classList.toggle('lit', l.dataset.from === c.dataset.id || l.dataset.to === c.dataset.id);
      l.classList.toggle('dim', l.dataset.from !== c.dataset.id && l.dataset.to !== c.dataset.id);
    });
    c.onmouseleave = () => svg.querySelectorAll('.edges line').forEach(l => l.classList.remove('lit', 'dim'));
  });
}

// Draws how the suggestions connect to the saved papers: saved papers in a column on the left, suggestions in rank
// order on the right, and a line for every pair that some papers cite together (thicker for more of them) or that
// cite each other (dark, with an arrow toward the cited paper). Hovering a paper keeps only its own lines in view.
function drawLibraryGraph(svg, graph, onClick) {
  const width = 1000, row = 34, top = 30, left = 320, right = 590;
  const saved = graph.nodes.filter(n => n.role === 'saved'), shown = graph.nodes.filter(n => n.role === 'suggestion');
  const height = top * 2 + row * (Math.max(saved.length, shown.length) - 1);
  const column = (list, x) => list.forEach((n, i) => {
    n.x = x; n.y = top + (list.length > 1 ? i * (height - 2 * top) / (list.length - 1) : (height - 2 * top) / 2);
  });
  column(saved, left); column(shown, right);
  const at = Object.fromEntries(graph.nodes.map(n => [n.id, n]));
  const linked = new Set(graph.links.flatMap(l => [l.saved, l.suggestion]));

  const lines = graph.links.map(l => {
    const a = at[l.saved], b = at[l.suggestion], mid = (a.x + b.x) / 2;
    const towardSaved = l.direct === 'cites_saved';
    const [x1, y1, x2, y2] = towardSaved ? [b.x - 10, b.y, a.x + 10, a.y] : [a.x + 10, a.y, b.x - 10, b.y];
    const widthPx = Math.min(1.2 + 1.6 * Math.log2(1 + l.cociting), 8);
    const words = [l.cociting ? `${l.cociting} paper${l.cociting > 1 ? 's' : ''} cite both` : '',
      l.direct === 'saved_cites' ? 'the saved paper cites the suggestion' : l.direct === 'cites_saved' ? 'the suggestion cites the saved paper' : '']
      .filter(Boolean).join('; ');
    return `<path class="link${l.direct ? ' direct' : ''}" data-a="${esc(l.saved)}" data-b="${esc(l.suggestion)}"
      d="M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}" stroke-width="${widthPx}"><title>${esc(words)}</title></path>`;
  }).join('');
  const node = n => {
    const isSaved = n.role === 'saved', loose = !linked.has(n.id);
    const label = isSaved ? esc(short(n.title, 42)) : `${esc(short(n.title, 46))}${loose ? ' <tspan class="loose-note">· by text</tspan>' : ''}`;
    return `<g class="map-node ${n.role}${loose ? ' loose' : ''}" data-id="${esc(n.id)}" tabindex="0" role="link" aria-label="${esc(n.title)}">
      <circle cx="${n.x}" cy="${n.y}" r="10"><title>${esc(n.title)} (${n.year || ''})</title></circle>
      ${n.rank ? `<text class="rank" x="${n.x}" y="${n.y + 4}" text-anchor="middle">${n.rank}</text>` : ''}
      <text class="label" x="${isSaved ? n.x - 16 : n.x + 16}" y="${n.y + 4}" text-anchor="${isSaved ? 'end' : 'start'}">${label}</text>
    </g>`;
  };

  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.innerHTML = `
    <defs><marker id="map-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto">
      <path d="M0,0 L10,5 L0,10 z"/></marker></defs>
    <text class="column" x="${left}" y="14" text-anchor="end">Your saved papers</text>
    <text class="column" x="${right}" y="14">Suggestions</text>
    <g class="links">${lines}</g>${graph.nodes.map(node).join('')}`;
  svg.querySelectorAll('.map-node').forEach(g => {
    const open = () => onClick(at[g.dataset.id]);
    const focus = on => {
      svg.classList.toggle('focusing', on);
      svg.querySelectorAll('.link').forEach(p => p.classList.toggle('hot', on && (p.dataset.a === g.dataset.id || p.dataset.b === g.dataset.id)));
    };
    g.onclick = open;
    g.onkeydown = event => { if (event.key === 'Enter') open(); };
    g.onmouseenter = g.onfocus = () => focus(true);
    g.onmouseleave = g.onblur = () => focus(false);
  });
}
