'use strict';
// Draws the citation map of the recommendations page as SVG.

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
