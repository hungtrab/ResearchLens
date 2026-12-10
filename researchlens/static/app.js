'use strict';
// ResearchLens in the browser. One page; the part after # in the address picks the view:
// #search, #library, #paper?id=..., #graph, #reviews and #dashboard.

const main = document.getElementById('main');
const saved = new Set();
let stats = null;
let routeNumber = 0;

// ---------- small helpers ----------

function esc(value) {
  const codes = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value ?? '').replace(/[&<>"']/g, c => codes[c]);
}

function fmt(n) {
  return Number(n || 0).toLocaleString('en-US');
}

function short(text, n) {
  text = text || '';
  return text.length > n ? text.slice(0, n) + '…' : text;
}

function plural(n, word) {
  return `${fmt(n)} ${word}${n === 1 ? '' : 's'}`;
}

// Join the parts of a line of details that are present, for example authors, venue and year.
function meta(...parts) {
  return parts.filter(Boolean).join(' · ');
}

async function api(path, options = {}) {
  const response = await fetch('/api' + path, { ...options, headers: { 'Content-Type': 'application/json' } });
  if (!response.ok) {
    let message = await response.text();
    try { message = JSON.parse(message).detail; } catch { /* plain text */ }
    throw new Error(typeof message === 'string' ? message : 'The request was not accepted.');
  }
  return response.json();
}

function href(view, params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== '' && v != null));
  return '#' + view + (query.size ? '?' + query : '');
}

function paperLink(id, title, n = 140) {
  return `<a href="${href('paper', { id })}">${esc(short(title, n))}</a>`;
}

function saveButton(id) {
  const isSaved = saved.has(id);
  return `<button class="save ${isSaved ? 'saved' : ''}" data-save="${esc(id)}">${isSaved ? 'Saved' : 'Save'}</button>`;
}

function authors(p) {
  const names = Array.isArray(p.authors) ? p.authors : [];
  return names.length > 4 ? names.slice(0, 4).join(', ') + ' and others' : names.join(', ');
}

function paperItem(p, extra = '') {
  return `<article class="paper">
    <div class="paper-head"><h3>${paperLink(p.id, p.title, 200)}</h3>${saveButton(p.id)}</div>
    <p class="meta">${meta(esc(authors(p)), esc(short(p.venue, 70)), p.year)}</p>
    ${extra}
    ${p.abstract ? `<p class="abstract">${esc(short(p.abstract, 300))}</p>` : ''}
    <p class="meta">${plural(p.local_citations, 'citation')} in the corpus · PageRank ${(100 * p.pagerank).toFixed(3)}%</p>
  </article>`;
}

function table(rows, columns) {
  const head = columns.map(([, label]) => `<th>${label}</th>`).join('');
  const body = rows.map(row => '<tr>' + columns.map(([key]) => {
    const value = typeof key === 'function' ? key(row) : row[key];
    return `<td>${typeof value === 'number' ? value.toFixed(3) : value ?? ''}</td>`;
  }).join('') + '</tr>').join('');
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function bars(counts) {
  const max = Math.max(...Object.values(counts), 1);
  return '<div class="bars">' + Object.entries(counts).map(([label, n]) =>
    `<div class="bar-row"><span>${esc(label)}</span><div class="bar"><i style="width:${100 * n / max}%"></i></div><b>${fmt(n)}</b></div>`
  ).join('') + '</div>';
}

async function refreshLibrary() {
  const library = await api('/library');
  saved.clear();
  library.ids.forEach(id => saved.add(id));
  document.getElementById('saved-count').textContent = saved.size;
  return library;
}

// Save or remove a paper from any view.
document.addEventListener('click', async event => {
  const button = event.target.closest('[data-save]');
  if (!button) return;
  const id = button.dataset.save;
  await api('/library/' + encodeURIComponent(id), { method: saved.has(id) ? 'DELETE' : 'POST' });
  await refreshLibrary();
  document.querySelectorAll(`[data-save="${CSS.escape(id)}"]`).forEach(b => {
    b.outerHTML = saveButton(id);
  });
});

// ---------- search ----------

async function showSearch(params, isCurrent) {
  const source = params.get('source') === 'catalog' ? 'catalog' : 'corpus';
  const q = params.get('q') || '';
  const catalog = await api('/discovery/status');
  if (!isCurrent()) return;
  const filters = ['author', 'venue', 'topic'].filter(key => params.get(key));
  const corpusChoice = `
    <select name="method" aria-label="Ranking">
      <option value="bm25_embedding">Words and meaning</option>
      <option value="embedding">Meaning</option>
      <option value="bm25">BM25</option>
      <option value="tfidf">TF-IDF</option>
      <option value="pagerank">PageRank</option>
    </select>`;
  const catalogChoice = `
    <select name="conference" aria-label="Conference"><option value="">All conferences</option>
      ${catalog.conferences.map(c => `<option>${esc(c)}</option>`).join('')}
    </select>`;
  const removeFilter = key => href('search', Object.fromEntries([...params].filter(([k]) => k !== key)));
  main.innerHTML = `
    <h1>Search</h1>
    <p class="lead">Find the papers you have read and save them. The Library page then recommends what to read next.</p>
    <div class="tabs">
      <a href="${href('search', { q })}" class="${source === 'corpus' ? 'active' : ''}">Corpus, ${fmt(stats.papers)} papers</a>
      <a href="${href('search', { q, source: 'catalog' })}" class="${source === 'catalog' ? 'active' : ''}">Conference catalog, ${fmt(catalog.papers)} papers</a>
    </div>
    <form id="search-form" class="search">
      <input name="q" value="${esc(q)}" aria-label="Search"
        placeholder="${source === 'corpus' ? 'For example: graph neural networks' : 'Words of the title, for example: diffusion models'}">
      ${source === 'corpus' ? corpusChoice : catalogChoice}
      <input name="year_min" type="number" min="1900" max="2100" placeholder="From year" value="${esc(params.get('year_min') || '')}">
      <button type="submit">Search</button>
    </form>
    ${filters.map(key => `<a class="chip" href="${removeFilter(key)}">${key}: ${esc(params.get(key))} ✕</a>`).join(' ')}
    <div id="results"></div>`;
  const form = document.getElementById('search-form');
  if (params.get('method')) form.method.value = params.get('method');
  if (params.get('conference')) form.conference.value = params.get('conference');
  form.onsubmit = event => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(form));
    filters.forEach(key => { values[key] = params.get(key); });
    location.hash = href('search', { ...values, source: source === 'catalog' ? 'catalog' : '' });
  };

  const results = document.getElementById('results');
  const query = new URLSearchParams([...params].filter(([k]) => k !== 'source'));
  let offset = 0;
  async function more() {
    query.set('offset', offset);
    const page = await api((source === 'catalog' ? '/catalog/search?' : '/search?') + query);
    if (!isCurrent()) return;
    if (offset === 0) results.innerHTML = `<p class="muted">${fmt(page.total)} papers, ${page.elapsed_ms} ms</p>`;
    results.querySelector('.more')?.remove();
    results.insertAdjacentHTML('beforeend', page.items.map(source === 'catalog' ? catalogItem : p => paperItem(p, sameTitle(p))).join(''));
    offset += page.items.length;
    if (offset < page.total) {
      results.insertAdjacentHTML('beforeend', '<button class="more secondary">Show more</button>');
      results.querySelector('.more').onclick = more;
    }
  }
  await more();
}

function sameTitle(p) {
  const n = p.same_title;
  return n ? `<p class="meta">${fmt(n)} other ${n > 1 ? 'records in the corpus have' : 'record in the corpus has'} this title and ${n > 1 ? 'are' : 'is'} not listed.</p>` : '';
}

function catalogItem(p) {
  const action = p.workspace_id
    ? `<a class="button secondary" href="${href('paper', { id: p.workspace_id })}">Open in corpus</a>`
    : `<button class="secondary" data-import="${esc(p.id)}">Import into corpus</button>`;
  return `<article class="paper">
    <div class="paper-head"><h3>${esc(p.title)}</h3>${action}</div>
    <p class="meta">${meta(esc(authors(p)), esc(p.venue), String(p.venue).includes(p.year) ? '' : p.year,
      `<a href="${esc(p.official_url || p.url)}" target="_blank" rel="noopener">official page</a>`)}</p>
    ${p.abstract ? `<p class="abstract">${esc(short(p.abstract, 300))}</p>` : '<p class="meta">No abstract on the official list.</p>'}
  </article>`;
}

// Import a catalog paper into the corpus; the server asks OpenAlex for its references.
document.addEventListener('click', async event => {
  const button = event.target.closest('[data-import]');
  if (!button) return;
  button.disabled = true;
  button.textContent = 'Importing…';
  try {
    const result = await api('/discovery/import', { method: 'POST', body: JSON.stringify({ id: button.dataset.import }) });
    stats = await api('/stats');
    button.outerHTML = `<a class="button secondary" href="${href('paper', { id: result.id })}">Open in corpus</a>`
      + (result.warning ? `<p class="meta">${esc(result.warning)}</p>` : '');
  } catch (error) {
    button.textContent = error.message;
  }
});

// ---------- library and recommendations ----------

const METHODS = {
  ltr: 'Learning to rank (default)',
  walk: 'Random walk (P3, time weighted)',
  cocitation: 'Cocitation',
  fusion: 'Rank fusion',
  hybrid: 'Hybrid (content + PPR)',
  ppr: 'Personalized PageRank',
  content: 'Content (TF-IDF)',
  popular: 'Popularity (PageRank)',
};

function labelCounts(labels) {
  return Object.entries(labels || {}).map(([label, n]) => `${n} <span class="label ${label}">${label}</span>`).join(', ');
}

function reviewLine(item) {
  if (!item.review_count) return '';
  const counts = labelCounts(item.review_labels);
  const what = counts ? `${counts} by the reviewers' scores` : `${item.review_count} with strengths and weaknesses`;
  return `<p class="meta">Peer reviews: ${what}. <a href="${href('paper', { id: item.id })}">Read them</a></p>`;
}

function citationLine(item) {
  if (!Object.keys(item.citation_labels || {}).length) return '';
  return `<p class="meta">Citation sentences in the corpus: ${labelCounts(item.citation_labels)}. <a href="${href('paper', { id: item.id })}">Read them</a></p>`;
}

const LABEL_NOTE = 'A label from our classifier belongs to the sentence, which may also speak of other papers.';

function quote(sentence, n = 160) {
  if (!sentence) return '';
  const chip = sentence.label
    ? `<span class="label ${sentence.label}" title="${LABEL_NOTE}">${sentence.label}</span> ` : '';
  // PDF glyph codes such as (cid:15) go, so does the hyphen of a line break before a ligature, as in "bene-ﬁt", and a
  // sentence that starts after a comma of a list or inside a citation marker, as in "2018) both capture", starts at
  // its first word
  const text = sentence.text.replace(/\(cid:\d+\)\s*/g, '').replace(/-(?=[\ufb00-\ufb04])/g, '')
    .replace(/^[\s,;:]*(\d{4}[a-z]?\))?[\s,;:]*/, '');
  return `${chip}<q>${esc(short(text, n))}</q>`;
}

function saidList(said) {
  // The first three sentences of each label in the order of the API, positive ones first, and the rest behind a click.
  const first = said.some(s => s.label)
    ? ['positive', 'negative', 'objective'].flatMap(label => said.filter(s => s.label === label).slice(0, 3))
    : said.slice(0, 9);
  const rest = said.filter(s => !first.includes(s));
  const items = list => list.map(s =>
    `<li>${quote(s, 300)} ${paperLink(s.paper_id, s.title, 90)} <span class="muted">${s.year || ''}</span></li>`).join('');
  return `<ul class="plain said">${items(first)}</ul>` + (rest.length
    ? `<details><summary>${rest.length} more sentences</summary><ul class="plain said">${items(rest)}</ul></details>` : '');
}

function titleNote(item) {
  return item.same_title_as_saved ? '<p class="meta">Same title as a saved paper, so it may be another version of it or a review of it.</p>' : '';
}

function evidence(item) {
  if (!item.cociting?.length) return '';
  const rows = item.cociting.map(c =>
    `<li>${paperLink(c.paper_id, c.paper_title, 90)} cites it together with your paper ${paperLink(c.seed_id, c.seed_title, 70)}${c.sentence ? '<br>' + quote(c.sentence) : ''}</li>`);
  const more = item.cociting_count > rows.length ? `<li class="muted">and ${item.cociting_count - rows.length} more</li>` : '';
  return `<ul class="evidence">${rows.join('')}${more}</ul>`;
}

async function showLibrary(params, isCurrent) {
  const library = await refreshLibrary();
  if (!isCurrent()) return;
  const n = library.items.length;
  const options = `
    <form id="options" class="controls">
      <label>Method <select name="method">${Object.entries(METHODS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
      <label>Diversity (MMR) <input name="diversity" type="range" min="0" max="0.7" step="0.05" value="0"> <output>0</output></label>
    </form>`;
  main.innerHTML = `
    <h1>Library</h1>
    <section>
      <div class="section-head"><h2>Saved papers (${n})</h2>
        ${n ? '<a class="button secondary" href="/api/library/export?format=bibtex">Export BibTeX</a>' : ''}</div>
      ${n ? library.items.map(p => paperItem(p)).join('') : '<p class="muted">No saved papers yet. Search the corpus and save the papers you have read.</p>'}
    </section>
    <section>
      <div class="section-head"><h2>${n ? 'What to read next' : 'Papers with the highest PageRank'}</h2></div>
      ${n ? options : '<p class="muted">Save a paper to get recommendations from your library.</p>'}
      <div id="recommendations"></div>
    </section>`;
  const form = document.getElementById('options');
  async function recommend() {
    const body = { seeds: [...saved], limit: 10 };
    if (form) {
      body.method = form.method.value;
      body.diversity = Number(form.diversity.value);
      form.querySelector('output').textContent = form.diversity.value;
    }
    const box = document.getElementById('recommendations');
    box.innerHTML = '<p class="muted">Ranking…</p>';
    const result = await api('/recommendations', { method: 'POST', body: JSON.stringify(body) });
    if (!isCurrent()) return;
    box.innerHTML = result.items.length
      ? result.items.map(p => paperItem(p, `${titleNote(p)}<p class="reason">${esc(p.reason)}</p>${evidence(p)}${citationLine(p)}${reviewLine(p)}`)).join('')
      : '<p class="muted">This method found no paper linked to your library. Try another method.</p>';
  }
  if (form) form.onchange = recommend;
  await recommend();
}

// ---------- one paper ----------

function reviewBlock(r) {
  if (r.sections) {
    const part = (name, label) => r.sections[name]
      ? `<p class="section"><span class="label ${label}">${name.toLowerCase()}</span> ${esc(short(r.sections[name], 400))}</p>` : '';
    return `<article class="review">
      <p class="meta">${r.source}, <a href="${r.source_url}" target="_blank" rel="noopener">review page</a></p>
      ${part('Strengths', 'positive')}${part('Weaknesses', 'negative')}
    </article>`;
  }
  const score = r.rating != null
    && `Reviewer score ${r.rating} of 10, <span class="label ${r.observed_label}">${r.observed_label}</span>`;
  const prediction = r.prediction
    && `predicted <span class="label ${r.prediction.label}">${r.prediction.label}</span>, score ${r.prediction.rating}`;
  // The aspect, and the label of the sentence when the classifier of review sentences has one
  // (scripts/evaluate_review_sections.py). The sign of the word rules is not shown.
  const aspects = r.analysis.evidence.map(e =>
    `<li><span class="muted">${e.aspects.join(', ')}:</span> ${e.label ? `<span class="label ${e.label}">${e.label}</span> ` : ''}${esc(short(e.text, 240))}</li>`).join('');
  return `<article class="review">
    <p class="meta">${meta(score, prediction)}</p>
    ${aspects ? `<ul class="aspects">${aspects}</ul>` : ''}
    <p>${esc(short(r.text, 600))}</p>
  </article>`;
}

async function showPaper(params, isCurrent) {
  const path = '/papers/' + encodeURIComponent(params.get('id'));
  const [p, reviews] = await Promise.all([api(path), api(path + '/reviews')]);
  if (!isCurrent()) return;
  const m = p.metrics;
  const said = p.citation_sentences || [];
  const abstract = p.abstract || p.arxiv?.abstract || '';
  const names = (p.authors || []).map(a => `<a href="${href('search', { author: a })}">${esc(a)}</a>`).join(', ');
  const topics = (p.topics || []).map(t => `<a class="chip" href="${href('search', { topic: t })}">${esc(t)}</a>`).join(' ');
  const list = papers => papers.length
    ? '<ul class="plain">' + papers.map(x => `<li>${paperLink(x.id, x.title, 110)} <span class="muted">${x.year || ''}</span></li>`).join('') + '</ul>'
    : '<p class="muted">None in the corpus.</p>';
  const links = meta(
    p.venue && `<a href="${href('search', { venue: p.venue })}">${esc(p.venue)}</a>`,
    p.year,
    p.url && `<a href="${esc(p.url)}" target="_blank" rel="noopener">source</a>`,
    p.arxiv && `<a href="https://arxiv.org/abs/${esc(p.arxiv.arxiv_id)}" target="_blank" rel="noopener">arXiv ${esc(p.arxiv.arxiv_id)}</a>`);
  main.innerHTML = `
    <div class="paper-head"><h1>${esc(p.title)}</h1>${saveButton(p.id)}</div>
    <p class="meta">${names}</p>
    <p class="meta">${links}</p>
    <p>${topics}</p>
    <div class="columns">
      <div>
        <h2>Abstract</h2>
        <p>${abstract ? esc(abstract) : '<span class="muted">No abstract in OpenAlex or arXiv.</span>'}
          ${!p.abstract && abstract ? '<span class="muted">(from arXiv)</span>' : ''}</p>
        <h2>What citing papers say (${said.length})</h2>
        ${said.length ? `<p class="meta">${labelCounts(p.citation_labels) ? `${labelCounts(p.citation_labels)}. Sentences from Semantic Scholar. ${LABEL_NOTE}` : 'Sentences from Semantic Scholar.'}</p>
          ${saidList(said)}` : '<p class="muted">No citation sentences in the corpus.</p>'}
        <h2>Peer reviews (${reviews.items.length})</h2>
        ${reviews.items.some(r => r.analysis.evidence.some(e => e.label)) ? '<p class="meta">Each sentence on an aspect carries the label of our classifier of review sentences, which learned from NeurIPS 2020 reviews. We have not confirmed that it works as well on these ICLR 2017 reviews.</p>' : ''}
        ${reviews.items.length ? reviews.items.map(reviewBlock).join('') : '<p class="muted">No reviews for this paper.</p>'}
      </div>
      <aside>
        <h2>Link analysis</h2>
        <dl>
          <dt>Citations in the corpus</dt><dd>${fmt(m.local_citations)}</dd>
          <dt>PageRank</dt><dd>${(100 * m.pagerank).toFixed(3)}%</dd>
          <dt>HITS authority</dt><dd>${(100 * m.authority).toFixed(3)}%</dd>
        </dl>
        <p>${p.community.size > 1
          ? `In a Louvain community of ${fmt(p.community.size)} papers, named by its terms ${esc(p.community.terms.join(', '))}.`
          : 'No citation links in the corpus, so it forms a community of its own.'}</p>
        <p><a href="${href('graph', { id: p.id })}">Show its citations in the graph</a></p>
        <h2>Keywords</h2>
        <p>${p.keywords.map(k => esc(k.term)).join(', ')}</p>
        <h2>Cites (${p.references.length})</h2>${list(p.references)}
        <h2>Cited by (${p.cited_by.length})</h2>${list(p.cited_by)}
      </aside>
    </div>`;
}

// ---------- citation graph ----------

async function showGraph(params, isCurrent) {
  const id = params.get('id');
  const graph = await api('/graph' + (id ? '?paper_id=' + encodeURIComponent(id) : ''));
  if (!isCurrent()) return;
  const focus = id ? graph.nodes.find(n => n.id === id) : null;
  main.innerHTML = `
    <h1>Citation graph</h1>
    <p class="lead">${focus
      ? `${esc(focus.title)} and the papers it cites or that cite it, ${graph.nodes.length} papers.`
      : `The ${graph.nodes.length} papers with the highest PageRank, out of ${fmt(graph.total_nodes)}.`}
      Size shows PageRank, color shows the Louvain community, and an arrow points from the citing paper to the cited
      paper. Click a paper to open it. ${focus ? `<a href="${href('graph')}">Show the whole corpus</a>` : ''}</p>
    <svg id="network" class="network" viewBox="0 0 1000 520" role="img" aria-label="Citation graph"></svg>`;
  drawGraph(document.getElementById('network'), graph, id, node => { location.hash = href('paper', { id: node.id }); });
}

// ---------- reviews ----------

async function showReviews(params, isCurrent) {
  const offset = Number(params.get('offset') || 0);
  const page = await api('/reviews?limit=10&offset=' + offset);
  if (!isCurrent()) return;
  const pager = [
    offset > 0 ? `<a class="button secondary" href="${href('reviews', { offset: Math.max(0, offset - 10) })}">Previous</a>` : '',
    offset + 10 < page.total ? `<a class="button secondary" href="${href('reviews', { offset: offset + 10 })}">Next</a>` : '',
  ].join(' ');
  main.innerHTML = `
    <h1>Reviews</h1>
    <p class="lead">${fmt(page.total)} peer reviews of ICLR 2017 papers, first posted on OpenReview. A classifier trained
      on the reviewers' scores labels a review critical, mixed or positive, a regression predicts the score, and a rule
      finds the sentences about novelty, soundness, evaluation, clarity and reproducibility.</p>
    <form id="analyze" class="analyze">
      <textarea name="text" rows="5" placeholder="Paste a review to analyze it" required></textarea>
      <button type="submit">Analyze</button>
    </form>
    <div id="analysis"></div>
    <h2>All reviews</h2>
    ${page.items.map(r => `<article class="review">
      <p class="meta">${paperLink(r.paper_id, r.title, 120)} · score ${r.rating} of 10,
        <span class="label ${r.observed_label}">${r.observed_label}</span></p>
      <p>${esc(short(r.text, 400))}</p></article>`).join('')}
    <p>${pager}</p>`;
  const form = document.getElementById('analyze');
  form.onsubmit = async event => {
    event.preventDefault();
    const result = await api('/opinion', { method: 'POST', body: JSON.stringify({ text: form.text.value }) });
    document.getElementById('analysis').innerHTML =
      reviewBlock({ text: form.text.value, analysis: result, prediction: result.prediction });
  };
}

// ---------- dashboard ----------

const METRICS = { ndcg: 'nDCG@10', precision: 'P@10', map: 'MAP@10', hit: 'Hit@10' };

async function showDashboard(params, isCurrent) {
  const [results, catalog] = await Promise.all([api('/experiments'), api('/discovery/status')]);
  if (!isCurrent()) return;
  const s = stats;
  const years = Object.fromEntries(Object.entries(s.years).filter(([y]) => Number(y) >= 2000));
  const leaders = rows => '<ol>' + rows.map(r =>
    `<li>${paperLink(r.id, r.title, 80)} <span class="muted">${r.year || ''}</span></li>`).join('') + '</ol>';
  main.innerHTML = `
    <h1>Dashboard</h1>
    <div class="tiles">
      <div><b>${fmt(s.papers)}</b>papers in the corpus</div>
      <div><b>${fmt(s.edges)}</b>citation links</div>
      <div><b>${fmt(s.reviews)}</b>peer reviews</div>
      <div><b>${fmt(catalog.papers)}</b>papers in the conference catalog</div>
    </div>
    <section>
      <h2>Recommenders on the three tests</h2>
      <label>Metric <select id="metric">${Object.entries(METRICS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
      <div id="tests"></div>
      <p class="muted">Test 1 hides a third of the references of papers published after 2020, with the graph cut at 2020.
        Test 2 predicts the papers that authors cite for the first time after 2020. Test 3 hides random citation links.</p>
    </section>
    <div class="columns even">
      <section><h2>Corpus by topic query</h2>${bars(s.topics)}</section>
      <section><h2>Corpus by year, from 2000</h2>${bars(years)}</section>
    </div>
    <section>
      <h2>Largest Louvain communities</h2>
      ${table(s.community_summaries, [[r => fmt(r.size), 'Papers'], [r => esc(r.terms.join(', ')), 'Terms'],
        [r => paperLink(r.central.id, r.central.title, 90), 'Highest PageRank']])}
    </section>
    <div class="columns even">
      <section><h2>HITS hubs</h2>${leaders(s.hubs)}</section>
      <section><h2>HITS authorities</h2>${leaders(s.authorities)}</section>
    </div>
    <div class="columns even">
      <section><h2>Review labels on the test reviews</h2>
        ${table(results.opinion?.summary || [], [['method', 'Method'], ['macro_f1', 'Macro F1'], ['accuracy', 'Accuracy']])}
        ${table(results.opinion?.rating?.summary || [], [['method', 'Score regression'], ['rmse', 'RMSE'], ['mae', 'MAE']])}</section>
      <section><h2>Search on SciFact</h2>
        ${table(results.retrieval?.summary || [], [['method', 'Method'], ['ndcg_at_10', 'nDCG@10'], ['map', 'MAP']])}</section>
    </div>`;
  const metric = document.getElementById('metric');
  const draw = () => {
    document.getElementById('tests').innerHTML = table(results.tests || [], [['label', 'Method'],
      [r => r[metric.value][0], 'Test 1'], [r => r[metric.value][1], 'Test 2'], [r => r[metric.value][2], 'Test 3']]);
  };
  metric.onchange = draw;
  draw();
}

// ---------- routing ----------

const VIEWS = { search: showSearch, library: showLibrary, paper: showPaper, graph: showGraph, reviews: showReviews,
  dashboard: showDashboard };

async function route() {
  const [name, query] = location.hash.slice(1).split('?');
  const view = VIEWS[name] ? name : 'search';
  const number = ++routeNumber;
  const isCurrent = () => number === routeNumber;  // a slow answer must not overwrite a newer view
  document.querySelectorAll('nav a').forEach(a => a.classList.toggle('active', a.dataset.view === view));
  main.innerHTML = '<p class="muted">Loading…</p>';
  try {
    stats = stats || await api('/stats');
    await VIEWS[view](new URLSearchParams(query || ''), isCurrent);
  } catch (error) {
    if (isCurrent()) main.innerHTML = `<p class="error">${esc(error.message)}</p>`;
  }
  window.scrollTo(0, 0);
}

window.addEventListener('hashchange', route);
refreshLibrary().then(route);
