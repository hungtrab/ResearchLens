'use strict';
// ResearchLens in the browser. One page; the part after # in the address picks the view:
// #search, #library, #paper?id=..., #graph, #reviews and #dashboard.

const main = document.getElementById('main');
const feedback = document.getElementById('feedback');
const saved = new Set();
let stats = null;
let routeNumber = 0;
let library = { ids: [], items: [] };
let updateRecommendations = null;
let feedbackTimer;
let saveQueue = Promise.resolve();
const pendingSaves = new Set();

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
  return `<button class="save ${isSaved ? 'saved' : ''}" data-save="${esc(id)}" aria-pressed="${isSaved}">${isSaved ? 'Saved' : 'Save'}</button>`;
}

function authors(p) {
  const names = Array.isArray(p.authors) ? p.authors : [];
  return names.length > 2 ? names.slice(0, 2).join(', ') + ' et al.' : names.join(', ');
}

function paperItem(p, extra = '') {
  const publication = p.venue === 'Unknown venue' ? '' : short(p.venue, 56);
  const venue = publication.includes(String(p.year)) ? publication : [publication, p.year].filter(Boolean).join(' ');
  return `<article class="paper">
    <div class="paper-head"><h3>${paperLink(p.id, p.title, 200)}</h3>${saveButton(p.id)}</div>
    <p class="meta">${meta(esc(authors(p)), esc(venue))}</p>
    ${extra}
  </article>`;
}

function table(rows, columns) {
  const head = columns.map(([, label]) => `<th>${label}</th>`).join('');
  const body = rows.map(row => '<tr>' + columns.map(([key]) => {
    const value = typeof key === 'function' ? key(row) : row[key];
    return `<td>${typeof value === 'number' ? value.toFixed(3) : value ?? ''}</td>`;
  }).join('') + '</tr>').join('');
  return `<div class="table-scroll"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function bars(counts) {
  const max = Math.max(...Object.values(counts), 1);
  return '<div class="bars">' + Object.entries(counts).map(([label, n]) =>
    `<div class="bar-row"><span>${esc(label)}</span><div class="bar"><i style="width:${100 * n / max}%"></i></div><b>${fmt(n)}</b></div>`
  ).join('') + '</div>';
}

async function refreshLibrary() {
  library = await api('/library');
  saved.clear();
  library.ids.forEach(id => saved.add(id));
  const count = document.getElementById('saved-count');
  count.textContent = saved.size;
  count.setAttribute('aria-label', `${plural(saved.size, 'saved paper')}`);
  const panel = main.querySelector('[data-library-panel]');
  if (panel) panel.innerHTML = libraryPanel(panel.dataset.libraryPanel === 'search');
}

function notify(message) {
  clearTimeout(feedbackTimer);
  feedback.textContent = message;
  if (message) feedbackTimer = setTimeout(() => { feedback.textContent = ''; }, 3500);
}

function libraryPanel(onSearch) {
  const n = library.items.length;
  const items = onSearch ? library.items.slice(0, 3) : library.items;
  return `<div class="panel-heading"><h2>Saved papers</h2><span class="count">${n}</span></div>
    ${n ? `<ol class="saved-list">${items.map(p =>
      `<li>${paperLink(p.id, p.title, 110)}${onSearch ? '' :
        `<button class="remove" data-save="${esc(p.id)}" aria-label="Remove ${esc(p.title)}">Remove</button>`}</li>`).join('')}</ol>`
      : '<p class="muted">Save a paper to get recommendations.</p>'}
    ${onSearch ? n ? `<a class="button panel-action" href="${href('library')}">See recommendations</a>` : '' :
      `<div class="panel-actions"><a href="${href('search')}">Find papers</a>
        ${n ? '<a href="/api/library/export?format=bibtex">Export BibTeX</a>' : ''}</div>`}`;
}

// Save or remove a paper from any view.
document.addEventListener('click', event => {
  const button = event.target.closest('[data-save]');
  if (!button) return;
  const id = button.dataset.save;
  if (pendingSaves.has(id)) return;
  pendingSaves.add(id);
  button.disabled = true;
  saveQueue = saveQueue.then(async () => {
    const remove = saved.has(id);
    try {
      await api('/library/' + encodeURIComponent(id), { method: remove ? 'DELETE' : 'POST' });
      await refreshLibrary();
      main.querySelectorAll(`.save[data-save="${CSS.escape(id)}"]`).forEach(control => {
        control.textContent = saved.has(id) ? 'Saved' : 'Save';
        control.classList.toggle('saved', saved.has(id));
        control.setAttribute('aria-pressed', saved.has(id));
      });
      notify(remove ? 'Paper removed from your library.' : 'Paper saved.');
      if (updateRecommendations) await updateRecommendations();
    } catch (error) {
      notify(error.message);
    } finally {
      pendingSaves.delete(id);
      button.disabled = false;
    }
  });
});

// ---------- search ----------

async function showSearch(params, isCurrent) {
  const source = ['catalog', 'arxiv'].includes(params.get('source')) ? params.get('source') : 'corpus';
  const q = params.get('q') || '';
  const [catalog, health] = await Promise.all([api('/discovery/status'), api('/health')]);
  if (!isCurrent()) return;
  const filters = ['author', 'venue', 'topic'].filter(key => params.get(key));
  const corpusChoice = `
    <label>Search ranking <select name="method">
      <option value="">Automatic (${health.embedding ? 'words and meaning' : 'BM25'})</option>
      <option value="bm25_embedding" ${health.embedding ? '' : 'disabled'}>Words and meaning</option>
      <option value="embedding" ${health.embedding ? '' : 'disabled'}>Meaning</option>
      <option value="bm25">BM25</option>
      <option value="tfidf">TF-IDF</option>
      <option value="pagerank">PageRank</option>
    </select></label>`;
  const catalogChoice = `
    <label>Conference <select name="conference"><option value="">All conferences</option>
      ${catalog.conferences.map(c => `<option>${esc(c)}</option>`).join('')}
    </select></label>`;
  const removeFilter = key => href('search', Object.fromEntries([...params].filter(([k]) => k !== key)));
  const switchSource = target => href('search', {
    q, year_min: params.get('year_min'), year_max: params.get('year_max'),
    source: target === 'corpus' ? '' : target,
  });
  const sourceLinks = { corpus: 'Paper collection', catalog: 'Conference catalog', arxiv: 'Search arXiv' };
  main.innerHTML = `
    <div class="page-heading"><h1>Find papers</h1></div>
    <div class="workspace search-workspace">
      <section class="search-panel">
        <div class="tabs" aria-label="Search source">
          ${Object.entries(sourceLinks).map(([name, label]) =>
            `<a href="${switchSource(name)}" ${source === name ? 'class="active" aria-current="true"' : ''}>${label}</a>`).join('')}
        </div>
        <form id="search-form">
          <div class="search">
            <input type="search" name="q" value="${esc(q)}" aria-label="Search papers"
              placeholder="${source === 'arxiv' ? 'Search by title or arXiv ID' : 'Search by title or topic'}">
            <button type="submit">Search</button>
          </div>
          <details class="filters" ${['method', 'conference', 'year_min'].some(key => params.get(key)) ? 'open' : ''}>
            <summary>Filters</summary>
            <div class="controls">
              ${source === 'corpus' ? corpusChoice : source === 'catalog' ? catalogChoice : ''}
              <label>From year <input name="year_min" type="number" min="1900" max="2100" value="${esc(params.get('year_min') || '')}"></label>
              <button class="secondary" type="submit">Apply filters</button>
            </div>
          </details>
        </form>
        ${filters.map(key => `<a class="chip" href="${removeFilter(key)}" aria-label="Remove ${key} filter">${esc(params.get(key))} ×</a>`).join(' ')}
      </section>
      <aside class="library-panel" data-library-panel="search">${libraryPanel(true)}</aside>
      <section class="paper-list" id="results" aria-label="Search results">
        <p class="muted" role="status">Searching…</p>
      </section>
    </div>`;
  const form = document.getElementById('search-form');
  if (source === 'corpus' && params.get('method')) form.elements.method.value = params.get('method');
  if (source === 'catalog' && params.get('conference')) form.elements.conference.value = params.get('conference');
  form.onsubmit = event => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(form));
    if (params.get('year_max')) values.year_max = params.get('year_max');
    filters.forEach(key => { values[key] = params.get(key); });
    location.hash = href('search', { ...values, source: source === 'corpus' ? '' : source });
  };

  const results = document.getElementById('results');
  if (source === 'arxiv' && !q.trim()) {
    results.innerHTML = '<p class="empty muted">Enter a paper title, a topic, or an arXiv ID.</p>';
    return;
  }
  if (source === 'catalog' && !catalog.papers && !catalog.catalog_snapshot_present) {
    results.innerHTML = `<div class="empty"><h2>Conference snapshot is not loaded</h2>
      <p>You can search the local paper collection or arXiv.</p>
      <a class="button" href="${switchSource('corpus')}">Search the paper collection</a></div>`;
    return;
  }
  const query = new URLSearchParams([...params].filter(([key, value]) => key !== 'source' && value));
  const endpoint = { corpus: '/search?', catalog: '/catalog/search?', arxiv: '/arxiv/search?' };
  let offset = 0;
  async function more() {
    query.set('offset', offset);
    const page = await api(endpoint[source] + query);
    if (!isCurrent()) return;
    if (offset === 0) {
      const heading = !q && source === 'corpus' && !filters.length && !params.get('year_min') ? 'Popular papers' : 'Results';
      if (source === 'corpus' && q.trim() && (page.has_close_matches === false || !page.total)) {
        results.innerHTML = `<div class="empty"><h2>No close matches in the paper collection</h2>
          <p>Search arXiv with the same query and year filters.</p>
          <a class="button" href="${switchSource('arxiv')}">Search on arXiv</a></div>
          ${page.total ? `<details class="related-results"><summary>Show broader results (${fmt(page.total)})</summary><div id="related-papers"></div></details>` : ''}`;
      } else if (!page.total) {
        results.innerHTML = '<div class="empty"><h2>No papers found</h2><p>Try a shorter search or clear a filter.</p></div>';
      } else {
        results.innerHTML = `<div class="results-heading"><h2>${heading}</h2><span class="muted">${plural(page.total, 'paper')}</span></div>`;
      }
    }
    const list = results.querySelector('#related-papers') || results;
    list.querySelector('.more')?.remove();
    const render = { corpus: p => paperItem(p, sameTitle(p)), catalog: catalogItem, arxiv: arxivItem };
    list.insertAdjacentHTML('beforeend', page.items.map(render[source]).join(''));
    offset += page.items.length;
    if (page.items.length && offset < page.total) {
      list.insertAdjacentHTML('beforeend', '<button class="more secondary">Show more</button>');
      const button = list.querySelector('.more');
      button.onclick = async () => {
        button.disabled = true;
        try {
          await more();
        } catch (error) {
          notify(error.message);
          button.disabled = false;
        }
      };
    }
  }
  try {
    await more();
  } catch (error) {
    if (!isCurrent()) return;
    results.innerHTML = `<div class="empty"><h2>Search could not finish</h2><p class="error" role="alert">${esc(error.message)}</p></div>`;
  }
}

function sameTitle(p) {
  const n = p.same_title;
  return n ? `<p class="meta">${fmt(n)} ${n === 1 ? 'other paper shares' : 'other papers share'} this title.</p>` : '';
}

function catalogItem(p) {
  const action = p.workspace_id
    ? `<a class="button secondary" href="${href('paper', { id: p.workspace_id })}">Open in corpus</a>`
    : `<button class="secondary" data-import="${esc(p.id)}">Import into corpus</button>`;
  return `<article class="paper">
    <div class="paper-head"><h3>${esc(p.title)}</h3>${action}</div>
    <p class="meta">${meta(esc(authors(p)), esc(p.venue), String(p.venue).includes(p.year) ? '' : p.year,
      `<a href="${esc(p.official_url || p.url)}" target="_blank" rel="noopener">official page</a>`)}</p>
  </article>`;
}

function arxivItem(p) {
  const action = p.workspace_id ? saveButton(p.workspace_id)
    : `<button class="save" data-import="${esc(p.id)}" data-import-source="arxiv">Save</button>`;
  return `<article class="paper">
    <div class="paper-head"><h3><a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.title)}</a></h3>${action}</div>
    <p class="meta">${meta(esc(authors(p)), `arXiv ${p.year}`)}</p>
    ${p.abstract ? `<details class="search-abstract"><summary>Abstract</summary><p>${esc(p.abstract)}</p></details>` : ''}
  </article>`;
}

// Store the source record before saving or opening a paper in the collection.
document.addEventListener('click', async event => {
  const button = event.target.closest('[data-import]');
  if (!button) return;
  button.disabled = true;
  const source = button.dataset.importSource || 'catalog';
  const applySave = source === 'arxiv';
  const label = button.textContent;
  button.textContent = applySave ? 'Saving…' : 'Importing…';
  try {
    const result = await api('/discovery/import', { method: 'POST', body: JSON.stringify({ id: button.dataset.import, source }) });
    if (applySave) {
      await api('/library/' + encodeURIComponent(result.id), { method: 'POST' });
      await refreshLibrary();
      button.outerHTML = saveButton(result.id);
      notify('Paper saved.');
      if (updateRecommendations) await updateRecommendations();
    } else {
      button.outerHTML = `<a class="button secondary" href="${href('paper', { id: result.id })}">Open in corpus</a>`
        + (result.warning ? `<p class="meta">${esc(result.warning)}</p>` : '');
    }
    stats = await api('/stats');
  } catch (error) {
    notify(error.message);
    button.textContent = label;
    button.disabled = false;
  }
});

// ---------- library and recommendations ----------

const METHODS = {
  ltr: 'Learning to rank',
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
  return `<p class="meta">Peer reviews: ${what}.</p>`;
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
    `<li>${paperLink(c.paper_id, c.paper_title, 90)} cites this paper together with ${paperLink(c.seed_id, c.seed_title, 70)} from your library.${c.sentence ? '<div class="citation-quote">' + quote(c.sentence) + '</div>' : ''}</li>`);
  const more = item.cociting_count > rows.length ? `<li class="muted">and ${item.cociting_count - rows.length} more</li>` : '';
  return `<ul class="evidence">${rows.join('')}${more}</ul>`;
}

function directEvidence(item) {
  if (!item.direct_citations?.length) return '';
  return `<ul class="evidence direct-evidence">${item.direct_citations.map(link => {
    const savedPaper = paperLink(link.seed_id, link.seed_title, 90);
    const relation = link.direction === 'cited_by_saved'
      ? `Your saved paper ${savedPaper} cites this paper.`
      : `This paper cites your saved paper ${savedPaper}.`;
    const source = link.source_url
      ? ` <a href="${esc(link.source_url)}" target="_blank" rel="noopener">See source</a>` : '';
    return `<li>${relation}${source}</li>`;
  }).join('')}</ul>`;
}

async function showLibrary(params, isCurrent) {
  const n = library.items.length;
  const options = `
    <details class="ranking-options">
      <summary>Ranking options</summary>
      <form id="options" class="controls">
        <label>Method <select name="method"><option value="">Automatic</option>${Object.entries(METHODS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <label>Diversity <input id="diversity" name="diversity" type="range" min="0" max="0.7" step="0.05" value="0"> <output for="diversity">0</output></label>
      </form>
    </details>`;
  main.innerHTML = `
    <div class="page-heading"><h1>What to read next</h1></div>
    <div class="workspace recommendation-workspace">
      <section class="paper-list recommendation-list" aria-label="Recommendations">
        ${n ? `<div class="recommendation-toolbar">
          ${options}
          <button class="secondary jump-to-saved" type="button">View saved papers</button>
        </div>` : `<div class="empty">
          <h2>Start with a paper you know</h2>
          <p>Save a paper to get recommendations based on your library.</p>
          <a class="button" href="${href('search')}">Find papers</a>
        </div><div class="results-heading"><h2>Popular papers</h2></div>`}
        <div id="recommendations"></div>
      </section>
      <aside class="library-panel" data-library-panel="library">${libraryPanel(false)}</aside>
    </div>`;
  const form = document.getElementById('options');
  const box = document.getElementById('recommendations');
  const jump = main.querySelector('.jump-to-saved');
  if (jump) jump.onclick = () => {
    const panel = main.querySelector('[data-library-panel]');
    panel.scrollIntoView();
    panel.querySelector('button, a')?.focus({ preventScroll: true });
  };
  let ranking = 0;
  async function recommend() {
    const request = ++ranking;
    const body = { seeds: [...saved], limit: 10 };
    if (form) {
      if (form.elements.method.value) body.method = form.elements.method.value;
      body.diversity = Number(form.elements.diversity.value);
      form.querySelector('output').textContent = form.elements.diversity.value;
    }
    box.innerHTML = '<p class="muted" role="status">Updating recommendations…</p>';
    try {
      const result = await api('/recommendations', { method: 'POST', body: JSON.stringify(body) });
      if (!isCurrent() || request !== ranking) return;
      const ranked = result.items.length
        ? result.items.map(p => paperItem(p, result.cold_start ? '' : recommendationDetails(p))).join('')
        : '<div class="empty"><h2>No recommendations with this method</h2><p>Choose a different method in Ranking options or save another paper.</p></div>';
      box.innerHTML = (result.notice ? `<p class="ranking-notice muted" role="status">${esc(result.notice)}</p>` : '') + ranked;
    } catch (error) {
      if (!isCurrent() || request !== ranking) return;
      box.innerHTML = `<div class="empty"><p class="error">${esc(error.message)}</p><button class="secondary">Try again</button></div>`;
      box.querySelector('button').onclick = recommend;
    }
  }
  updateRecommendations = () => {
    if (Boolean(n) !== Boolean(saved.size)) return route();
    return recommend();
  };
  if (form) form.onchange = recommend;
  await recommend();
}

function recommendationDetails(p) {
  const support = p.cociting_count
    ? `${plural(p.cociting_count, 'paper')} ${p.cociting_count === 1 ? 'cites' : 'cite'} both`
    : p.direct_citations?.length ? plural(p.direct_citations.length, 'direct citation') : '';
  const reviews = p.review_count ? plural(p.review_count, 'peer review') : '';
  return `<div class="recommendation-details">
      <details>
        <summary><span>Why this paper?</span>${support ? ` <span class="citation-count">${support}</span>` : ''}</summary>
        <div class="recommendation-evidence">${directEvidence(p)}${titleNote(p)}<p class="reason">${esc(p.reason)}</p>${evidence(p)}${citationLine(p)}${reviewLine(p)}</div>
      </details>
      ${reviews ? `<a class="review-link" href="${href('paper', { id: p.id, section: 'peer-reviews' })}">${reviews}</a>` : ''}
    </div>`;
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
  const note = !abstract && p.abstract_note;
  const names = (p.authors || []).map(a => `<a href="${href('search', { author: a })}">${esc(a)}</a>`).join(', ');
  const topics = (p.topics || []).map(t => `<a class="chip" href="${href('search', { topic: t })}">${esc(t)}</a>`).join(' ');
  const list = papers => papers.length
    ? '<ul class="plain">' + papers.map(x => `<li>${paperLink(x.id, x.title, 110)} <span class="muted">${x.year || ''}</span></li>`).join('') + '</ul>'
    : '<p class="muted">None in the corpus.</p>';
  const links = meta(
    p.venue && `<a href="${href('search', { venue: p.venue })}">${esc(p.venue)}</a>`,
    p.year,
    p.arxiv && `<a href="https://arxiv.org/abs/${esc(p.arxiv.arxiv_id)}" target="_blank" rel="noopener">arXiv ${esc(p.arxiv.arxiv_id)}</a>`);
  const summary = note || p.abstract_source?.startsWith('ResearchLens summary');
  const sections = { abstract: summary ? 'Summary' : 'Abstract' };
  if (said.length) sections['citation-sentences'] = `Citation sentences (${said.length})`;
  if (reviews.items.length) sections['peer-reviews'] = `Peer reviews (${reviews.items.length})`;
  const section = Object.hasOwn(sections, params.get('section')) ? params.get('section') : 'abstract';
  const sectionLink = (id, label) => `<a href="${href('paper', { id: p.id, section: id })}" ${id === section ? 'class="active" aria-current="true"' : ''}>${label}</a>`;
  const content = {
    abstract: note ? `<h2>Summary</h2><p>${esc(note.summary)}</p>
      <p class="meta">Based on the publisher's abstract. <a href="${esc(note.url)}" target="_blank" rel="noopener">Read the original abstract</a></p>`
      : `<h2>${summary ? 'Summary' : 'Abstract'}</h2>
      <p>${abstract ? esc(abstract) : '<span class="muted">The collection does not have the abstract.</span>'}
        ${!p.abstract && abstract ? '<span class="muted">(from arXiv)</span>' : ''}</p>
      ${summary ? `<p class="meta">${esc(p.abstract_source)}</p>` : ''}`,
    'citation-sentences': `<h2>What citing papers say (${said.length})</h2>
      ${said.length ? `<p class="meta">${labelCounts(p.citation_labels)}. Source: Semantic Scholar.</p>
        <p class="meta">${LABEL_NOTE}</p>${saidList(said)}` : '<p class="muted">No citation sentences available.</p>'}`,
    'peer-reviews': `<h2>Peer reviews (${reviews.items.length})</h2>
      ${reviews.items.some(r => r.analysis.evidence.some(e => e.label)) ? '<p class="meta">Aspect labels come from a classifier trained on NeurIPS 2020 reviews. Its performance on ICLR 2017 reviews still needs validation.</p>' : ''}
      ${reviews.items.length ? reviews.items.map(reviewBlock).join('') : '<p class="muted">No reviews available.</p>'}`,
  };
  main.innerHTML = `
    <div class="page-heading paper-heading">
      <h1>${esc(p.title)}</h1>
      <p class="meta">${names}</p>
      <p class="meta">${links}</p>
      <div class="paper-actions">
        ${p.url ? `<a class="button" href="${esc(p.url)}" target="_blank" rel="noopener">Open paper</a>` : ''}
        ${saveButton(p.id)}
      </div>
      ${Object.keys(sections).length > 1 ? `<div class="tabs paper-sections" aria-label="On this page">
        ${Object.entries(sections).map(([id, label]) => sectionLink(id, label)).join('')}
      </div>` : ''}
    </div>
    <div class="columns paper-content">
      <section class="reading-section">${content[section]}</section>
      <aside class="paper-sidebar">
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
        ${!p.citation_contexts_loaded ? '<p class="meta">Citation sentence snapshot is not loaded.</p>'
          : !said.length && (p.references.length || p.cited_by.length) ? '<p class="meta">No citation sentences in this snapshot for this paper.</p>' : ''}
        <details><summary>Keywords and topics</summary>
          <p>${p.keywords.map(k => esc(k.term)).join(', ') || 'No keywords available.'}</p>
          ${topics ? `<p>${topics}</p>` : ''}
        </details>
        <details><summary>Cites (${p.references.length})</summary>${list(p.references)}</details>
        <details><summary>Cited by (${p.cited_by.length})</summary>${list(p.cited_by)}</details>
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
    <p class="lead">Paste a review to see its predicted score, sentiment and the sentences that discuss each aspect.</p>
    <form id="analyze" class="analyze">
      <textarea name="text" rows="5" placeholder="Paste a review to analyze it" required></textarea>
      <button type="submit">Analyze</button>
    </form>
    <div id="analysis"></div>
    <h2>Peer reviews (${fmt(page.total)})</h2>
    ${page.items.map(r => `<article class="review">
      <p class="meta">${paperLink(r.paper_id, r.title, 120)} · score ${r.rating} of 10,
        <span class="label ${r.observed_label}">${r.observed_label}</span></p>
      <p>${esc(short(r.text, 400))}</p></article>`).join('')}
    <p>${pager}</p>`;
  const form = document.getElementById('analyze');
  form.onsubmit = async event => {
    event.preventDefault();
    const output = document.getElementById('analysis');
    const button = form.querySelector('button');
    const text = form.elements.text.value;
    button.disabled = true;
    try {
      const result = await api('/opinion', { method: 'POST', body: JSON.stringify({ text }) });
      output.innerHTML = result.prediction_notice
        ? `<p class="empty muted" role="status">${esc(result.prediction_notice)}</p>`
        : reviewBlock({ text, analysis: result, prediction: result.prediction });
    } catch (error) {
      output.innerHTML = `<p class="error" role="status">${esc(error.message)}</p>`;
    } finally {
      button.disabled = false;
    }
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
      <div><b>${fmt(s.papers)}</b>papers in the workspace</div>
      <div><b>${fmt(s.edges)}</b>citations in the workspace</div>
      <div><b>${fmt(s.reviews)}</b>peer reviews</div>
      <div><b>${catalog.papers || catalog.catalog_snapshot_present ? fmt(catalog.papers) : 'Not loaded'}</b>conference catalog</div>
    </div>
    <section>
      <h2>Recommenders on the three tests</h2>
      <p class="meta">The reported scores use the benchmark of ${fmt(s.benchmark_papers)} papers.</p>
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
  const params = new URLSearchParams(query || '');
  const number = ++routeNumber;
  const isCurrent = () => number === routeNumber;  // a slow answer must not overwrite a newer view
  updateRecommendations = null;
  notify('');
  document.querySelectorAll('nav a').forEach(a => {
    const active = a.dataset.view === view;
    a.classList.toggle('active', active);
    if (active) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  const tools = document.querySelector('.tool-menu');
  tools.open = false;
  tools.classList.toggle('active', Boolean(tools.querySelector('a.active')));
  window.scrollTo(0, 0);
  main.innerHTML = '<p class="muted" role="status">Loading…</p>';
  try {
    stats = stats || await api('/stats');
    await VIEWS[view](params, isCurrent);
  } catch (error) {
    if (isCurrent()) {
      main.innerHTML = `<div class="empty"><h1>Could not load this page</h1><p class="error">${esc(error.message)}</p><button class="secondary">Try again</button></div>`;
      main.querySelector('button').onclick = route;
    }
  }
}

const toolMenu = document.querySelector('.tool-menu');
document.addEventListener('click', event => {
  if (!toolMenu.contains(event.target) || event.target.closest('.tool-links a')) toolMenu.open = false;
});
toolMenu.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || !toolMenu.open) return;
  toolMenu.open = false;
  toolMenu.querySelector('summary').focus();
});
window.addEventListener('hashchange', route);
refreshLibrary().then(route, error => {
  main.innerHTML = `<div class="empty"><h1>Could not load your library</h1><p class="error">${esc(error.message)}</p><button class="secondary">Reload page</button></div>`;
  main.querySelector('button').onclick = () => location.reload();
});
