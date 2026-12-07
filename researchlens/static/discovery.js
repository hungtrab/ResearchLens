'use strict';
// The crawled conference catalog: search it, and import a paper so it joins the citation graph.
function discoveryTabs(mode,q=''){
 const suffix=q?'?q='+encodeURIComponent(q):'';
 return `<div class="discovery-tabs" role="navigation" aria-label="Search sources"><a href="#search${suffix}" ${mode==='workspace'?'aria-current="page"':''}>Recommendation corpus</a><a href="#catalog${suffix}" ${mode==='catalog'?'aria-current="page"':''}>Conference library</a></div>`;
}
function discoveryCard(p){
 const action=p.workspace_id?`<button class="secondary" data-paper="${esc(p.workspace_id)}">Open paper</button><button class="secondary save-text" data-save="${esc(p.workspace_id)}">${state.saved.has(p.workspace_id)?'Remove from library':'Save to library'}</button>`:`<button class="secondary" data-import-paper="${esc(p.id)}">Import into corpus</button>`;
 return `<article class="paper-card discovery-card"><div class="paper-meta"><span class="year">${esc(p.year||'UNDATED')}</span><span>${esc(p.venue)}</span><span class="source-badge">${esc(p.source)}</span>${p.workspace_id?'<span class="open-label">IN CORPUS</span>':''}</div><h3>${esc(p.title)}</h3><div class="paper-authors">${esc(short((p.authors||[]).join(', '),170))||'Author metadata unavailable'}</div><p class="abstract">${esc(p.abstract)||'Abstract unavailable in this source. Open the original paper for the full text.'}</p><div class="paper-bottom">${p.conference?`<span class="tag">${esc(p.conference)}</span>`:''}<span>${p.source==='OpenAlex'?num(p.citations)+' external citations':'Citation count unavailable'}</span>${action}<a class="text-link" href="${esc(safeURL(p.official_url||p.url))}" target="_blank" rel="noopener">Original source ↗</a></div></article>`;
}
function coveragePanel(info){
 const years=Array.from({length:info.years[1]-info.years[0]+1},(_,i)=>info.years[0]+i);
 const matrix=Object.fromEntries(info.coverage.map(c=>[c.conference+'-'+c.year,c.papers]));
 const issues=info.sources.filter(s=>!['fetched','no_published_records'].includes(s.status));
 return `<details class="coverage-panel"><summary>Coverage by conference and year <span>${info.collected_at?'Snapshot '+esc(info.collected_at.slice(0,10)):'No crawl snapshot yet'}</span></summary><div class="coverage-scroll"><table><caption>Records collected, after normalized-title deduplication within each conference/year</caption><thead><tr><th>Conference</th>${years.map(y=>`<th>${y}</th>`).join('')}</tr></thead><tbody>${info.conferences.map(c=>`<tr><th>${esc(c)}</th>${years.map(y=>`<td>${num(matrix[c+'-'+y]||0)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p>Counts reflect the fetched sources, not an independently verified total of accepted papers. Missing or unpublished editions show zero.</p>${issues.length?`<ul class="source-issues">${issues.map(s=>`<li>${esc(s.conference)} ${s.year||'2020–2026'} · ${esc(s.source)}: ${esc(s.status)}</li>`).join('')}</ul>`:''}</details>`;
}
async function renderCatalog(params,epoch){
 const q=params.get('q')||'',conference=params.get('conference')||'';
 const info=await api('/discovery/status');if(epoch!==state.epoch)return;
 $('#main').innerHTML=heading('Crawled from conference websites','Conference library',`Browse ${num(info.papers)} conference records from ${info.years[0]}–${info.years[1]}. Import a paper to fetch its references and add it to the citation graph.`)+discoveryTabs('catalog',q)+
 `<form id="discovery-form" class="search-form"><span class="search-mark" aria-hidden="true">⌕</span><input name="q" id="discovery-query" value="${esc(q)}" maxlength="500" placeholder="Search across the conference library…" aria-label="Search conference papers"><button type="submit" class="primary">Search library</button></form><div class="discovery-filters"><label>Conference<select id="conference-filter"><option value="">All conferences</option>${info.conferences.map(c=>`<option ${c===conference?'selected':''}>${esc(c)}</option>`).join('')}</select></label><label>From year<input id="discovery-from" type="number" min="1800" max="2100" placeholder="Any" value="${esc(params.get('year_min')||'')}"></label><label>To year<input id="discovery-to" type="number" min="1800" max="2100" placeholder="Any" value="${esc(params.get('year_max')||'')}"></label><span class="muted">SQLite FTS5 · BM25 · works offline</span></div>${coveragePanel(info)}<div id="discovery-results"></div>`;
 let serial=0,offset=Math.floor(Math.max(0,Number(params.get('offset'))||0)/20)*20;
 function values(){const p=new URLSearchParams({q:$('#discovery-query').value.trim(),offset:String(offset)});if($('#conference-filter').value)p.set('conference',$('#conference-filter').value);if($('#discovery-from').value)p.set('year_min',$('#discovery-from').value);if($('#discovery-to').value)p.set('year_max',$('#discovery-to').value);return p;}
 async function search(){
  const request=++serial,host=$('#discovery-results'),v=values();
  host.innerHTML='<div class="loading" role="status">Searching conference index…</div>';
  try{const result=await api('/catalog/search?'+v);if(epoch!==state.epoch||request!==serial)return;
   history.replaceState(null,'','#catalog?'+v);
   host.innerHTML=`<div class="result-head"><span><strong>${num(result.total)}</strong> results</span><span class="muted">${esc(result.method)} · ${Number(result.elapsed_ms).toFixed(0)} ms</span></div>`+(result.items.length?result.items.map(discoveryCard).join(''):empty('No matching papers found.','Try another conference, year or query.'))+
    `<div class="pagination"><button class="secondary" id="discovery-prev" ${offset===0?'disabled':''}>← Previous</button><span>${result.total?offset+1:0}–${Math.min(result.total,offset+20)} of ${num(result.total)}</span><button class="secondary" id="discovery-next" ${offset+20>=result.total?'disabled':''}>Next →</button></div>`;
   $('#discovery-prev').onclick=()=>{offset=Math.max(0,offset-20);search();};$('#discovery-next').onclick=()=>{offset+=20;search();};
  }catch(err){if(epoch===state.epoch&&request===serial){host.innerHTML=`<div class="error" role="alert">${esc(err.message)} <button id="retry-discovery" class="secondary">Retry</button></div>`;$('#retry-discovery').onclick=search;}}
 }
 $('#discovery-form').onsubmit=e=>{e.preventDefault();offset=0;search();};
 for(const id of ['conference-filter','discovery-from','discovery-to'])$('#'+id).onchange=()=>{offset=0;search();};
 await search();
}
document.addEventListener('click',async event=>{
 const button=event.target.closest('[data-import-paper]');if(!button)return;
 const epoch=state.epoch;button.disabled=true;button.textContent='Importing…';
 try{const result=await api('/discovery/import',{method:'POST',body:JSON.stringify({id:button.dataset.importPaper})});state.facets=null;state.stats=await api('/stats');
  if(result.workspace_papers)$('#corpus-count').textContent=num(result.workspace_papers)+' papers';
  toast(result.warning||(result.added?'Paper imported into the corpus.':'This paper is already in the corpus.'));
  if(epoch===state.epoch){await router();openPaper(result.id);}
 }catch(err){toast(err.message);button.disabled=false;button.textContent='Retry import';}
});
