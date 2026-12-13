# ResearchLens — Current Status

## 1. Completed

- **Focused project scope (removed Opinion Mining):** Dropped the Opinion Mining subsystem (code, API endpoints, UI tabs, datasets, artifacts, tests, report/slide sections) so the project concentrates cleanly on Web Mining core tasks: Crawling (`robots.txt`, OpenAlex, arXiv, conference catalog), Link Analysis (PageRank, Personalized PageRank, HITS, Cocitation, time-weighted $P^3_\alpha$ random walk), Retrieval (TF-IDF, BM25, BGE embeddings, RRF), and Paper Recommendation (Learning to Rank + MMR diversity).
- **Fixed code bugs & added regression tests:**
  - `researchlens/mining.py`: treat only uppercase `AND`/`OR` as boolean operators (preventing lowercase `"and"` in natural titles from dropping results); guard `"abstract": null`; impute missing publication year with median instead of `years.max()`.
  - `researchlens/discovery.py`: enable OpenAlex citation enrichment for arXiv imports; handle `conference=None`; fix `same_paper()` when matching an arXiv DOI (`10.48550/arxiv...`) against a publisher DOI.
  - `researchlens/ltr.py`: replace `@lru_cache` on `citation_links(engine)` with `WeakKeyDictionary` so replaced engines after dynamic imports are garbage-collected.
  - `researchlens/static/graph.js`: guard `maxRank` with `Math.max(..., 1e-12)` to prevent `NaN` SVG circle radii.
- **Rebuilt & verified deliverables:** Regenerated architecture figure, UI screenshots, `deliverables/Group05_Finalreport.pdf` (20 pages), `deliverables/Group05_Slide.pdf` (14 pages), and `deliverables/manifest.json`. Verified `381 passed` (`pytest`, 93% coverage), `ruff check` clean, and `scripts.verify_artifacts` passing.

## 2. Decided against: GLM 5.3 Flash core citation masking

We tried training learning to rank on core references picked by GLM 5.3 Flash (two random masks plus one core mask per
paper, core positives weighted 2x) and removed it again. Against the three random masks the app uses, retrained on the
same data, the gain stayed within noise everywhere: validation +0.003 [-0.002, 0.008], Test 1 +0.006 [-0.000, 0.013],
Test 2 +0.004 [-0.001, 0.010], Test 3 +0.001 [-0.008, 0.010] and papers of 2026 -0.005 [-0.013, 0.003]. The labels
also came from a 2026 model judging older papers, which may know which papers later became famous, may have seen the
papers themselves, and cannot be reproduced exactly. GLM 5.3 Flash stays only as the LLM reranker baseline
(`scripts/evaluate_llm_ranker.py`), which never feeds the app model.
