# ResearchLens — Current Status & Plan

## 1. Completed

- **Focused project scope (removed Opinion Mining):** Dropped the Opinion Mining subsystem (code, API endpoints, UI tabs, datasets, artifacts, tests, report/slide sections) so the project concentrates cleanly on Web Mining core tasks: Crawling (`robots.txt`, OpenAlex, arXiv, conference catalog), Link Analysis (PageRank, Personalized PageRank, HITS, Cocitation, time-weighted $P^3_\alpha$ random walk), Retrieval (TF-IDF, BM25, BGE embeddings, RRF), and Paper Recommendation (Learning to Rank + MMR diversity).
- **Fixed code bugs & added regression tests:**
  - `researchlens/mining.py`: treat only uppercase `AND`/`OR` as boolean operators (preventing lowercase `"and"` in natural titles from dropping results); guard `"abstract": null`; impute missing publication year with median instead of `years.max()`.
  - `researchlens/discovery.py`: enable OpenAlex citation enrichment for arXiv imports; handle `conference=None`; fix `same_paper()` when matching an arXiv DOI (`10.48550/arxiv...`) against a publisher DOI.
  - `researchlens/ltr.py`: replace `@lru_cache` on `citation_links(engine)` with `WeakKeyDictionary` so replaced engines after dynamic imports are garbage-collected.
  - `researchlens/static/graph.js`: guard `maxRank` with `Math.max(..., 1e-12)` to prevent `NaN` SVG circle radii.
- **Rebuilt & verified deliverables:** Regenerated architecture figure, UI screenshots, `deliverables/Group05_Finalreport.pdf` (20 pages), `deliverables/Group05_Slide.pdf` (14 pages), and `deliverables/manifest.json`. Verified `381 passed` (`pytest`, 93% coverage), `ruff check` clean, and `scripts.verify_artifacts` passing.

## 2. In Progress

- **Core-citation masking & LTR retraining with GLM 5.3 Flash (`scripts/evaluate_core_citations.py`):**
  - Instead of masking a uniform random third (`len(refs) // 3`) of each citing paper's references, `z-ai/glm-5.3-flash` reads each citing paper's title/abstract and its in-cutoff references (title, year, abstract snippet) and selects the exact `len(refs) // 3` most essential/core references (direct baselines, core methodology, foundational works), with zero access to graph scores or recommender outputs.
  - Scope: **607 unique `(paper_id, refs)` pairs** — **393** for training cutoffs `2010–2018` (with Test 3 links excluded) and **214** for Test 1 (`cutoff=2020`). Responses are cached incrementally to `artifacts/core_mask_cache.jsonl`.
  - Evaluation & retraining plan inside `scripts/evaluate_core_citations.py`:
    1. Score all 8 existing recommenders on **Test 1 Core-masked (214 tasks)**.
    2. Train `LTR (core-masked, 1x)` and `LTR (core-masked, 3x masked-task weight)` on `2010–2018` core-masked tasks + author tasks (with `2018` validation split).
    3. Compare `LTR (random-masked)` vs `LTR (core-masked)` across all 5 benchmarks with 95% paired bootstrap CIs:
       - Test 1 Core-masked (214 tasks)
       - Test 1 Random-masked (214 tasks)
       - Test 2 Author history (193 tasks, independent of masking)
       - Test 3 Random split (120 tasks)
       - Papers of 2026 (`fresh_2026.jsonl`, 263 tasks)

## 3. Next Steps

1. **Analyze GLM 5.3 Flash core-citation results:** Inspect `artifacts/core_citation_eval.json` (diagnostics of core vs non-core references, 8-method ranking on Test 1 Core-masked, and 5-suite comparison of core-trained vs random-trained LTR).
2. **Decide production LTR model:** Based on validation and independent test suites (especially Test 2 Author History and Papers of 2026), decide whether to promote `ltr_model_core.pkl` to `artifacts/ltr_model.pkl` or keep the original model and report core-citation masking as a dedicated evaluation/ablation.
3. **Update docs & deliverables:** Integrate the core-citation evaluation results into `RESULTS.md`, `report/main.tex`, `slides/main.tex`, `tests/test_report_numbers.py`, and `scripts/verify_artifacts.py`.
4. **Final verification & push:** Rebuild `make documents` and `make package`, re-run `pytest`, `ruff check`, and `make verify`, then commit and push the finished cache, evaluation artifact, and updated report/slides to GitHub.
