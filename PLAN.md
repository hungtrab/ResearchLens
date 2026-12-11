# ResearchLens: Status and Summary

## Completed

1. **Focused Web Mining scope (Opinion Mining removed):** Removed all opinion mining code, API endpoints, UI views, datasets, artifacts, tests, and report/slide sections so the system concentrates cleanly on crawling, link analysis, retrieval, and citation-based paper recommendation.
2. **Bug fixes and regression tests:** Fixed lowercase boolean `and`/`or` query splitting, null abstracts, and missing-year imputation in `researchlens/mining.py`; enabled OpenAlex citation enrichment for arXiv imports and fixed arXiv/publisher DOI matching in `researchlens/discovery.py`; replaced `@lru_cache` with `WeakKeyDictionary` in `researchlens/ltr.py`; guarded zero `maxRank` in `researchlens/static/graph.js`.
3. **Core-citation masking and training ablation with GLM 5.3 Flash (`scripts/evaluate_core_citations.py`):**
   - Annotated all **607 / 607** unique `(paper_id, refs)` pairs across training cutoffs 2010–2018 (393 pairs) and Test 1 post-2020 (214 pairs) cleanly with zero fallbacks using rate-limited batched calls to `z-ai/glm-5.3-flash`, cached in `artifacts/core_mask_cache.jsonl`.
   - Verified core citation quality on Test 1: 29.1% overlap with random mask, +40% higher TF-IDF cosine similarity (`0.150` vs `0.107`), +62% higher in-corpus citation degree (`22.88` vs `14.09`), same publication year (`2015.6` vs `2015.8`).
   - Evaluated all 8 recommenders on Core-masked Test 1 (`artifacts/core_citation_eval.json`) and ran a 6-regime masking ablation comparing uniform random masking, pure core masking, and mixed regimes.
4. **Promoted mixed random + core training regime to the app model (`scripts/train_ltr.py`):**
   - Selected **two uniform random one-third masks plus one GLM 5.3 Flash core mask per training paper with 2x training sample weight on core positive targets** (`2,218` training tasks across 2010–2018; no LLM calls at serving time).
   - Re-ran all frozen benchmarks (`Test 1` at 2020/2021/2022/arXiv, `Test 1 Core`, `Test 2`, `Test 3`, `Papers of 2026`, learner comparison). Learning to rank now beats the random walk beyond noise on validation (`0.240`), Test 1 (`0.278`, `+0.022`), Test 1 Core (`0.364`, `+0.045`), Test 2 (`0.158`, `+0.022`), cut years 2021 (`0.286`, `+0.045`) and 2022 (`0.231`, `+0.034`), and Papers of 2026 (`0.231`, `+0.036`).
5. **Updated documentation, deliverables, and verification:** Updated `RESULTS.md`, `report/main.tex`, `slides/main.tex`, `README.md`, `tests/test_report_numbers.py`, and `scripts/verify_artifacts.py`; rebuilt final PDFs (`deliverables/Group05_Finalreport.pdf`, `deliverables/Group05_Slide.pdf`) and verified all automated checks.
