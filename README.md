# ResearchLens

**Personalized Scientific Paper Recommendation using Citation Graph Mining and Learning to Rank**

Recommending what to read next from a library of saved papers. Group 5, IT4868E Web Mining, Hanoi University of Science and Technology, semester 2026.1.

- Final report: [deliverables/Group05_Finalreport.pdf](deliverables/Group05_Finalreport.pdf)
- Slides: [deliverables/Group05_Slide.pdf](deliverables/Group05_Slide.pdf), built from [slides/main.tex](slides/main.tex) on the HUST Beamer theme; [deliverables/Group05_Slide_overleaf.zip](deliverables/Group05_Slide_overleaf.zip) opens on Overleaf (compiler: LuaLaTeX)
- Progress report: [deliverables/Group05_ProgressReport.pdf](deliverables/Group05_ProgressReport.pdf)
- Evaluation results: [RESULTS.md](RESULTS.md)
- Demo fixes and checks: [FIXES.md](FIXES.md)

![What to read next, with the papers that cite each suggestion together with a saved paper](artifacts/screenshots/recommendations.png)

## What it does

A student saves a few papers on a topic. ResearchLens ranks the other papers of the corpus and shows why each one is suggested: the papers that cite it together with a saved paper, its direct citation links to the library, and its ranking signals. The paper view shows the abstract, link analysis scores, Louvain community and citations.

### Expanded recommendation corpus

The app uses the 132,097-record conference snapshot as recommendation input when it is available. It merges duplicate records by ID, DOI or an unambiguous same-year title match, fills missing metadata from the matched record and resolves citation aliases to local paper IDs. The bundled snapshots give the app 135,377 papers and 179,689 internal citation links before individual imports. Records without outgoing references can still enter the candidate pool through text and other available signals. Set `RESEARCHLENS_EXPAND_CATALOG=0` to run the app with the benchmark corpus and individually imported papers.

Bibliographic coupling divides the number of distinct shared references by the geometric mean of the two reference-list lengths. The score for a candidate is its highest cosine similarity with any saved paper. The expanded LTR adds up to 300 candidates with positive scores and learns from this score alongside the nine benchmark features. References outside the corpus count toward coupling. The app displays the saved paper with the strongest match, examples of shared references and the shared Louvain community when available. [Bibliographic coupling](https://onlinelibrary.wiley.com/doi/10.1002/asi.5090140103/abstract)

`make evaluate-cold-start` trains two logistic rankers on the same historical tasks and writes `artifacts/ltr_coupling.pkl` and `artifacts/cold_start_results.json`. Training uses references from conference papers published in 2023 and 2024 against a graph cut at 2022. Testing hides a third of the historical references of papers sampled from `data/fresh_2026.jsonl` against a graph cut at 2025. The separate 2026 snapshot supplies test references because the 2026 conference catalog has very sparse reference metadata. The report gives candidate recall, Recall@10, Hit@10 and nDCG@10 overall and for targets with 0, 1 to 5 and more than 5 incoming edges at the test cutoff. Zero means zero observed incoming edges in that snapshot. Missing source references can cause undercounting. The 2026 test sources were originally sampled from papers citing the benchmark corpus.

| Incoming citations at cutoff | Queries | Candidate recall without / with coupling | nDCG@10 without / with coupling |
|---|---:|---:|---:|
| All | 500 | 63.69% / 64.83% | 0.1478 / 0.1495 |
| 0 | 310 | 39.78% / 41.39% | 0.0091 / 0.0121 |
| 1 to 5 | 260 | 62.87% / 64.85% | 0.0816 / 0.0802 |
| More than 5 | 403 | 81.99% / 82.49% | 0.2209 / 0.2205 |

The evaluation ranked 100,486 historical papers. A query can have hidden citations in several groups. The paired 95% intervals for the nDCG@10 differences include zero in all groups. [Expanded evaluation results](artifacts/cold_start_results.json)

The benchmark recheck compares the slide experiments on the original and expanded graphs and scores the language-model rankers on a common 100-paper pool. [Benchmark recheck](BENCHMARK_RECHECK.md)

### Original benchmark

The project focuses on crawling, link analysis and recommendation:

- **Crawling.** A harvester for the OpenAlex API collected the 3,439 papers of the corpus around eight topic queries, together with 424 ICLR 2017 papers from the PeerRead paper list looked up on OpenAlex by title. The corpus has 13,358 citation links. A crawler for the arXiv API looks up the abstracts the corpus lacks; it follows the API terms, at most one request every five seconds. A crawler for the official paper lists of seven AI conferences, with AAAI added from OpenAlex, built a catalog of 132,097 papers from 2020 to 2026; it reads robots.txt first and skips the paths it disallows.
- **Link analysis.** Citations are treated like hyperlinks: PageRank, personalized PageRank, HITS, Louvain communities, cocitation and a random walk on the citation graph.
- **Content and search.** TF-IDF, BM25 and a small embedding model (bge-small-en-v1.5, run on the CPU) over titles and abstracts for search and the content signal.

The recommender reads the citation graph the way a recommender system reads user and item data: a citing paper is a user, and the papers it cites are its items. The default ranking is a learning to rank model, a logistic regression over nine signals of the graph and the text, trained on 2,006 tasks built from older snapshots of the graph. Gradient boosting and XGBoost scored no better on the validation year, so the app takes the simplest learner, whose weights can be read. One of its signals is a random walk from the saved papers, P3 (Cooper et al., 2014) with a time weight: it steps to a paper citing a saved paper, then to another paper that one cites, and a citing paper counts half for every two years of age. The walk was chosen on 1,216 tasks from the graph cut at each year from 2010 to 2018, never on the tests, among the random walks P3, RP3beta and personalized SALSA, the linear item model EASE, the matrix factorization iALS and the graph filter GF-CF.

| nDCG@10 | Test 1, temporal split | Test 2, author history | Test 3, random split |
|---|---|---|---|
| Cocitation | 0.212 | 0.110 | 0.289 |
| Random walk (P3, time weighted) | 0.256 | 0.135 | 0.236 |
| Learning to rank | 0.272 | 0.154 | 0.244 |

On the two tests that predict later citations, the walk beats cocitation and learning to rank is best, though its lead over the walk is beyond noise only on Test 2. Since these tests were read many times while we built the system, we published the protocol of one more test before fetching its data: Test 1 on 263 papers of 2026, which the corpus cannot hold since it ends in 2025. There learning to rank beats the walk by 0.042 nDCG@10, with a 95% interval of [0.016, 0.067]. On random hidden links cocitation is best. The walk and learning to rank lose there on the papers written up to 2020, likely because they favor what the newest papers cite. Small and large language models that rerank the same candidates do not beat learning to rank. The details are in the report and in [RESULTS.md](RESULTS.md).

The app follows the demo flow: search, save papers, get recommendations with their evidence, see on a citation map how each suggestion links to the saved papers, open a paper to inspect its link analysis and citations, and read the statistics page.

## Run the app

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). The data snapshot and trained models are in the repository. No GPU or API key is needed. Expanded mode serves BM25 search by default. Set `RESEARCHLENS_EMBEDDINGS=1` to enable semantic search and build the expanded embedding cache on first run. Benchmark mode loads the embedding model by default when its weights are available. Set `RESEARCHLENS_EMBEDDINGS=0` to use only lexical search.

```bash
make install    # uv sync --frozen --extra dev
make run        # http://127.0.0.1:8765
```

The app listens on port 8765, not on the usual 8000, so open http://127.0.0.1:8765 in a browser.

Or with Docker:

```bash
docker compose up -d --build app    # http://127.0.0.1:8765, change the port with APP_PORT=8766
```

Saved libraries live in SQLite, in the named volume `researchlens-state` under Docker. A browser profile gets an anonymous cookie; there are no accounts.

The conference catalog (about 220 MB) is in the repository as `data/conferences/papers.jsonl`, stored with [Git LFS](https://git-lfs.com): run `git lfs install` before cloning, or `git lfs pull` after, to get it. `make conferences` collects it again. The crawler then checks each fetched URL against robots.txt and writes the audit to `artifacts/robots_audit.json`. The app indexes the catalog on restart. The catalog view shows a message when its optional snapshot is missing.

For cross-modal distillation, try the title *Cross-Modal Knowledge Distillation for Speech Large Language Models*. The app loads an additional reading collection of 12 papers and 17 sourced citation links. The 3,439-paper benchmark uses `data/papers.jsonl`. Use `make install` to install the locked scikit-learn version before running the demo. Automatic ranking can use coupling for saved papers that share references with candidates even when those papers have no local citation links. With no graph or coupling evidence, Automatic searches by title and abstract. The expanded ranker can also be compared with the standalone Bibliographic coupling option in the recommendation settings. [Reading collection](data/reading_neighborhood.jsonl)

## Reproduce the results

Every number in the report and the slides comes from a file in `artifacts/`, and `tests/test_report_numbers.py` checks that they match.

```bash
make evaluate   # all experiments except the language models
make rankers    # language models: a local Qwen2.5 GGUF model, and LLM_BASE_URL, LLM_API_KEY, LLM_MODEL for the LLM
make figures    # figures in artifacts/figures/
make results    # rewrites RESULTS.md from artifacts/
make documents  # report and slides with XeLaTeX, copied to deliverables/, at most 25 and 15 pages
make package    # the documents, then the submission ZIP in deliverables/; the ZIP is not committed
make test       # pytest with coverage
make verify     # data hashes, split disjointness and aggregate metrics
```

`make fresh` fetches the papers of 2026 for the last test. `make arxiv` runs the arXiv crawler. It waits five seconds between requests, as the API terms ask for at most one request every three seconds, so a first run takes about 90 minutes; later runs read the cache. `make collect` downloads the corpus again from OpenAlex. Responses are cached under `data/raw/`, and OpenAlex changes over time, so a fresh download can differ from the snapshot. `data/provenance.json` records the hash of the snapshot that every result was computed on.

## Status

`make verify` checks the benchmark, model signals and reading collection on a clean clone. Its output lists optional snapshots that were unavailable for verification.

## Repository layout

```text
researchlens/   FastAPI app: mining engine, recommenders, learning to rank, catalog, arXiv search, pages
scripts/        collection, crawler, experiments, figures, RESULTS.md, screenshots, packaging
tests/          unit and API tests, and the check that the documents quote the result files
data/           corpus snapshot with provenance, catalog manifest, reading neighborhood
artifacts/      result files with per task rows, trained models, figures, screenshots
report/         LaTeX source of the final and progress reports
slides/         Beamer source with the HUST theme
deliverables/   PDF files for submission
```

## Data sources

- [OpenAlex](https://openalex.org): works and citations, CC0.
- [arXiv API](https://info.arxiv.org/help/api/): titles, abstracts and categories of the matched papers. arXiv offers this descriptive metadata under CC0 1.0.
- [PeerRead](https://github.com/allenai/PeerRead): ICLR 2017 paper list, under the terms of its repository, looked up on OpenAlex for references.
- Conference indexes: ICLR and NeurIPS virtual sites, PMLR, CVF Open Access, the ACL Anthology, OpenAlex for AAAI.
- [SciFact](https://github.com/allenai/scifact) through [BEIR](https://github.com/beir-cellar/beir): used to choose the scoring of the search box.
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) from Hugging Face, MIT License: the embedding model, in its ONNX export.

Third party data keep their own terms. The HUST logos and slide theme belong to the university.

## Team

Tran Quang Hung, Vu Thuong Tin, Chu Anh Duc and Dinh Quoc Bao. Instructor: Dr. Nguyen Kiem Hieu.
