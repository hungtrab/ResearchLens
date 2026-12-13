# ResearchLens

Recommending what to read next from a library of saved papers. Group 5, IT4868E Web Mining, Hanoi University of Science and Technology, semester 2026.1.

- Final report: [deliverables/Group05_Finalreport.pdf](deliverables/Group05_Finalreport.pdf)
- Slides: [deliverables/Group05_Slide.pdf](deliverables/Group05_Slide.pdf)
- Progress report: [deliverables/Group05_ProgressReport.pdf](deliverables/Group05_ProgressReport.pdf)
- Evaluation results: [RESULTS.md](RESULTS.md)
- Demo fixes and checks: [FIXES.md](FIXES.md)

![What to read next, with the papers that cite each suggestion together with a saved paper](artifacts/screenshots/recommendations.png)

## What it does

A student saves a few papers on a topic. ResearchLens ranks the other papers of the corpus and shows why each one is suggested: the papers that cite it together with a saved paper, its direct citation links to the library, and its ranking signals. The paper view shows the abstract, link analysis scores, Louvain community and citations.

The project focuses on crawling, link analysis and recommendation:

- **Crawling.** A harvester for the OpenAlex API collected the 3,439 papers of the corpus around eight topic queries, together with 424 ICLR 2017 papers from the PeerRead paper list looked up on OpenAlex by title. The corpus has 13,358 citation links. A crawler for the arXiv API looks up the abstracts the corpus lacks; it follows the API terms, at most one request every five seconds. A crawler for the official paper lists of seven AI conferences, with AAAI added from OpenAlex, built a catalog of 132,097 papers from 2020 to 2026; it reads robots.txt first and skips the paths it disallows.
- **Link analysis.** Citations are treated like hyperlinks: PageRank, personalized PageRank, HITS, Louvain communities, cocitation and a random walk on the citation graph.
- **Content and search.** TF-IDF, BM25 and a small embedding model (bge-small-en-v1.5, run on the CPU) over titles and abstracts for search and the content signal.

The recommender reads the citation graph the way a recommender system reads user and item data: a citing paper is a user, and the papers it cites are its items. The default ranking is a learning to rank model, a logistic regression over nine signals of the graph and the text, trained on 2,218 tasks built from older snapshots of the graph using mixed random and GLM 5.3 Flash core citation masking (two uniform random masks plus one core mask per paper, with 2x weight on core positives). Gradient boosting and XGBoost scored no better on the validation year, so the app takes the simplest learner, whose weights can be read. One of its signals is a random walk from the saved papers, P3 (Cooper et al., 2014) with a time weight: it steps to a paper citing a saved paper, then to another paper that one cites, and a citing paper counts half for every two years of age. The walk was chosen on 1,216 tasks from the graph cut at each year from 2010 to 2018, never on the tests, among the random walks P3, RP3beta and personalized SALSA, the linear item model EASE, the matrix factorization iALS and the graph filter GF-CF.

| nDCG@10 | Test 1, temporal split | Test 2, author history | Test 3, random split |
|---|---|---|---|
| Cocitation | 0.212 | 0.110 | 0.289 |
| Random walk (P3, time weighted) | 0.256 | 0.135 | 0.236 |
| Learning to rank | 0.278 | 0.158 | 0.245 |

On the two tests that predict later citations, the walk beats cocitation and learning to rank beats both rank fusion and the walk beyond noise. When Test 1 hides only the core references selected by GLM 5.3 Flash rather than a random third, learning to rank reaches 0.364 nDCG@10 (71% Hit@10), ahead of the walk by +0.045 [0.020, 0.071]. Since these tests were read many times while we built the system, we published the protocol of one more test before fetching its data: Test 1 on 263 papers of 2026, which the corpus cannot hold since it ends in 2025. There learning to rank beats the walk by 0.036 nDCG@10, with a 95% interval of [0.011, 0.062]. On random hidden links cocitation is best. The walk and learning to rank lose there on the papers written up to 2020, likely because they favor what the newest papers cite. Small and large language models that rerank the same candidates do not beat learning to rank. The details are in the report and in [RESULTS.md](RESULTS.md).

The app follows the demo flow: search, save papers, get recommendations with their evidence, open a paper to inspect its link analysis and citations, explore the citation graph and read the dashboard.

## Run the app

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). The data snapshot and the trained models are in the repository. No GPU or API key is needed. The first start downloads the embedding model (133 MB, pinned to one revision) from Hugging Face; with `RESEARCHLENS_EMBEDDINGS=0`, or offline, the app searches by words only.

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

For cross-modal distillation, try the title *Cross-Modal Knowledge Distillation for Speech Large Language Models*. The app loads an additional [reading collection](data/reading_neighborhood.jsonl) of 12 papers and 17 sourced citation links. The 3,439-paper benchmark still uses `data/papers.jsonl`. Use `make install` to install the locked scikit-learn version before running the demo. For saved papers without any citation link, Automatic uses title and abstract similarity. When no paper of the collection cites a saved paper together with another paper, there is no cocitation evidence: Automatic keeps learning to rank, which still reads direct links and shared references, and says so. If the saved learner cannot start, Automatic uses P3 when there is cocitation evidence and title and abstract similarity otherwise.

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

Tran Quang Hung, Vu Thuong Tin, Chu Anh Duc and Dinh Quoc Bao. Instructor: Dr. Nguyễn Kiêm Hiếu.
