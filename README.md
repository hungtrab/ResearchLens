# ResearchLens

Recommending what to read next from a library of saved papers. Group 5, IT4868E Web Mining, Hanoi University of Science and Technology, semester 2026.1.

- Final report: [deliverables/Group05_Finalreport.pdf](deliverables/Group05_Finalreport.pdf)
- Slides: [deliverables/Group05_Slide.pdf](deliverables/Group05_Slide.pdf)
- Progress report: [deliverables/Group05_ProgressReport.pdf](deliverables/Group05_ProgressReport.pdf)
- Evaluation results: [RESULTS.md](RESULTS.md)

![The library page with recommendations and their evidence](artifacts/screenshots/evidence.png)

## What it does

A student saves a few papers on a new topic. ResearchLens ranks the other papers of a collection gathered from the web and shows why each one is suggested: the papers that cite it together with a saved paper, its citation links to the library, and what peer reviewers wrote about it. A student who has saved nothing yet can type a question instead: the question is searched by words and by meaning, and cocitation from the five best results adds the papers cited together with them.

The project covers three parts of web mining.

- **Crawling.** A harvester for the OpenAlex API built the corpus of 3,595 papers with 13,481 citation links between them. A crawler for the arXiv API looks up the papers that came without an abstract. A crawler for the official paper lists of eight AI conferences built a catalog of 132,114 papers from 2020 to 2026. It reads robots.txt before it fetches from a site and skips the paths the file disallows.
- **Structure mining.** Citations are treated like hyperlinks: PageRank, personalized PageRank, HITS, Louvain communities and cocitation.
- **Content mining.** TF-IDF, BM25 and a small embedding model (bge-small-en-v1.5, run on the CPU) over titles and abstracts, author, venue and topic entities that filter the search, and opinion mining of 1,320 peer reviews from OpenReview (PeerRead ICLR 2017): a label for each review and a predicted reviewer score.

The recommenders go from single signals (popularity, text similarity, network closeness, cocitation) through fixed combinations (a hybrid and rank fusion) to a gradient boosting model trained on 2,081 tasks built from older years. Cocitation is the best single signal on all three tests. The learned model with a topic sentence beats rank fusion on all three, at 89 ms per request. The tests report nDCG@10, Hit@10 and the P@10 and MAP@10 of our proposal; RMSE measures the predicted reviewer score. For a question asked before anything is saved (Test 4), the merged search with cocitation from its five best results reaches nDCG@10 of 0.264, against 0.219 for the search alone. The details are in the report and in [RESULTS.md](RESULTS.md).

The app follows the demo flow of the proposal: search for "deep learning", open a paper, explore its citation neighborhood, save papers and get recommendations. A dashboard shows the data sources, the corpus, the named Louvain communities, the HITS hubs and authorities and the results of every test.

## Run the app

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). The data snapshot and the trained models are in the repository. No GPU or API key is needed. The first start downloads the embedding model for search by meaning (133 MB, pinned to one revision) from Hugging Face; with `RESEARCHLENS_EMBEDDINGS=0`, or offline, the app searches by words only. A written answer to a question needs an OpenAI-compatible language model, set through `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, and is off without them.

```bash
make install    # uv sync --frozen --extra dev
make run        # http://127.0.0.1:8765
```

Or with Docker:

```bash
docker compose up -d --build app    # http://127.0.0.1:8765, change the port with APP_PORT=8766
```

Saved libraries live in SQLite, in the named volume `researchlens-state` under Docker. A browser profile gets an anonymous cookie; there are no accounts.

The conference catalog (about 220 MB) is not in the repository. `make conferences` crawls it into `data/conferences/papers.jsonl`, then checks every URL it fetched against the robots.txt of its host and writes the result to `artifacts/robots_audit.json`. The app indexes the catalog on the next start. Without it the Conference library page is empty and everything else works.

## Reproduce the results

Every number in the report and the slides comes from a file in `artifacts/`, and `tests/test_report_numbers.py` checks that they match.

```bash
make evaluate   # all experiments except the language models, Test 4 included
make rankers    # language models: a local Qwen2.5 GGUF model, and LLM_BASE_URL, LLM_API_KEY, LLM_MODEL for the LLM
make figures    # figures in artifacts/figures/
make results    # rewrites RESULTS.md from artifacts/
make documents  # report, progress report and slides with XeLaTeX, copied to deliverables/
make test       # pytest with coverage
make verify     # data hashes, split disjointness and aggregate metrics
```

`make arxiv` runs the arXiv crawler. It waits five seconds between requests, as the API terms ask for at most one request every three seconds, so a first run takes about 90 minutes; later runs read the cache. `make collect` downloads the corpus again from OpenAlex. Responses are cached under `data/raw/`, and OpenAlex changes over time, so a fresh download can differ from the snapshot. `data/provenance.json` records the hash of the snapshot that every result was computed on.

## Repository layout

```text
researchlens/   FastAPI app: mining engine, recommenders, decision model, reviews, catalog, static pages
scripts/        collection, crawler, experiments, figures, RESULTS.md, screenshots, packaging
tests/          unit and API tests, and the check that the documents quote the result files
data/           corpus and review snapshot with provenance, catalog manifest
artifacts/      result files with per task rows, trained models, figures, screenshots
report/         LaTeX source of the final and progress reports
slides/         Beamer source with the HUST theme
deliverables/   PDF files for submission
```

## Data sources

- [OpenAlex](https://openalex.org): works and citations, CC0.
- [arXiv API](https://info.arxiv.org/help/api/): titles, abstracts and categories of the matched papers. arXiv offers this descriptive metadata under CC0 1.0.
- [PeerRead](https://github.com/allenai/PeerRead): ICLR 2017 papers and reviews from OpenReview, under the terms of its repository. The OpenReview API asks programs that are not logged in to pass a challenge, so we use this copy.
- Conference indexes: ICLR and NeurIPS virtual sites, PMLR, CVF Open Access, the ACL Anthology, OpenAlex for AAAI.
- [SciFact](https://github.com/allenai/scifact) through [BEIR](https://github.com/beir-cellar/beir): used to choose the scoring of the search box.
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) from Hugging Face, MIT License: the embedding model, in its ONNX export.
- [Semantic Scholar API](https://api.semanticscholar.org/api-docs/graph): title lookups that check whether the papers a language model names without retrieval exist.

Third party data keep their own terms. The HUST logos and slide theme belong to the university. The scrollbar styling of the app follows [evondevKit](https://github.com/evondev/evondevKit), MIT License, with its notice in [docs/third_party/evondevKit-LICENSE](docs/third_party/evondevKit-LICENSE).

## Team

Tran Quang Hung, Vu Thuong Tin, Chu Anh Duc and Dinh Quoc Bao. Instructor: Dr. Nguyễn Kiêm Hiếu.
