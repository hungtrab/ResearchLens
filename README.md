# ResearchLens

Recommending what to read next from a library of saved papers. Group 5, IT4868E Web Mining, Hanoi University of Science and Technology, semester 2026.1.

- Final report: [deliverables/Group05_Finalreport.pdf](deliverables/Group05_Finalreport.pdf)
- Slides: [deliverables/Group05_Slide.pdf](deliverables/Group05_Slide.pdf)
- Progress report: [deliverables/Group05_ProgressReport.pdf](deliverables/Group05_ProgressReport.pdf)
- Evaluation results: [RESULTS.md](RESULTS.md)
- Demo fixes and checks: [FIXES.md](FIXES.md)

![What to read next, with the papers that cite each suggestion together with a saved paper](artifacts/screenshots/recommendations.png)

## What it does

A student saves a few papers on a topic. ResearchLens ranks the other papers of the corpus and shows why each one is suggested: the papers that cite it together with a saved paper, the sentence in which each of them cites it, and its citation links to the library. The paper view shows what citing papers say about a paper and, for a paper with peer reviews, what the reviewers wrote.

The project uses the three parts of the course.

- **Crawling.** A harvester for the OpenAlex API collected the 3,439 papers of the corpus around eight topic queries, together with the 427 ICLR 2017 papers of the PeerRead data set, which we downloaded and looked up on OpenAlex by title. The corpus has 13,358 citation links. A crawler for the arXiv API looks up the abstracts the corpus lacks; it follows the API terms, at most one request every five seconds. A crawler for the official paper lists of seven AI conferences, with AAAI added from OpenAlex, built a catalog of 132,097 papers from 2020 to 2026; it reads robots.txt first and skips the paths it disallows.
- **Link analysis.** Citations are treated like hyperlinks: PageRank, personalized PageRank, HITS, Louvain communities, cocitation and a random walk on the citation graph.
- **Content and opinion mining.** TF-IDF, BM25 and a small embedding model (bge-small-en-v1.5, run on the CPU) over titles and abstracts. Opinion mining of two sources: the sentences in which the papers of the graph cite each other, from the Semantic Scholar API, which a classifier trained on the hand labeled citation sentences of Athar (2011) labels positive, negative or objective; and 1,320 peer reviews first posted on OpenReview (PeerRead ICLR 2017), labeled critical, mixed or positive by the reviewer's score, with a predicted score and the sentences about novelty, soundness, evaluation, clarity and reproducibility.

The recommender reads the citation graph the way a recommender system reads user and item data: a citing paper is a user, and the papers it cites are its items. The default ranking is a learning to rank model, a logistic regression over nine signals of the graph and the text, trained on 2,006 tasks built from older snapshots of the graph. Gradient boosting and XGBoost scored no better on the validation year, so the app takes the simplest learner, whose weights can be read. One of its signals is a random walk from the saved papers, P3 (Cooper et al., 2014) with a time weight: it steps to a paper citing a saved paper, then to another paper that one cites, and a citing paper counts half for every two years of age. The walk was chosen on 1,216 tasks from the graph cut at each year from 2010 to 2018, never on the tests, among the random walks P3, RP3beta and personalized SALSA, the linear item model EASE, the matrix factorization iALS and the graph filter GF-CF.

| nDCG@10 | Test 1, temporal split | Test 2, author history | Test 3, random split |
|---|---|---|---|
| Cocitation | 0.212 | 0.110 | 0.289 |
| Random walk (P3, time weighted) | 0.256 | 0.135 | 0.236 |
| Learning to rank | 0.272 | 0.154 | 0.244 |

On the two tests that predict later citations, the walk beats cocitation and learning to rank is best, though its lead over the walk is beyond noise only on Test 2. Since these tests were read many times while we built the system, we published the protocol of one more test before fetching its data: Test 1 on 263 papers of 2026, which the corpus cannot hold since it ends in 2025. There learning to rank beats the walk by 0.042 nDCG@10, with a 95% interval of [0.016, 0.067]. On random hidden links cocitation is best. The walk and learning to rank lose there on the papers written up to 2020, likely because they favor what the newest papers cite. Small and large language models that rerank the same candidates do not beat learning to rank. For opinion mining, a classifier trained on the citation sentences that Athar labeled by hand reaches macro F1 0.541 on held out cited papers, within noise of his polar phrases at 0.483, and 76.8% of the suggestions in the tests have citation sentences, against 2.1% with peer reviews. As ranking signals their labels change nothing beyond noise, so the app shows them as evidence. The details are in the report and in [RESULTS.md](RESULTS.md).

The app follows the demo flow of the proposal: search, save papers, get recommendations with their evidence, open a paper with what citing papers say and its reviews, explore its citations and read the dashboard.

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

The conference catalog (about 220 MB) is collected with `make conferences` into `data/conferences/papers.jsonl`. The crawler then checks each fetched URL against robots.txt and writes the audit to `artifacts/robots_audit.json`. The app indexes the catalog on restart. The catalog and paper views show a message when their optional snapshots are missing. To demo citation sentences, prepare `data/citation_contexts.jsonl` on the presentation machine with `make citations`, then restart and open the demo paper before presenting.

For cross-modal distillation, try the title *Cross-Modal Knowledge Distillation for Speech Large Language Models*. The app loads an additional [reading collection](data/reading_neighborhood.jsonl) of 12 papers and 17 sourced citation links. The 3,439-paper benchmark still uses `data/papers.jsonl`. Use `make install` to install the locked scikit-learn version before running the demo. For saved papers without any citation link, Automatic uses title and abstract similarity. When no paper of the collection cites a saved paper together with another paper, there is no cocitation evidence: Automatic keeps learning to rank, which still reads direct links and shared references, and says so. If the saved learner cannot start, Automatic uses P3 when there is cocitation evidence and title and abstract similarity otherwise.

## Reproduce the results

Every number in the report and the slides comes from a file in `artifacts/`, and `tests/test_report_numbers.py` checks that they match.

```bash
make citations  # citation sentences from Semantic Scholar and their labels, about an hour; make evaluate needs them
make reviews    # NeurIPS 2020 reviews and the test of the review rules, about an hour
make evaluate   # all experiments except the language models
make rankers    # language models: a local Qwen2.5 GGUF model, and LLM_BASE_URL, LLM_API_KEY, LLM_MODEL for the LLM
make figures    # figures in artifacts/figures/
make results    # rewrites RESULTS.md from artifacts/
make documents  # report and slides with XeLaTeX, copied to deliverables/, at most 25 and 15 pages
make package    # the documents, then the submission ZIP in deliverables/; the ZIP is not committed
make test       # pytest with coverage
make verify     # data hashes, split disjointness and aggregate metrics
```

`make citations` fetches the citation sentences from Semantic Scholar into `data/citation_contexts.jsonl` and labels them. Its license grants access and display, not the right to share the data again, so they are not in the repository, and without them the app shows no citation sentences and the learner comparison of `make evaluate` stops. The first run takes about an hour. `make reviews` crawls the reviews that the NeurIPS 2020 proceedings publish for each paper into `data/neurips_reviews.jsonl`, one page a second, then runs the test of `scripts/evaluate_review_sections.py`, whose protocol was committed before the crawl, and the checks of `scripts/check_review_labels.py`, which came after it. Two checks need people, under the protocol of `scripts/hand_labels.py`, committed before anyone labeled a sentence. `make label-sheets` writes to `data/hand_labels/` 250 citation sentences of the corpus drawn from four strata by the labels of the app and of the polar phrases, for two members with 50 shared, 300 sentences of the NeurIPS test for one member, and a short guide, and keeps the key of the sheets apart in `data/hand_labels_key.json`. The citation sentences test three methods against the labels of the members: the classifier of the app, the polar phrases, and the classifier of the NeurIPS test, which learned its labels from the sections of reviews (Strengths positive, Weaknesses negative, Summary and Contributions objective) instead of from labels by hand. A method beats the app only if the 95% bootstrap interval of the app's macro F1 minus its own ends below zero; the app then switches to it. The rules on agreement between the members and on hiding a label are fixed in the same script, and the key of the draw is sealed by its SHA-256 hash. Once the label columns are filled in, `make hand-labels` scores them once into `artifacts/hand_labels.json`. The sheets hold texts from both sources, so they stay out of the repository. The proceedings state no license for the reviews, so they are not in the repository either, and without them the paper view shows no NeurIPS reviews. `make fresh` fetches the papers of 2026 for the last test. `make arxiv` runs the arXiv crawler. It waits five seconds between requests, as the API terms ask for at most one request every three seconds, so a first run takes about 90 minutes; later runs read the cache. `make collect` downloads the corpus again from OpenAlex. Responses are cached under `data/raw/`, and OpenAlex changes over time, so a fresh download can differ from the snapshot. `data/provenance.json` records the hash of the snapshot that every result was computed on.

## Status

`make verify` checks the benchmark, model signals and reading collection on a clean clone. Its output lists optional snapshots that were unavailable for verification. One check is still open: the labels by hand of `make label-sheets` have not been filled in yet, so `artifacts/hand_labels.json` does not exist and the report states no result for it. When the three sheets are filled in and saved as CSV under the same names, `make hand-labels` scores them, and the report, the slides and RESULTS.md take the result as the protocol prescribes.

## Repository layout

```text
researchlens/   FastAPI app: mining engine, recommenders, learning to rank, reviews, citation sentences, catalog, pages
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
- [Semantic Scholar](https://www.semanticscholar.org/product/api): the sentences in which the papers of the graph cite each other, under the Semantic Scholar API License Agreement; see Kinney et al., The Semantic Scholar Open Data Platform, 2023.
- [Citation sentiment corpus](http://web.archive.org/web/2019/http://cl.awaisathar.com/citation-sentiment-corpus/) of Athar (2011), in the copy of the Internet Archive that `make citations` downloads: 8,736 citation sentences of the ACL Anthology labeled by hand, used only to train and test the citation classifier and not shared again here.
- [PeerRead](https://github.com/allenai/PeerRead): ICLR 2017 papers and reviews from OpenReview, under the terms of its repository. The OpenReview API asks programs that are not logged in to pass a challenge, so we use this copy.
- [NeurIPS 2020 proceedings](https://proceedings.neurips.cc/paper_files/paper/2020): the review page of each paper, crawled for the test of the review rules and shown in the paper view, not shared again here.
- Conference indexes: ICLR and NeurIPS virtual sites, PMLR, CVF Open Access, the ACL Anthology, OpenAlex for AAAI.
- [SciFact](https://github.com/allenai/scifact) through [BEIR](https://github.com/beir-cellar/beir): used to choose the scoring of the search box.
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) from Hugging Face, MIT License: the embedding model, in its ONNX export.

Third party data keep their own terms. The HUST logos and slide theme belong to the university.

## Team

Tran Quang Hung, Vu Thuong Tin, Chu Anh Duc and Dinh Quoc Bao. Instructor: Dr. Nguyễn Kiêm Hiếu.
