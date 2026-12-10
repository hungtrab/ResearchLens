.PHONY: install run test collect citations reviews label-sheets hand-labels fresh arxiv conferences evaluate rankers figures results screenshots documents verify docker package clean

install:
	uv sync --frozen --extra dev
run:
	uv run uvicorn researchlens.api:app --host 127.0.0.1 --port 8765
test:
	uv run pytest -q --cov=researchlens --cov-report=term-missing

# Data collection from the web. Responses are cached, so a second run reads the cache.
collect:
	uv run python scripts/collect.py --per-topic 400
# Citation sentences from Semantic Scholar, about one request a second, so a first run takes about an hour, then their
# labels. The API license grants access and display, not sharing, so the repository holds only the results.
citations:
	uv run python -m scripts.collect_citations
	uv run python -m scripts.evaluate_citations
# Reviews of NeurIPS 2020, one page a second, so a first run takes about 40 minutes, then the test of the review
# rules fixed before the crawl, see scripts/evaluate_review_sections.py, and the checks of its labels that came after
# it. The proceedings state no license for the reviews, so the repository holds only the results.
reviews:
	uv run python -m scripts.crawl_neurips_reviews
	uv run python -m scripts.evaluate_review_sections
	uv run python -m scripts.check_review_labels
# Labels by hand under the protocol of scripts/hand_labels.py: draw the sheets, then score them once filled in.
label-sheets:
	uv run python -m scripts.hand_labels sheets
hand-labels:
	uv run python -m scripts.hand_labels score
# Papers of 2026 for the test fixed before they were fetched; see scripts/collect_fresh.py.
fresh:
	uv run python -m scripts.collect_fresh
conferences:
	uv run python scripts/crawl_conferences.py --from-year 2020 --to-year 2026
	uv run python -m scripts.check_robots
# About 1,000 title searches, five seconds apart, so the first run takes about 90 minutes.
arxiv:
	uv run python scripts/crawl_arxiv.py

# Offline evaluation. Every number in the report and slides comes from a file these steps write to artifacts/.
# The three tests run twice: the walk choice reads their tasks and the training their walk results, and the second
# run scores the trained model. If evaluate_walks chooses another setting, set it in researchlens/mining.py first.
evaluate:
	uv run python -m scripts.embed_corpus
	uv run python scripts/evaluate.py
	uv run python -m scripts.evaluate_random_split
	uv run python -m scripts.evaluate_temporal
	uv run python -m scripts.evaluate_author_next
	uv run python -m scripts.evaluate_walks
	uv run python -m scripts.train_ltr
	uv run python -m scripts.evaluate_random_split
	uv run python -m scripts.evaluate_temporal
	uv run python -m scripts.evaluate_author_next
	uv run python -m scripts.evaluate_temporal --cutoff 2021
	uv run python -m scripts.evaluate_temporal --cutoff 2022
	uv run python -m scripts.evaluate_temporal --with-arxiv
	uv run python -m scripts.evaluate_temporal --cutoff 2025 --later data/fresh_2026.jsonl
	uv run --with xgboost-cpu python -m scripts.train_ltr --compare-learners
	uv run python -m scripts.benchmark_recommend
	uv run python scripts/evaluate_catalog.py
	uv run python -m scripts.check_future_cociting
# Language models rerank the first 100 candidates of rank fusion: a local GGUF model for the SLM, and LLM_BASE_URL,
# LLM_API_KEY and LLM_MODEL for the LLM. Answers are cached, so a rerun with the same prompts makes no API call.
rankers:
	uv run --with llama-cpp-python python -m scripts.evaluate_slm_ranker --pool 100
	uv run python -m scripts.evaluate_llm_ranker --graph --pool 100

figures:
	uv run python -m scripts.figures
results:
	uv run python -m scripts.results_md
# Needs the app running on port 8765 (make run) and a Chromium for Playwright.
screenshots:
	uv run python -m scripts.screenshots
documents: figures
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -cd report/main.tex
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -cd slides/main.tex
	mkdir -p deliverables
	cp report/main.pdf deliverables/Group05_Finalreport.pdf
	cp slides/main.pdf deliverables/Group05_Slide.pdf
	test $$(pdfinfo deliverables/Group05_Finalreport.pdf | awk '/^Pages/ {print $$2}') -le 25
	test $$(pdfinfo deliverables/Group05_Slide.pdf | awk '/^Pages/ {print $$2}') -le 15
verify:
	uv run python -m scripts.verify_artifacts
docker:
	docker compose up -d --build app
package: documents
	uv run python scripts/package.py
clean:
	latexmk -c -cd report/main.tex
	latexmk -c -cd slides/main.tex
