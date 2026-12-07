.PHONY: install run test collect arxiv conferences evaluate rankers figures results screenshots documents verify docker package clean
TORCH = --with sentence-transformers --with torch --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

install:
	uv sync --frozen --extra dev
run:
	uv run uvicorn researchlens.api:app --host 127.0.0.1 --port 8765
test:
	uv run pytest -q --cov=researchlens --cov-report=term-missing

# Data collection from the web. Responses are cached, so a second run reads the cache.
collect:
	uv run python scripts/collect.py --per-topic 400
conferences:
	uv run python scripts/crawl_conferences.py --from-year 2020 --to-year 2026
	uv run python -m scripts.check_robots
# About 1,000 title searches, five seconds apart, so the first run takes about 90 minutes.
arxiv:
	uv run python scripts/crawl_arxiv.py

# Offline evaluation. Every number in the report and slides comes from a file these steps write to artifacts/.
evaluate:
	uv run python -m scripts.embed_corpus
	uv run python scripts/evaluate.py --tasks 120
	uv run python -m scripts.evaluate_holdout_fusion
	uv run python -m scripts.evaluate_temporal
	uv run python -m scripts.evaluate_author_next
	uv run $(TORCH) python scripts/embed_specter.py
	uv run python -m scripts.decision_model
	uv run python -m scripts.decision_model --query
	uv run python -m scripts.evaluate_temporal --cutoff 2021
	uv run python -m scripts.evaluate_temporal --cutoff 2022
	uv run python -m scripts.evaluate_temporal --with-arxiv
	uv run --with xgboost-cpu python -m scripts.decision_model --compare-learners
	uv run python -m scripts.benchmark_recommend
	uv run python scripts/evaluate_catalog.py
	uv run python scripts/check_future_witnesses.py
	uv run python -m scripts.evaluate_rag
# Language models: a local GGUF model for the SLM, and LLM_BASE_URL, LLM_API_KEY and LLM_MODEL for the LLM.
rankers:
	uv run --with llama-cpp-python python -m scripts.evaluate_slm_ranker
	uv run python -m scripts.evaluate_llm_ranker --graph
	uv run python -m scripts.evaluate_rag_answers

figures:
	uv run python -m scripts.figures
results:
	uv run python -m scripts.results_md
# Needs the app running on port 8765 (make run) and a Chromium for Playwright.
screenshots:
	uv run python -m scripts.screenshots
documents: figures
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -cd report/main.tex
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -cd report/progress.tex
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -cd slides/main.tex
	mkdir -p deliverables
	cp report/main.pdf deliverables/Group05_Finalreport.pdf
	cp report/progress.pdf deliverables/Group05_ProgressReport.pdf
	cp slides/main.pdf deliverables/Group05_Slide.pdf
	test $$(pdfinfo deliverables/Group05_Finalreport.pdf | awk '/^Pages/ {print $$2}') -le 25
	test $$(pdfinfo deliverables/Group05_Slide.pdf | awk '/^Pages/ {print $$2}') -le 15
verify:
	uv run python scripts/verify_artifacts.py
docker:
	docker compose up -d --build app
package: documents
	uv run python scripts/package.py
clean:
	latexmk -c -cd report/main.tex
	latexmk -c -cd report/progress.tex
	latexmk -c -cd slides/main.tex
