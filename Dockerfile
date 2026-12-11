FROM python:3.11-slim
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY researchlens ./researchlens
# Download the embedding weights at build time so local search can use them offline.
ENV HF_HOME=/app/models
RUN python -c "from researchlens.embedding import embed; embed(['warm up'])"
ENV HF_HUB_OFFLINE=1
COPY data/papers.jsonl data/reviews.jsonl data/provenance.json data/arxiv.jsonl data/abstract_notes.json \
     data/review_sentence_labels.json data/reading_neighborhood.jsonl ./data/
# The crawled catalog (make conferences) is optional; without it the conference library page is empty.
COPY data/conferences/ ./data/conferences/
COPY artifacts/results.json artifacts/temporal_recovery.json artifacts/author_next.json artifacts/random_split.json \
     artifacts/bge.npz artifacts/ltr_model.pkl ./artifacts/
RUN useradd --create-home researchlens && mkdir -p /app/state && chown -R researchlens:researchlens /app/state
USER researchlens
ENV RESEARCHLENS_DB=/app/state/researchlens.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "researchlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
