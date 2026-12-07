"""Embed every paper of the snapshot (title and abstract) with bge-small-en-v1.5 and save artifacts/bge.npz.

The app loads these vectors for search and embeds only papers that are not in the file, such as imported ones.
    uv run python -m scripts.embed_corpus
"""
import json
from pathlib import Path

from researchlens.embedding import document_vectors, save_vectors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/bge.npz"


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    vectors, embedded = document_vectors(papers, OUT)
    save_vectors(OUT, papers, vectors)
    print(f"{len(papers)} papers, {embedded} embedded now, saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
