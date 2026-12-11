# ResearchLens demo fixes

## Recommendation case

Save [Cross-Modal Knowledge Distillation for Speech Large Language Models](https://arxiv.org/abs/2509.14930), then open **Recommendations**. With the original corpus, the paper had zero graph edges and the first two suggestions covered medical LLMs. The original top five had zero direct citation links to the seed.

The [reading collection](data/reading_neighborhood.jsonl) adds 12 papers and 17 directed bibliography links to the running app. Each edge records its source URL. The collection includes the focal paper's [published arXiv bibliography](https://arxiv.org/html/2509.14930v1#bib.bib12) and an ACL paper that [cites it and evaluates against knowledge distillation](https://aclanthology.org/2026.acl-long.857.pdf#page=12). App search, reading lists and the graph use this collection. The benchmark still reads the original snapshot of 3,439 papers.

The new top five for that single saved paper are DeSTA2.5-Audio, VoiceBench, Qwen2.5-Omni, Step-Audio 2 and EchoX. All five are cited by the saved paper. Open **Why this paper?** to see the citation direction and **See source** to verify the bibliography entry. Automatic uses title and abstract similarity with an explanatory message when none of the saved papers has a local citation link.

## Reported regressions

| Priority | Case | Fix and check |
|---|---|---|
| P0 | Search with embedding disabled | Automatic lets the API choose BM25. A failed search leaves the query and filters visible. Browser check with `RESEARCHLENS_EMBEDDINGS=0` covered default search, an explicit embedding error and recovery. |
| P0 | LTR artifact loads in a different scikit-learn version | Startup checks serialization compatibility and scores a sample. Use `make install` for the locked 1.9.1 demo environment. Automatic uses P3 for linked papers when LTR is unavailable. The UI keeps Ranking options after an explicit LTR request fails. |
| P1 | Save or remove a recommendation | The browser refreshes the saved list and count, then recomputes recommendations using the current library. The checked sequence was 3 → 4 → 3, with the saved paper disappearing from recommendations and returning when removed. |
| P1 | Clean clone has no conference catalog or citation sentences | The views show which snapshot is missing. `make verify` checks the available data and reports missing optional snapshots. The conference and citation sentence demo steps require data prepared on the presentation machine, as described in the [README](README.md#run-the-app). |
| P1 | Docker references a removed artifact | The image copies `random_split.json` and the new reading collection. Every COPY source is present in a clean build context. Docker build on this machine is unverified because the Docker daemon socket denies access. |

The local demo uses an ICML 2024 catalog sample and a citation-context sample for the GCN example. These samples support the corresponding browser steps. The full historical catalog and citation-context snapshots remain required for their exact artifact checks.

Verification passed on Chrome with the locked demo and in a separate instance running scikit-learn 1.7.2 with embedding disabled. `make test` passed all 489 tests. `make verify` passed the benchmark and reading collection checks and reported the missing optional data.
