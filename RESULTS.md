# ResearchLens evaluation results

Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, `make results` rewrites this page. Corpus snapshot SHA-256: `d5441933d4b020494eb5c7a61574bf0d8fda285b12a2271a93726a3011d9d85b`.

## Main results

Test 1 keeps the papers up to 2020 and hides a third of the references of 219 later papers (826 hidden). Test 2 predicts the papers 250 authors cite for the first time after 2020 (1,899 targets). Test 3 hides 442 random citation links of 120 papers. Every method ranks through the recommend() function of the app. The time is the median per request, warm, in the server process.

| Method | Test 1 nDCG@10 | Hit@10 | Test 2 nDCG@10 | Hit@10 | Test 3 nDCG@10 | Hit@10 | Median ms |
|---|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.032 | 0.178 | 0.047 | 0.308 | 0.038 | 0.192 | n/a |
| Text similarity (TF-IDF) | 0.110 | 0.365 | 0.068 | 0.224 | 0.070 | 0.217 | n/a |
| Network closeness (PPR) | 0.121 | 0.365 | 0.047 | 0.228 | 0.174 | 0.533 | n/a |
| Cocitation | 0.173 | 0.525 | 0.099 | 0.396 | 0.305 | 0.750 | 0.7 |
| Hybrid (text + network) | 0.143 | 0.416 | 0.070 | 0.236 | 0.112 | 0.333 | 20.2 |
| Rank fusion | 0.207 | 0.580 | 0.113 | 0.420 | 0.259 | 0.708 | 20.8 |
| Decision model | 0.224 | 0.653 | 0.132 | 0.440 | 0.297 | 0.750 | 84.7 |
| Decision model + topic | 0.237 | 0.644 | 0.182 | 0.584 | 0.304 | 0.783 | 89.0 |

Precision@10 is the share of the ten suggestions that are hidden papers. MAP@10 averages, over tasks, the precision at each hit in the top ten divided by the number of hidden papers.

| Method | Test 1 P@10 | MAP@10 | Test 2 P@10 | MAP@10 | Test 3 P@10 | MAP@10 |
|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.018 | 0.012 | 0.034 | 0.017 | 0.022 | 0.015 |
| Text similarity (TF-IDF) | 0.044 | 0.065 | 0.040 | 0.034 | 0.027 | 0.043 |
| Network closeness (PPR) | 0.050 | 0.075 | 0.032 | 0.018 | 0.071 | 0.104 |
| Cocitation | 0.074 | 0.103 | 0.061 | 0.046 | 0.115 | 0.202 |
| Hybrid (text + network) | 0.056 | 0.089 | 0.042 | 0.036 | 0.043 | 0.067 |
| Rank fusion | 0.086 | 0.128 | 0.076 | 0.054 | 0.109 | 0.161 |
| Decision model | 0.097 | 0.134 | 0.081 | 0.067 | 0.118 | 0.189 |
| Decision model + topic | 0.100 | 0.149 | 0.122 | 0.089 | 0.120 | 0.193 |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [holdout_fusion.json](artifacts/holdout_fusion.json), [latency_recommend.json](artifacts/latency_recommend.json).

## Paired differences

Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). Bold intervals exclude zero.

| Comparison | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Rank fusion − hybrid | **+0.064 [0.042, 0.087]** | **+0.043 [0.024, 0.063]** | **+0.147 [0.115, 0.178]** |
| Rank fusion − cocitation | **+0.034 [0.016, 0.054]** | +0.015 [−0.001, 0.030] | **−0.046 [−0.083, −0.007]** |
| Decision model − rank fusion | +0.017 [−0.004, 0.038] | **+0.019 [0.004, 0.034]** | **+0.038 [0.001, 0.074]** |
| Decision model + topic − rank fusion | **+0.030 [0.006, 0.055]** | **+0.069 [0.051, 0.087]** | **+0.045 [0.005, 0.087]** |
| Cocitation − PPR | **+0.052 [0.029, 0.075]** | **+0.052 [0.035, 0.071]** | **+0.131 [0.082, 0.177]** |
| Cocitation − text similarity | **+0.063 [0.032, 0.095]** | **+0.030 [0.006, 0.055]** | **+0.235 [0.187, 0.284]** |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [holdout_fusion.json](artifacts/holdout_fusion.json).

## Test 1 at three cut years

nDCG@10 and paired differences.

|  | 2020 | 2021 | 2022 |
|---|---|---|---|
| Tasks | 219 | 152 | 96 |
| Hidden references | 826 | 627 | 431 |
| Papers, edges in the cut graph | 2,520, 7,881 | 2,791, 9,377 | 3,006, 10,573 |
| Cocitation | 0.173 | 0.202 | 0.153 |
| Hybrid (text + network) | 0.143 | 0.138 | 0.096 |
| Rank fusion | 0.207 | 0.209 | 0.156 |
| Decision model | 0.224 | 0.227 | 0.200 |
| Decision model + topic | 0.237 | 0.248 | 0.196 |
| Rank fusion − hybrid | **+0.064 [0.042, 0.087]** | **+0.071 [0.043, 0.100]** | **+0.060 [0.029, 0.091]** |
| Rank fusion − cocitation | **+0.034 [0.016, 0.054]** | +0.007 [−0.014, 0.029] | +0.003 [−0.020, 0.025] |
| Decision model − rank fusion | +0.017 [−0.004, 0.038] | +0.018 [−0.008, 0.043] | **+0.044 [0.014, 0.073]** |
| Decision model + topic − rank fusion | **+0.030 [0.006, 0.055]** | **+0.039 [0.010, 0.068]** | **+0.040 [0.010, 0.069]** |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [temporal_recovery_2021.json](artifacts/temporal_recovery_2021.json), [temporal_recovery_2022.json](artifacts/temporal_recovery_2022.json).

## Learners for the decision model

Same candidates, signals and 2,081 training tasks. Validation uses the 219 tasks of cut year 2018.

| Learner | Validation | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|
| Logistic regression | 0.212 | 0.227 | 0.138 | 0.278 |
| Gradient boosting, raw signals | 0.224 | 0.216 | 0.122 | 0.276 |
| Gradient boosting, raw signals and ranks (app) | 0.258 | 0.224 | 0.132 | 0.297 |
| XGBoost classifier | 0.262 | 0.239 | 0.131 | 0.307 |
| XGBoost, ranking objective | 0.250 | 0.237 | 0.137 | 0.304 |
| XGBoost classifier − app model |  | **+0.015 [0.002, 0.027]** | −0.002 [−0.010, 0.006] | +0.010 [−0.011, 0.031] |
| XGBoost, ranking objective − app model |  | +0.013 [−0.002, 0.028] | +0.005 [−0.007, 0.017] | +0.007 [−0.015, 0.030] |
| Logistic regression − app model |  | +0.003 [−0.015, 0.022] | +0.006 [−0.009, 0.022] | −0.019 [−0.055, 0.014] |

Source: [decision_learners.json](artifacts/decision_learners.json).

## Language models as rankers

Every ranker reorders the same candidates, the first 20 or 100 papers of rank fusion. The rule, fixed before the runs: a language model wins if its gain over the decision model has an interval above zero in at least two of the three tests. None did.

| Ranker | Candidates | Test 1 | Test 2 | Test 3 | Median time |
|---|---|---|---|---|---|
| Rank fusion order | 20 | 0.207 | 0.113 | 0.259 | 21 ms |
| Decision model | 20 | 0.219 | 0.131 | 0.293 | 85 ms |
| SLM Qwen2.5 0.5B | 20 | 0.148 | 0.078 | 0.155 | 3.48 s |
| SLM Qwen2.5 1.5B | 20 | 0.186 | 0.114 | 0.193 | 6.17 s |
| LLM GLM 5.3 Flash, text only | 20 | 0.204 | 0.122 | 0.250 | 110.61 s |
| LLM GLM 5.3 Flash + graph RAG | 20 | 0.202 | 0.127 | 0.303 | 221.95 s |
| Decision model | 100 | 0.229 | 0.130 | 0.296 | 85 ms |
| SLM Qwen2.5 0.5B | 100 | 0.067 | 0.040 | 0.075 | 14.00 s |
| SLM Qwen2.5 1.5B | 100 | 0.127 | 0.068 | 0.088 | 24.71 s |
| LLM GLM 5.3 Flash + graph RAG | 100 | 0.242 | 0.135 | 0.310 | 202.13 s |

| Difference in nDCG@10 | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| LLM text only (20) − decision model | −0.015 [−0.039, 0.011] | −0.010 [−0.025, 0.005] | **−0.044 [−0.089, −0.001]** |
| LLM + graph RAG (20) − decision model | −0.017 [−0.037, 0.002] | −0.004 [−0.016, 0.008] | +0.009 [−0.023, 0.040] |
| LLM + graph RAG (100) − decision model | +0.013 [−0.012, 0.036] | +0.006 [−0.011, 0.024] | +0.013 [−0.031, 0.051] |

Source: [slm_ranker.json](artifacts/slm_ranker.json), [slm_ranker_pool100.json](artifacts/slm_ranker_pool100.json), [llm_ranker.json](artifacts/llm_ranker.json), [llm_ranker_graph.json](artifacts/llm_ranker_graph.json), [llm_ranker_graph_pool100.json](artifacts/llm_ranker_graph_pool100.json).

## Test 4: a question before any paper is saved

Each of the 219 papers of Test 1 gives a question, its title, and the papers to find are all its references up to 2020. The validation year 2018, with 113 papers from 2019 and 2020, chose `bm25_embedding+cocitation@5` among 30 settings (nDCG@10 0.276, against 0.219 for the merged search). Merged minus BM25: **+0.020 [0.004, 0.036]**. Merged minus BM25 + PageRank: +0.009 [−0.008, 0.026]. Cocitation step minus merged: **+0.045 [0.034, 0.056]**.

| Retrieval | nDCG@10 | 95% interval | P@10 | MAP@10 | Median time |
|---|---|---|---|---|---|
| BM25 | 0.199 | [0.173, 0.225] | 0.153 | 0.084 | 8 ms |
| BM25 + PageRank, the old default | 0.210 | [0.185, 0.236] | 0.161 | 0.088 | 9 ms |
| Embedding | 0.173 | [0.152, 0.195] | 0.146 | 0.069 | 27 ms |
| BM25 + embedding, merged | 0.219 | [0.195, 0.245] | 0.164 | 0.093 | 30 ms |
| Merged, then cocitation from the 5 best hits | 0.264 | [0.238, 0.291] | 0.221 | 0.112 | 30 ms |

Answers of z-ai/glm-5.3-flash (reasoning effort low) to 50 of these questions, with the ten retrieved papers and without any. A paper counts as a hit when the paper of the question cites it in its full OpenAlex reference list. A name in parentheses at the end of a title the model gives, as in (TransE), is dropped before matching. RAG minus no retrieval, P@5: **+0.092 [0.020, 0.164]**. RAG minus the retrieved order: **+0.096 [0.032, 0.156]**.

| Measure | Value |
|---|---|
| Answers parsed | 48 of 50 |
| Sentences, quotes, quotes found word for word in the cited paper | 241, 294, 276 |
| Quotes that cite a number outside the ten papers | 0 |
| Quotes not found that cite a paper without an abstract | 12 |
| P@5 of the first five retrieved papers, of the model's picks with them, of the model's picks without them | 0.196, 0.292, 0.200 |
| Papers named without retrieval, with the exact title of a paper in the corpus or in Semantic Scholar, in the corpus | 250, 183, 101 |
| Median seconds per answer with and without retrieval | 5.0, 3.2 |

Source: [rag_retrieval.json](artifacts/rag_retrieval.json), [rag_answers.json](artifacts/rag_answers.json), [rag_answers_cache.jsonl](artifacts/rag_answers_cache.jsonl).

## Opinion mining of peer reviews

PeerRead ICLR 2017 reviews, 1,082 training, 123 development and 115 test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: 0.447.

| Method | Macro F1 | 95% interval | Accuracy |
|---|---|---|---|
| Majority label | 0.181 | [0.139, 0.222] | 0.374 |
| Aspect lexicon | 0.436 | [0.333, 0.528] | 0.443 |
| TF-IDF + logistic regression | 0.469 | [0.362, 0.552] | 0.461 |

## Reviewer score from the review text

The RMSE of the proposal, on the reviewer's score from 1 to 10. The penalty was chosen on the development reviews, where it reached RMSE 1.289. Ridge minus mean, RMSE: **−0.199 [−0.299, −0.073]**.

| Method | RMSE | 95% interval | MAE |
|---|---|---|---|
| Mean training score | 1.609 | [1.388, 1.823] | 1.371 |
| TF-IDF + ridge regression, penalty 0.3 | 1.409 | [1.225, 1.590] | 1.191 |

## Diversity on Test 3

| Ranker | nDCG@10 | Diversity | Corpus coverage |
|---|---|---|---|
| Hybrid | 0.112 | 0.406 | 8.46% |
| Hybrid + MMR, weight 0.15 | 0.130 | 0.501 | 9.93% |

## Search check on SciFact

300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). Embedding minus BM25: **+0.070 [0.031, 0.111]**. Merged minus BM25: **+0.046 [0.022, 0.069]**. Merged minus embedding: −0.024 [−0.055, 0.004]. Queries are embedded as they are: on the 809 train claims, nDCG@10 is 0.757 without the prefix of the model card and 0.748 with it.

| Scoring | nDCG@10 | 95% interval | MAP | ms per query |
|---|---|---|---|---|
| TF-IDF | 0.621 | [0.577, 0.665] | 0.571 | 3.8 |
| BM25 | 0.651 | [0.605, 0.697] | 0.616 | 3.4 |
| Embedding | 0.721 | [0.680, 0.763] | 0.686 | 64.8 |
| BM25 + embedding, merged | 0.697 | [0.654, 0.739] | 0.657 | 60.9 |

Source: [results.json](artifacts/results.json), [review_predictions.jsonl](artifacts/review_predictions.jsonl), [retrieval_per_query.jsonl](artifacts/retrieval_per_query.jsonl), [recommendation_per_paper.jsonl](artifacts/recommendation_per_paper.jsonl).

## Collection and citation graph

| Measure | Value |
|---|---|
| Papers in the corpus | 3,595 |
| With an abstract | 2,725 |
| Citation links inside the corpus | 13,481 |
| Papers without an internal link | 770 |
| PeerRead papers among them | 424 |
| Largest weakly connected component | 2,798 |
| Louvain communities, modularity | 787, 0.766 |
| Spearman, PageRank and citations inside the corpus | 0.963 |
| Spearman, PageRank and OpenAlex citation counts | 0.625 |
| Conference catalog papers, with an abstract | 132,114, 74,523 |
| Catalog search, median and 95th percentile ms | 37.8, 126.5 |
| Catalog URLs checked against robots.txt, disallowed | 391, 0 |

## Largest communities

Louvain uses the links only. Each community is named afterwards by the four terms with the highest mean TF-IDF weight over its papers.

| Papers | Terms | Paper with the highest PageRank |
|---|---|---|
| 424 | reinforcement, learning, deep, rl | Temporal credit assignment in reinforcement learning |
| 410 | graph, neural, networks, gnns | The Graph Neural Network Model |
| 378 | sentiment, analysis, opinion, twitter | Sentiment analysis |
| 375 | recommender, systems, recommendation, user | Application of Dimensionality Reduction in Recommender System: A Case Study |
| 340 | knowledge, graphs, graph, embedding | Knowledge Graph Embedding by Translating on Hyperplanes |
| 334 | language, large, models, llms | Large Language Models Are Zero-Shot Reasoners |

## HITS hubs and authorities

| Rank | Hub | Authority |
|---|---|---|
| 1 | A Survey on Knowledge Graphs: Representation, Acquisition, and Applications (2021) | Learning Entity and Relation Embeddings for Knowledge Graph Completion (2015) |
| 2 | A Survey of Knowledge Graph Reasoning on Graph Types: Static, Dynamic, and Multi-Modal (2024) | Knowledge Graph Embedding by Translating on Hyperplanes (2014) |
| 3 | Knowledge Graphs (2021) | Deep learning (2015) |
| 4 | A Survey on Knowledge Graph Embeddings for Link Prediction (2021) | Knowledge Graph Embedding via Dynamic Mapping Matrix (2015) |
| 5 | A Survey on Knowledge Graph Embedding: Approaches, Applications and Benchmarks (2020) | Toward the next generation of recommender systems: a survey of the state-of-the-art and possible extensions (2005) |

Source: [results.json](artifacts/results.json), [catalog_results.json](artifacts/catalog_results.json), [robots_audit.json](artifacts/robots_audit.json).

## arXiv crawl

Title phrase search in the arXiv API, five seconds between requests. A result counts only when the normalized titles are equal and the author lists share an author, with the same first initial and surname. The app shows the abstracts; the rankers in the tables above use the snapshot text.

| Measure | Value |
|---|---|
| Corpus papers searched by title | 1,013 |
| Check set: papers with a known arXiv identifier, matched, right identifier | 143, 141, 141 |
| Check set precision, recall | 1.000, 0.986 |
| Papers without an abstract, found on arXiv, abstracts filled | 870, 102, 102 |
| Not found: no result, only other titles, same title by other authors | 485, 231, 52 |
| Most common primary categories | cs.LG 112, cs.CL 36, cs.AI 26, cs.CV 13, cs.IR 12 |

Test 1 again with the arXiv abstracts filled in (102 papers), nDCG@10. The SPECTER vectors and the trained decision models stay as they are.

| Method | Snapshot | With arXiv abstracts | Difference |
|---|---|---|---|
| Popularity (PageRank) | 0.032 | 0.032 | +0.000 [0.000, 0.000] |
| Text similarity (TF-IDF) | 0.110 | 0.110 | +0.001 [−0.005, 0.006] |
| Network closeness (PPR) | 0.121 | 0.121 | +0.000 [0.000, 0.000] |
| Cocitation | 0.173 | 0.173 | +0.000 [0.000, 0.000] |
| Hybrid (text + network) | 0.143 | 0.143 | +0.000 [−0.004, 0.004] |
| Rank fusion | 0.207 | 0.211 | **+0.003 [0.000, 0.007]** |
| Decision model | 0.224 | 0.226 | +0.002 [−0.003, 0.007] |
| Decision model + topic | 0.237 | 0.240 | +0.002 [−0.004, 0.009] |

Source: [arxiv_crawl.json](artifacts/arxiv_crawl.json), [temporal_recovery_arxiv.json](artifacts/temporal_recovery_arxiv.json).
