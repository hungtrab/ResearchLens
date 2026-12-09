# ResearchLens evaluation results

Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, `make results` rewrites this page. Corpus snapshot SHA-256: `4174fc9b58be0f4d49cb629212c1270020e3c174643764271e98c728cd709ac8`.

## Main results

Test 1 keeps the papers up to 2020 and hides a third of the references of 219 later papers (826 hidden). Test 2 predicts the papers 250 authors cite for the first time after 2020 (1,899 targets). Test 3 hides 442 random citation links of 120 papers. Every method ranks through the recommend() function of the app. The time is the median per request, warm, in the server process.

| Method | Test 1 nDCG@10 | Hit@10 | Test 2 nDCG@10 | Hit@10 | Test 3 nDCG@10 | Hit@10 | Median ms |
|---|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.030 | 0.152 | 0.046 | 0.280 | 0.032 | 0.158 | 5.8 |
| Content (TF-IDF) | 0.088 | 0.304 | 0.048 | 0.207 | 0.063 | 0.183 | 5.3 |
| Personalized PageRank | 0.142 | 0.452 | 0.051 | 0.228 | 0.137 | 0.492 | 22.4 |
| Cocitation | 0.213 | 0.594 | 0.110 | 0.423 | 0.255 | 0.642 | 5.9 |
| Random walk (SALSA) | 0.235 | 0.682 | 0.132 | 0.459 | 0.283 | 0.675 | 5.6 |
| Hybrid (content + PPR) | 0.135 | 0.406 | 0.051 | 0.199 | 0.090 | 0.242 | 22.9 |
| Rank fusion | 0.229 | 0.650 | 0.112 | 0.419 | 0.224 | 0.650 | 24.5 |
| Learning to rank | 0.265 | 0.677 | 0.153 | 0.476 | 0.253 | 0.625 | 40.8 |

Precision@10 is the share of the ten suggestions that are hidden papers. MAP@10 averages, over tasks, the precision at each hit in the top ten divided by the number of hidden papers.

| Method | Test 1 P@10 | MAP@10 | Test 2 P@10 | MAP@10 | Test 3 P@10 | MAP@10 |
|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.016 | 0.012 | 0.030 | 0.017 | 0.018 | 0.014 |
| Content (TF-IDF) | 0.039 | 0.050 | 0.030 | 0.023 | 0.023 | 0.040 |
| Personalized PageRank | 0.061 | 0.083 | 0.035 | 0.021 | 0.065 | 0.075 |
| Cocitation | 0.086 | 0.132 | 0.069 | 0.052 | 0.104 | 0.166 |
| Random walk (SALSA) | 0.100 | 0.141 | 0.079 | 0.065 | 0.113 | 0.192 |
| Hybrid (content + PPR) | 0.055 | 0.083 | 0.030 | 0.027 | 0.028 | 0.058 |
| Rank fusion | 0.092 | 0.142 | 0.068 | 0.055 | 0.101 | 0.133 |
| Learning to rank | 0.107 | 0.166 | 0.088 | 0.085 | 0.101 | 0.173 |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [random_split.json](artifacts/random_split.json), [latency_recommend.json](artifacts/latency_recommend.json).

## Paired differences

Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). Bold intervals exclude zero.

| Comparison | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Random walk − cocitation | **+0.023 [0.006, 0.038]** | **+0.022 [0.011, 0.035]** | **+0.028 [0.006, 0.051]** |
| Cocitation − PPR | **+0.070 [0.046, 0.097]** | **+0.059 [0.043, 0.077]** | **+0.118 [0.078, 0.161]** |
| Cocitation − content | **+0.124 [0.092, 0.156]** | **+0.062 [0.038, 0.086]** | **+0.192 [0.138, 0.248]** |
| Rank fusion − hybrid | **+0.094 [0.070, 0.118]** | **+0.061 [0.041, 0.081]** | **+0.134 [0.097, 0.172]** |
| Rank fusion − cocitation | +0.017 [−0.005, 0.038] | +0.002 [−0.010, 0.015] | −0.031 [−0.066, 0.003] |
| Learning to rank − random walk | **+0.030 [0.006, 0.053]** | **+0.021 [0.004, 0.039]** | **−0.030 [−0.056, −0.002]** |
| Learning to rank − rank fusion | **+0.036 [0.010, 0.063]** | **+0.041 [0.023, 0.061]** | +0.029 [−0.007, 0.065] |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [random_split.json](artifacts/random_split.json).

## Choosing the walk

Random walks (P3, RP3beta, personalized SALSA), a linear item model (EASE), matrix factorization (iALS) and a graph filter (GF-CF) on the citation graph, where a citing paper is a user and the papers it cites are its items. Each setting ranks every candidate it scores above zero. The choice uses only the 235 validation tasks of cut year 2018. iALS and GF-CF show the best of their 48 and 24 settings on validation.

| Setting | Validation | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|
| Cocitation | 0.190 | 0.213 | 0.110 | 0.255 |
| P3 | 0.201 | 0.256 | 0.118 | 0.332 |
| RP3beta, beta 0.25 | 0.176 | 0.245 | 0.105 | 0.323 |
| RP3beta, beta 0.5 | 0.131 | 0.197 | 0.078 | 0.269 |
| Personalized SALSA, restart 0.5 | 0.205 | 0.245 | 0.123 | 0.312 |
| Personalized SALSA, restart 0.25 | 0.211 | 0.235 | 0.132 | 0.283 |
| EASE, lambda 5 | 0.173 | 0.247 | 0.096 | 0.337 |
| EASE, lambda 20 | 0.191 | 0.252 | 0.107 | 0.335 |
| EASE, lambda 100 | 0.203 | 0.240 | 0.112 | 0.313 |
| iALS, factors 64, lambda 100, alpha 40 | 0.203 | 0.229 | 0.120 | 0.303 |
| GF-CF, vectors 16, weight 1 | 0.198 | 0.237 | 0.123 | 0.289 |
| P3, half life 2 | 0.208 | 0.254 | 0.136 | 0.274 |
| P3, half life 4 | 0.204 | 0.254 | 0.132 | 0.298 |
| P3, half life 8 | 0.201 | 0.254 | 0.127 | 0.327 |

| Difference in nDCG@10 | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Chosen walk − cocitation | **+0.023 [0.006, 0.038]** | **+0.022 [0.011, 0.035]** | **+0.028 [0.006, 0.051]** |

Source: [walk_selection.json](artifacts/walk_selection.json).

## Test 1 at three cut years

nDCG@10 and paired differences.

|  | 2020 | 2021 | 2022 |
|---|---|---|---|
| Tasks | 217 | 156 | 96 |
| Hidden references | 812 | 637 | 432 |
| Papers, edges in the cut graph | 2,450, 8,007 | 2,711, 9,460 | 2,922, 10,651 |
| Cocitation | 0.213 | 0.232 | 0.164 |
| Random walk (SALSA) | 0.235 | 0.236 | 0.177 |
| Rank fusion | 0.229 | 0.232 | 0.157 |
| Learning to rank | 0.265 | 0.257 | 0.205 |
| Random walk − cocitation | **+0.023 [0.006, 0.038]** | +0.004 [−0.011, 0.019] | **+0.013 [0.002, 0.024]** |
| Learning to rank − random walk | **+0.030 [0.006, 0.053]** | +0.021 [−0.005, 0.045] | +0.028 [−0.003, 0.065] |
| Learning to rank − rank fusion | **+0.036 [0.010, 0.063]** | +0.025 [−0.006, 0.054] | **+0.048 [0.018, 0.082]** |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [temporal_recovery_2021.json](artifacts/temporal_recovery_2021.json), [temporal_recovery_2022.json](artifacts/temporal_recovery_2022.json).

## Learners for the learning to rank model

Same candidates, signals and 2,038 training tasks. Validation uses the 235 tasks of cut year 2018.

| Learner | Validation | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|
| Logistic regression | 0.248 | 0.259 | 0.163 | 0.244 |
| Gradient boosting, raw signals | 0.245 | 0.246 | 0.140 | 0.262 |
| Gradient boosting, with two embedding signals | 0.265 | 0.271 | 0.150 | 0.252 |
| Gradient boosting, raw signals and ranks (app) | 0.268 | 0.265 | 0.153 | 0.253 |
| XGBoost classifier | 0.250 | 0.256 | 0.158 | 0.248 |
| XGBoost, ranking objective | 0.261 | 0.264 | 0.155 | 0.257 |
| Gradient boosting, with two embedding signals − app model |  | +0.007 [−0.006, 0.020] | −0.003 [−0.014, 0.006] | −0.001 [−0.020, 0.019] |
| XGBoost classifier − app model |  | −0.008 [−0.021, 0.006] | +0.004 [−0.005, 0.014] | −0.006 [−0.022, 0.010] |
| XGBoost, ranking objective − app model |  | 0.000 [−0.016, 0.016] | +0.002 [−0.008, 0.012] | +0.004 [−0.013, 0.021] |
| Logistic regression − app model |  | −0.006 [−0.025, 0.014] | +0.010 [−0.002, 0.021] | −0.010 [−0.034, 0.013] |

Source: [ltr_learners.json](artifacts/ltr_learners.json).

## Language models as rankers

Every ranker reorders the same candidates, the first 100 papers of rank fusion. The rule, fixed before the runs: a language model wins if its gain over learning to rank has an interval above zero in at least two of the three tests. None did.

| Ranker | Test 1 | Test 2 | Test 3 | Median time |
|---|---|---|---|---|
| Rank fusion order | 0.229 | 0.112 | 0.224 | 24 ms |
| Learning to rank | 0.265 | 0.152 | 0.267 | 41 ms |
| SLM Qwen2.5 1.5B, one paper at a time | 0.120 | 0.059 | 0.102 | 29.31 s |
| LLM GLM 5.3 Flash, with citation evidence | 0.277 | 0.130 | 0.302 | 130.83 s |

| Difference in nDCG@10 | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| SLM − learning to rank | **−0.145 [−0.180, −0.109]** | **−0.092 [−0.119, −0.065]** | **−0.165 [−0.220, −0.112]** |
| LLM − learning to rank | +0.012 [−0.012, 0.035] | **−0.022 [−0.039, −0.006]** | **+0.035 [0.003, 0.067]** |

Source: [slm_ranker_pool100.json](artifacts/slm_ranker_pool100.json), [llm_ranker_graph_pool100.json](artifacts/llm_ranker_graph_pool100.json).

## Opinion mining of peer reviews

PeerRead ICLR 2017 reviews, 1,082 training, 123 development and 115 test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: 0.447; of the aspect rules, 0.436 with our lexicon and 0.322 with the lexicon of Hu and Liu (2004).

| Method | Macro F1 | 95% interval | Accuracy |
|---|---|---|---|
| Majority label | 0.181 | [0.143, 0.220] | 0.374 |
| Aspect rules, our lexicon | 0.443 | [0.348, 0.531] | 0.452 |
| Aspect rules, Hu and Liu lexicon | 0.382 | [0.280, 0.472] | 0.409 |
| TF-IDF + logistic regression | 0.469 | [0.369, 0.553] | 0.461 |

## Reviewer score from the review text

The RMSE of the proposal, on the reviewer's score from 1 to 10. The penalty was chosen on the development reviews, where it reached RMSE 1.289. Ridge minus mean, RMSE: **−0.199 [−0.306, −0.080]**.

| Method | RMSE | 95% interval | MAE |
|---|---|---|---|
| Mean training score | 1.609 | [1.406, 1.816] | 1.371 |
| TF-IDF + ridge regression, penalty 0.3 | 1.409 | [1.218, 1.593] | 1.191 |

## Diversity on Test 3

MMR reranks the best 150 papers; diversity is one minus the mean TF-IDF cosine between the ten papers of a list, and coverage the share of the corpus in at least one top ten.

| Ranker | MMR weight | nDCG@10 | Change from no MMR | Diversity | Corpus coverage |
|---|---|---|---|---|---|
| Random walk (SALSA) | 0 | 0.283 |  | 0.895 | 5.85% |
| Random walk (SALSA) | 0.15 | 0.290 | **+0.007 [0.002, 0.012]** | 0.907 | 5.97% |
| Random walk (SALSA) | 0.3 | 0.291 | **+0.008 [0.001, 0.015]** | 0.915 | 5.88% |
| Learning to rank | 0 | 0.253 |  | 0.884 | 7.71% |
| Learning to rank | 0.15 | 0.253 | 0.000 [−0.007, 0.007] | 0.898 | 7.74% |
| Learning to rank | 0.3 | 0.256 | +0.003 [−0.005, 0.011] | 0.914 | 7.77% |

## Search check on SciFact

300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). Embedding minus BM25: **+0.070 [0.031, 0.111]**. Merged minus BM25: **+0.046 [0.022, 0.070]**. Merged minus embedding: −0.024 [−0.055, 0.004]. Queries are embedded as they are: on the 809 train claims, nDCG@10 is 0.756 without the prefix of the model card and 0.748 with it.

| Scoring | nDCG@10 | 95% interval | MAP | ms per query |
|---|---|---|---|---|
| TF-IDF | 0.621 | [0.577, 0.665] | 0.571 | 3.8 |
| BM25 | 0.651 | [0.605, 0.697] | 0.616 | 3.4 |
| Embedding | 0.721 | [0.680, 0.763] | 0.686 | 57.5 |
| BM25 + embedding, merged | 0.697 | [0.655, 0.739] | 0.657 | 59.6 |

Source: [results.json](artifacts/results.json), [review_predictions.jsonl](artifacts/review_predictions.jsonl), [retrieval_per_query.jsonl](artifacts/retrieval_per_query.jsonl), [random_split.json](artifacts/random_split.json).

## Collection and citation graph

| Measure | Value |
|---|---|
| Papers in the corpus | 3,502 |
| With an abstract | 2,679 |
| Citation links inside the corpus | 13,557 |
| Papers without an internal link | 522 |
| PeerRead papers among them | 195 |
| Largest weakly connected component | 2,951 |
| Louvain communities, modularity | 544, 0.761 |
| Spearman, PageRank and citations inside the corpus | 0.948 |
| Spearman, PageRank and OpenAlex citation counts | 0.560 |
| Conference catalog papers, with an abstract | 132,097, 74,513 |
| Catalog search, median and 95th percentile ms | 47.3, 159.6 |
| Catalog URLs checked against robots.txt, disallowed | 391, 0 |

## Largest communities

Louvain uses the links only. Each community is named afterwards by the four terms with the highest mean TF-IDF weight over its papers.

| Papers | Terms | Paper with the highest PageRank |
|---|---|---|
| 474 | reinforcement, learning, deep, rl | Temporal credit assignment in reinforcement learning |
| 419 | graph, neural, networks, gnns | The Graph Neural Network Model |
| 385 | recommender, systems, information, recommendation | Application of Dimensionality Reduction in Recommender System: A Case Study |
| 372 | sentiment, analysis, twitter, opinion | Sentiment analysis |
| 341 | knowledge, graph, graphs, entities | Knowledge Graph Embedding by Translating on Hyperplanes |
| 333 | language, large, models, llms | Large Language Models Are Zero-Shot Reasoners |
| 287 | deep, learning, image, review | Deep learning |
| 247 | retrieval, information, language, ir | Introduction to Modern Information Retrieval |

## HITS hubs and authorities

| Rank | Hub | Authority |
|---|---|---|
| 1 | A Survey on Knowledge Graphs: Representation, Acquisition, and Applications (2021) | Deep learning (2015) |
| 2 | A Survey of Knowledge Graph Reasoning on Graph Types: Static, Dynamic, and Multi-Modal (2024) | Learning Entity and Relation Embeddings for Knowledge Graph Completion (2015) |
| 3 | Knowledge Graphs (2021) | Human-level control through deep reinforcement learning (2015) |
| 4 | A Survey on Knowledge Graph Embedding: Approaches, Applications and Benchmarks (2020) | The Graph Neural Network Model (2008) |
| 5 | A Survey on Knowledge Graph Embeddings for Link Prediction (2021) | Knowledge Graph Embedding by Translating on Hyperplanes (2014) |

Source: [results.json](artifacts/results.json), [catalog_results.json](artifacts/catalog_results.json), [robots_audit.json](artifacts/robots_audit.json).

## arXiv crawl

Title phrase search in the arXiv API, five seconds between requests. A result counts only when the normalized titles are equal and the author lists share an author, with the same first initial and surname. The app shows the abstracts; the rankers in the tables above use the snapshot text.

| Measure | Value |
|---|---|
| Corpus papers searched by title | 1,200 |
| Check set: papers with a known arXiv identifier, matched, right identifier | 377, 373, 373 |
| Check set precision, recall | 1.000, 0.989 |
| Papers without an abstract, found on arXiv, abstracts filled | 823, 98, 98 |
| Not found: no result, only other titles, same title by other authors | 474, 203, 48 |
| Most common primary categories | cs.LG 198, cs.CL 67, stat.ML 49, cs.CV 45, cs.AI 38 |

Test 1 again with the arXiv abstracts filled in (98 papers), nDCG@10. The embedding vectors and the trained learning to rank model stay as they are.

| Method | Snapshot | With arXiv abstracts | Difference |
|---|---|---|---|
| Popularity (PageRank) | 0.030 | 0.030 | 0.000 [0.000, 0.000] |
| Content (TF-IDF) | 0.088 | 0.089 | 0.000 [−0.005, 0.004] |
| Personalized PageRank | 0.142 | 0.142 | 0.000 [0.000, 0.000] |
| Cocitation | 0.213 | 0.213 | 0.000 [0.000, 0.000] |
| Random walk (SALSA) | 0.235 | 0.235 | 0.000 [0.000, 0.000] |
| Hybrid (content + PPR) | 0.135 | 0.136 | +0.001 [−0.002, 0.004] |
| Rank fusion | 0.229 | 0.229 | 0.000 [−0.003, 0.003] |
| Learning to rank | 0.265 | 0.258 | **−0.007 [−0.012, −0.002]** |

Source: [arxiv_crawl.json](artifacts/arxiv_crawl.json), [temporal_recovery_arxiv.json](artifacts/temporal_recovery_arxiv.json).
