# ResearchLens evaluation results

Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, `make results` rewrites this page. Corpus snapshot SHA-256: `d5441933d4b020494eb5c7a61574bf0d8fda285b12a2271a93726a3011d9d85b`.

## Main results

Test 1 keeps the papers up to 2020 and hides a third of the references of 219 later papers (826 hidden). Test 2 predicts the papers 250 authors cite for the first time after 2020 (1,899 targets). Test 3 hides 442 random citation links of 120 papers. The time is the median per request, warm, in the server process.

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

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [holdout_fusion.json](artifacts/holdout_fusion.json), [decision_model.json](artifacts/decision_model.json), [decision_query_model.json](artifacts/decision_query_model.json), [latency_recommend.json](artifacts/latency_recommend.json).

## Paired differences

Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). Bold intervals exclude zero.

| Comparison | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Rank fusion − hybrid | **+0.064 [0.042, 0.087]** | **+0.043 [0.024, 0.063]** | **+0.147 [0.115, 0.178]** |
| Rank fusion − cocitation | **+0.034 [0.016, 0.054]** | +0.015 [−0.001, 0.030] | **−0.046 [−0.083, −0.007]** |
| Decision model − rank fusion | +0.017 [−0.004, 0.038] | **+0.019 [0.004, 0.034]** | **+0.038 [0.001, 0.074]** |
| Decision model + topic − rank fusion | **+0.030 [0.006, 0.055]** | **+0.069 [0.051, 0.087]** | **+0.045 [0.005, 0.087]** |
| Cocitation − PPR | **+0.052 [0.029, 0.075]** |  |  |
| Cocitation − text similarity |  | **+0.030 [0.006, 0.055]** |  |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [holdout_fusion.json](artifacts/holdout_fusion.json), [decision_model.json](artifacts/decision_model.json), [decision_query_model.json](artifacts/decision_query_model.json).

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

## Opinion mining of peer reviews

PeerRead ICLR 2017 reviews, 1,082 training, 123 development and 115 test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: 0.447.

| Method | Macro F1 | 95% interval | Accuracy |
|---|---|---|---|
| Majority label | 0.181 | [0.139, 0.222] | 0.374 |
| Aspect lexicon | 0.436 | [0.333, 0.528] | 0.443 |
| TF-IDF + logistic regression | 0.469 | [0.362, 0.552] | 0.461 |

## Diversity on Test 3

| Ranker | nDCG@10 | Diversity | Corpus coverage |
|---|---|---|---|
| Hybrid | 0.112 | 0.406 | 8.46% |
| Hybrid + MMR, weight 0.15 | 0.130 | 0.501 | 9.93% |

## Search check on SciFact

300 test claims over 5,183 abstracts.

| Scoring | nDCG@10 | 95% interval | MAP |
|---|---|---|---|
| BM25 | 0.651 | [0.605, 0.697] | 0.616 |
| TF-IDF | 0.621 | [0.577, 0.665] | 0.571 |

Source: [results.json](artifacts/results.json), [review_predictions.jsonl](artifacts/review_predictions.jsonl), [retrieval_per_query.jsonl](artifacts/retrieval_per_query.jsonl), [recommendation_per_paper.jsonl](artifacts/recommendation_per_paper.jsonl).

## Collection and citation graph

| Measure | Value |
|---|---|
| Papers in the corpus | 3,595 |
| With an abstract | 2,725 |
| Citation links inside the corpus | 13,481 |
| Papers without an internal link | 770 |
| Largest weakly connected component | 2,798 |
| Louvain communities, modularity | 787, 0.766 |
| Spearman, PageRank and citations inside the corpus | 0.963 |
| Spearman, PageRank and OpenAlex citation counts | 0.625 |
| Conference catalog papers, with an abstract | 129,596, 94,691 |
| Catalog search, median and 95th percentile ms | 44.2, 153.2 |

Source: [results.json](artifacts/results.json), [catalog_results.json](artifacts/catalog_results.json).
