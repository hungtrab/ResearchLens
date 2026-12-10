# ResearchLens evaluation results

Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, `make results` rewrites this page. Corpus snapshot SHA-256: `e0c069992ff29d2497f5e8693f51cd7ca19d643e1f589bc712f88822b198018c`.

## Main results

Test 1 keeps the papers up to 2020 and hides a third of the references of 214 later papers (782 hidden). Test 2 predicts the papers 245 authors cite for the first time after 2020 (1,804 targets). Test 3 hides 434 random citation links of 120 papers. Every method ranks through the recommend() function of the app. The time is the median per request, warm, in the server process, at a one minute load average of 2.7.

| Method | Test 1 nDCG@10 | Hit@10 | Test 2 nDCG@10 | Hit@10 | Test 3 nDCG@10 | Hit@10 | Median ms |
|---|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.030 | 0.154 | 0.046 | 0.282 | 0.042 | 0.200 | 3.4 |
| Content (TF-IDF) | 0.089 | 0.304 | 0.047 | 0.204 | 0.046 | 0.167 | 3.2 |
| Personalized PageRank | 0.141 | 0.453 | 0.050 | 0.224 | 0.171 | 0.542 | 17.0 |
| Cocitation | 0.212 | 0.593 | 0.110 | 0.420 | 0.289 | 0.717 | 3.3 |
| Random walk (P3, time weighted) | 0.256 | 0.682 | 0.135 | 0.449 | 0.236 | 0.658 | 3.5 |
| Hybrid (content + PPR) | 0.138 | 0.411 | 0.050 | 0.196 | 0.068 | 0.242 | 16.8 |
| Rank fusion | 0.230 | 0.645 | 0.115 | 0.416 | 0.262 | 0.733 | 18.8 |
| Learning to rank | 0.272 | 0.715 | 0.154 | 0.469 | 0.244 | 0.658 | 23.6 |

Precision@10 is the share of the ten suggestions that are hidden papers. MAP@10 averages, over tasks, the precision at each hit in the top ten divided by the number of hidden papers.

| Method | Test 1 P@10 | MAP@10 | Test 2 P@10 | MAP@10 | Test 3 P@10 | MAP@10 |
|---|---|---|---|---|---|---|
| Popularity (PageRank) | 0.016 | 0.012 | 0.031 | 0.017 | 0.023 | 0.018 |
| Content (TF-IDF) | 0.040 | 0.051 | 0.028 | 0.022 | 0.022 | 0.026 |
| Personalized PageRank | 0.059 | 0.083 | 0.034 | 0.021 | 0.077 | 0.095 |
| Cocitation | 0.085 | 0.132 | 0.069 | 0.052 | 0.111 | 0.190 |
| Random walk (P3, time weighted) | 0.106 | 0.162 | 0.083 | 0.066 | 0.098 | 0.146 |
| Hybrid (content + PPR) | 0.056 | 0.085 | 0.029 | 0.027 | 0.031 | 0.039 |
| Rank fusion | 0.090 | 0.144 | 0.069 | 0.058 | 0.110 | 0.162 |
| Learning to rank | 0.106 | 0.175 | 0.093 | 0.080 | 0.100 | 0.155 |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [random_split.json](artifacts/random_split.json), [latency_recommend.json](artifacts/latency_recommend.json).

## Paired differences

Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). Bold intervals exclude zero.

| Comparison | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Random walk − cocitation | **+0.044 [0.019, 0.070]** | **+0.025 [0.009, 0.042]** | **−0.053 [−0.084, −0.025]** |
| Cocitation − PPR | **+0.071 [0.044, 0.096]** | **+0.061 [0.045, 0.079]** | **+0.118 [0.077, 0.159]** |
| Cocitation − content | **+0.122 [0.090, 0.153]** | **+0.064 [0.040, 0.088]** | **+0.243 [0.199, 0.288]** |
| Rank fusion − hybrid | **+0.092 [0.067, 0.118]** | **+0.065 [0.044, 0.087]** | **+0.194 [0.163, 0.227]** |
| Rank fusion − cocitation | +0.018 [−0.003, 0.040] | +0.005 [−0.008, 0.017] | −0.027 [−0.060, 0.007] |
| Learning to rank − random walk | +0.016 [−0.006, 0.039] | **+0.018 [0.005, 0.033]** | +0.008 [−0.025, 0.042] |
| Learning to rank − rank fusion | **+0.042 [0.022, 0.063]** | **+0.038 [0.025, 0.053]** | −0.018 [−0.053, 0.017] |

Test 3 split by the publication year of the paper whose links are hidden, nDCG@10.

| Tasks of Test 3 | Tasks | Cocitation | Random walk | Learning to rank | Walk − cocitation | Learning to rank − cocitation |
|---|---|---|---|---|---|---|
| Paper up to 2020 | 64 | 0.330 | 0.227 | 0.249 | **−0.103 [−0.146, −0.064]** | **−0.081 [−0.126, −0.034]** |
| Paper after 2020 | 56 | 0.243 | 0.247 | 0.238 | +0.004 [−0.034, 0.040] | −0.005 [−0.053, 0.043] |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [author_next.json](artifacts/author_next.json), [random_split.json](artifacts/random_split.json).

## Choosing the walk

Random walks (P3, RP3beta, personalized SALSA, P3 with a time weight), a linear item model (EASE), matrix factorization (iALS) and a graph filter (GF-CF) on the citation graph, where a citing paper is a user and the papers it cites are its items. Each setting ranks every candidate it scores above zero. The choice uses only the 1,216 tasks of the cut years 2010 to 2018, 43 to 233 per year, built like the training tasks of learning to rank, from 651 citing papers and authors. Selection is the mean nDCG@10 over them, and the difference is from the chosen P3, half life 2, with a paired bootstrap that resamples whole citing papers and authors. iALS and GF-CF show the best of their 60 and 24 settings by selection. iALS tried every combination of factors 32, 64 or 128, lambda 1, 10, 100 or 1000 and alpha 1, 10, 40, 100 or 400, and GF-CF every combination of vectors 8, 16, 32, 64, 128 or 256 and weight 0.3, 1, 3 or 10. The list below gives the selection score of each.

| Setting | Selection | Difference | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|---|
| Cocitation | 0.222 | **−0.029 [−0.041, −0.017]** | 0.212 | 0.110 | 0.289 |
| P3 | 0.236 | **−0.014 [−0.021, −0.008]** | 0.257 | 0.118 | 0.320 |
| RP3beta, beta 0.25 | 0.216 | **−0.035 [−0.043, −0.027]** | 0.247 | 0.105 | 0.317 |
| RP3beta, beta 0.5 | 0.166 | **−0.084 [−0.096, −0.073]** | 0.199 | 0.076 | 0.239 |
| Personalized SALSA, restart 0.5 | 0.240 | **−0.011 [−0.019, −0.004]** | 0.245 | 0.123 | 0.319 |
| Personalized SALSA, restart 0.25 | 0.240 | **−0.011 [−0.020, −0.001]** | 0.235 | 0.133 | 0.315 |
| Personalized SALSA, restart 0.1 | 0.235 | **−0.016 [−0.026, −0.006]** | 0.217 | 0.135 | 0.291 |
| EASE, lambda 5 | 0.208 | **−0.043 [−0.054, −0.032]** | 0.247 | 0.095 | 0.310 |
| EASE, lambda 20 | 0.227 | **−0.024 [−0.034, −0.015]** | 0.252 | 0.107 | 0.332 |
| EASE, lambda 100 | 0.235 | **−0.016 [−0.026, −0.006]** | 0.239 | 0.112 | 0.322 |
| EASE, lambda 500 | 0.234 | **−0.017 [−0.028, −0.006]** | 0.228 | 0.110 | 0.309 |
| iALS, factors 128, lambda 100, alpha 100 | 0.234 | **−0.017 [−0.028, −0.007]** | 0.236 | 0.101 | 0.335 |
| GF-CF, vectors 16, weight 1 | 0.238 | **−0.013 [−0.022, −0.004]** | 0.237 | 0.123 | 0.308 |
| P3, half life 1 | 0.248 | −0.003 [−0.007, 0.000] | 0.252 | 0.140 | 0.191 |
| P3, half life 2 | 0.251 | 0.000 [0.000, 0.000] | 0.256 | 0.135 | 0.236 |
| P3, half life 4 | 0.248 | −0.003 [−0.006, 0.000] | 0.253 | 0.131 | 0.289 |
| P3, half life 8 | 0.245 | **−0.006 [−0.011, −0.001]** | 0.255 | 0.127 | 0.311 |

| Difference in nDCG@10 | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Chosen walk − cocitation | **+0.044 [0.019, 0.070]** | **+0.025 [0.009, 0.042]** | **−0.053 [−0.084, −0.025]** |

<details><summary>Every setting of iALS and GF-CF</summary>

| Setting | Selection |
|---|---|
| iALS, factors 128, lambda 100, alpha 100 | 0.234 |
| iALS, factors 32, lambda 100, alpha 100 | 0.233 |
| iALS, factors 64, lambda 100, alpha 100 | 0.233 |
| iALS, factors 128, lambda 100, alpha 40 | 0.229 |
| iALS, factors 64, lambda 100, alpha 40 | 0.229 |
| iALS, factors 32, lambda 100, alpha 40 | 0.228 |
| iALS, factors 64, lambda 10, alpha 1 | 0.221 |
| iALS, factors 128, lambda 10, alpha 1 | 0.221 |
| iALS, factors 32, lambda 10, alpha 1 | 0.220 |
| iALS, factors 128, lambda 1000, alpha 400 | 0.214 |
| iALS, factors 32, lambda 10, alpha 10 | 0.214 |
| iALS, factors 64, lambda 1000, alpha 400 | 0.212 |
| iALS, factors 64, lambda 100, alpha 400 | 0.211 |
| iALS, factors 32, lambda 1000, alpha 400 | 0.211 |
| iALS, factors 32, lambda 100, alpha 400 | 0.210 |
| iALS, factors 64, lambda 10, alpha 10 | 0.210 |
| iALS, factors 128, lambda 100, alpha 400 | 0.210 |
| iALS, factors 32, lambda 10, alpha 40 | 0.202 |
| iALS, factors 128, lambda 10, alpha 10 | 0.201 |
| iALS, factors 32, lambda 1, alpha 10 | 0.197 |
| iALS, factors 64, lambda 10, alpha 40 | 0.191 |
| iALS, factors 32, lambda 1, alpha 40 | 0.184 |
| iALS, factors 32, lambda 10, alpha 100 | 0.184 |
| iALS, factors 32, lambda 1, alpha 1 | 0.183 |
| iALS, factors 128, lambda 10, alpha 40 | 0.180 |
| iALS, factors 64, lambda 1, alpha 10 | 0.179 |
| iALS, factors 64, lambda 10, alpha 100 | 0.175 |
| iALS, factors 32, lambda 1, alpha 100 | 0.171 |
| iALS, factors 64, lambda 1, alpha 1 | 0.170 |
| iALS, factors 64, lambda 1, alpha 40 | 0.165 |
| iALS, factors 128, lambda 10, alpha 100 | 0.161 |
| iALS, factors 32, lambda 10, alpha 400 | 0.158 |
| iALS, factors 64, lambda 1, alpha 100 | 0.154 |
| iALS, factors 128, lambda 100, alpha 10 | 0.152 |
| iALS, factors 64, lambda 100, alpha 10 | 0.151 |
| iALS, factors 32, lambda 1, alpha 400 | 0.151 |
| iALS, factors 32, lambda 100, alpha 10 | 0.150 |
| iALS, factors 64, lambda 10, alpha 400 | 0.147 |
| iALS, factors 128, lambda 1000, alpha 100 | 0.141 |
| iALS, factors 128, lambda 1, alpha 1 | 0.140 |
| iALS, factors 128, lambda 1, alpha 10 | 0.139 |
| iALS, factors 32, lambda 1000, alpha 100 | 0.138 |
| iALS, factors 64, lambda 1000, alpha 100 | 0.137 |
| iALS, factors 64, lambda 1, alpha 400 | 0.136 |
| iALS, factors 128, lambda 10, alpha 400 | 0.132 |
| iALS, factors 128, lambda 1, alpha 40 | 0.128 |
| iALS, factors 128, lambda 1, alpha 100 | 0.123 |
| iALS, factors 128, lambda 1, alpha 400 | 0.118 |
| iALS, factors 64, lambda 100, alpha 1 | 0.084 |
| iALS, factors 64, lambda 1000, alpha 1 | 0.084 |
| iALS, factors 64, lambda 1000, alpha 10 | 0.084 |
| iALS, factors 64, lambda 1000, alpha 40 | 0.084 |
| iALS, factors 128, lambda 100, alpha 1 | 0.084 |
| iALS, factors 128, lambda 1000, alpha 1 | 0.084 |
| iALS, factors 128, lambda 1000, alpha 10 | 0.084 |
| iALS, factors 128, lambda 1000, alpha 40 | 0.084 |
| iALS, factors 32, lambda 100, alpha 1 | 0.084 |
| iALS, factors 32, lambda 1000, alpha 1 | 0.084 |
| iALS, factors 32, lambda 1000, alpha 10 | 0.084 |
| iALS, factors 32, lambda 1000, alpha 40 | 0.084 |
| GF-CF, vectors 16, weight 1 | 0.238 |
| GF-CF, vectors 32, weight 1 | 0.237 |
| GF-CF, vectors 32, weight 3 | 0.236 |
| GF-CF, vectors 32, weight 10 | 0.234 |
| GF-CF, vectors 16, weight 0.3 | 0.233 |
| GF-CF, vectors 32, weight 0.3 | 0.232 |
| GF-CF, vectors 8, weight 1 | 0.232 |
| GF-CF, vectors 64, weight 3 | 0.230 |
| GF-CF, vectors 64, weight 1 | 0.230 |
| GF-CF, vectors 16, weight 3 | 0.229 |
| GF-CF, vectors 64, weight 10 | 0.228 |
| GF-CF, vectors 8, weight 0.3 | 0.227 |
| GF-CF, vectors 64, weight 0.3 | 0.225 |
| GF-CF, vectors 16, weight 10 | 0.224 |
| GF-CF, vectors 8, weight 3 | 0.221 |
| GF-CF, vectors 8, weight 10 | 0.210 |
| GF-CF, vectors 128, weight 0.3 | 0.208 |
| GF-CF, vectors 128, weight 1 | 0.208 |
| GF-CF, vectors 128, weight 3 | 0.204 |
| GF-CF, vectors 128, weight 10 | 0.201 |
| GF-CF, vectors 256, weight 0.3 | 0.188 |
| GF-CF, vectors 256, weight 1 | 0.178 |
| GF-CF, vectors 256, weight 3 | 0.167 |
| GF-CF, vectors 256, weight 10 | 0.158 |

</details>

Source: [walk_selection.json](artifacts/walk_selection.json).

## Test 1 at three cut years

nDCG@10 and paired differences.

|  | 2020 | 2021 | 2022 |
|---|---|---|---|
| Tasks | 214 | 153 | 93 |
| Hidden references | 782 | 607 | 399 |
| Papers, edges in the cut graph | 2,403, 7,933 | 2,658, 9,374 | 2,864, 10,562 |
| Cocitation | 0.212 | 0.233 | 0.163 |
| Random walk (P3, time weighted) | 0.256 | 0.241 | 0.196 |
| Rank fusion | 0.230 | 0.238 | 0.162 |
| Learning to rank | 0.272 | 0.273 | 0.221 |
| Random walk − cocitation | **+0.044 [0.019, 0.070]** | +0.007 [−0.018, 0.034] | **+0.033 [0.003, 0.066]** |
| Learning to rank − random walk | +0.016 [−0.006, 0.039] | **+0.033 [0.005, 0.063]** | +0.024 [−0.008, 0.056] |
| Learning to rank − rank fusion | **+0.042 [0.022, 0.063]** | **+0.035 [0.008, 0.064]** | **+0.058 [0.027, 0.091]** |

Source: [temporal_recovery.json](artifacts/temporal_recovery.json), [temporal_recovery_2021.json](artifacts/temporal_recovery_2021.json), [temporal_recovery_2022.json](artifacts/temporal_recovery_2022.json).

## Test 1 on papers of 2026

The protocol was fixed and published in scripts/collect_fresh.py before any of these papers was fetched, and the test ran once. OpenAlex sampled 4,680 works of 2026 that cite the corpus. The 263 that cite at least six corpus papers give the tasks, with 696 hidden references, and the graph is the whole corpus, which ends in 2025.

| Method | nDCG@10 | Hit@10 | P@10 | MAP@10 |
|---|---|---|---|---|
| Popularity (PageRank) | 0.028 | 0.099 | 0.010 | 0.015 |
| Content (TF-IDF) | 0.052 | 0.179 | 0.020 | 0.030 |
| Personalized PageRank | 0.112 | 0.369 | 0.043 | 0.062 |
| Cocitation | 0.201 | 0.510 | 0.067 | 0.133 |
| Random walk (P3, time weighted) | 0.195 | 0.517 | 0.068 | 0.125 |
| Hybrid (content + PPR) | 0.085 | 0.255 | 0.029 | 0.052 |
| Rank fusion | 0.197 | 0.532 | 0.070 | 0.123 |
| Learning to rank | 0.236 | 0.601 | 0.082 | 0.152 |

| Paired difference in nDCG@10 | Mean [95% interval] |
|---|---|
| Random walk − cocitation | −0.006 [−0.030, 0.017] |
| Learning to rank − random walk | **+0.042 [0.016, 0.067]** |
| Learning to rank − rank fusion | **+0.039 [0.015, 0.063]** |

Source: [temporal_recovery_fresh_2026.json](artifacts/temporal_recovery_fresh_2026.json).

## Learners for the learning to rank model

Same candidates, signals and 2,006 training tasks. Validation uses the 233 tasks of cut year 2018, scored by models trained on the cut years 2010 to 2016, so that no citing paper is on both sides, and a hidden paper outside the candidates counts as missed, as in the tests. Gradient boosting and both XGBoost models are within noise of logistic regression there, so the app takes the simplest, logistic regression. The last three rows change its inputs; the sentiment signals count the positive and negative citation sentences about a candidate, an ablation we fixed before the sentences had labels. Every model is then refit on all cut years for the tests.

| Learner | Validation | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|
| Logistic regression (app) | 0.238 | 0.272 | 0.154 | 0.244 |
| Gradient boosting | 0.237 | 0.263 | 0.149 | 0.231 |
| XGBoost classifier | 0.231 | 0.262 | 0.146 | 0.226 |
| XGBoost, ranking objective | 0.233 | 0.276 | 0.145 | 0.254 |
| Logistic regression, without the ranks | 0.227 | 0.272 | 0.139 | 0.291 |
| Logistic regression, with two embedding signals | 0.240 | 0.272 | 0.171 | 0.242 |
| Logistic regression, with two sentiment signals | 0.239 | 0.266 | 0.152 | 0.249 |
| Walk score alone | 0.212 |  |  |  |
| Gradient boosting − app model | 0.000 [−0.014, 0.014] | −0.009 [−0.026, 0.007] | −0.005 [−0.016, 0.007] | −0.013 [−0.038, 0.010] |
| XGBoost classifier − app model | −0.007 [−0.021, 0.008] | −0.010 [−0.029, 0.008] | −0.008 [−0.019, 0.004] | −0.018 [−0.044, 0.007] |
| XGBoost, ranking objective − app model | −0.004 [−0.016, 0.008] | +0.004 [−0.013, 0.021] | −0.009 [−0.019, 0.002] | +0.010 [−0.015, 0.035] |
| Logistic regression, without the ranks − app model | **−0.011 [−0.021, −0.001]** | 0.000 [−0.013, 0.014] | **−0.015 [−0.024, −0.006]** | **+0.047 [0.025, 0.071]** |
| Logistic regression, with two embedding signals − app model | +0.002 [−0.009, 0.013] | 0.000 [−0.010, 0.010] | **+0.017 [0.008, 0.027]** | −0.002 [−0.020, 0.017] |
| Logistic regression, with two sentiment signals − app model | +0.002 [−0.005, 0.008] | −0.006 [−0.017, 0.004] | −0.002 [−0.008, 0.004] | +0.005 [−0.010, 0.021] |
| Walk score alone − app model | **−0.025 [−0.045, −0.006]** |  |  |  |

Source: [ltr_learners.json](artifacts/ltr_learners.json).

## Language models as rankers

Every ranker reorders the same candidates, the first 100 papers of rank fusion. The rule, fixed before the runs: a language model wins if its gain over learning to rank has an interval above zero in at least two of the three tests. None did.

| Ranker | Test 1 | Test 2 | Test 3 | Median time |
|---|---|---|---|---|
| Rank fusion order | 0.230 | 0.115 | 0.262 | 19 ms |
| Learning to rank | 0.273 | 0.153 | 0.252 | 24 ms |
| SLM Qwen2.5 1.5B, one paper at a time | 0.119 | 0.059 | 0.078 | 25.84 s |
| LLM GLM 5.3 Flash, with citation evidence | 0.280 | 0.128 | 0.330 | 122.21 s |

| Difference in nDCG@10 | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| SLM − learning to rank | **−0.153 [−0.190, −0.116]** | **−0.094 [−0.121, −0.068]** | **−0.174 [−0.219, −0.131]** |
| LLM − learning to rank | +0.008 [−0.016, 0.031] | **−0.025 [−0.043, −0.008]** | **+0.078 [0.045, 0.111]** |

Source: [slm_ranker_pool100.json](artifacts/slm_ranker_pool100.json), [llm_ranker_graph_pool100.json](artifacts/llm_ranker_graph_pool100.json).

## Sentiment of citation sentences

Athar's corpus holds 8,736 citation sentences of the ACL Anthology labeled by hand (280 negative, 7,627 objective, 829 positive). The sentences about 38 of the 194 cited papers, 1,664 sentences, are held out. Intervals come from a bootstrap over the held out cited papers. Classifier minus polar phrases, macro F1: +0.058 [−0.001, 0.122].

| Method | Macro F1 | 95% interval | Accuracy | F1 positive | F1 negative |
|---|---|---|---|---|---|
| Most common label | 0.313 | [0.309, 0.317] | 0.886 | 0.000 | 0.000 |
| Athar's polar phrases | 0.483 | [0.428, 0.530] | 0.837 | 0.448 | 0.090 |
| TF-IDF + logistic regression | 0.541 | [0.486, 0.591] | 0.868 | 0.491 | 0.202 |

In our corpus, Semantic Scholar gives a citation sentence for 4,340 of the 13,358 citation links and for 1,276 of the 2,116 cited papers. The classifier, fit on all of Athar's sentences, labels its 10,380 sentences 451 negative, 8,753 objective, 1,176 positive. Of the 5,790 suggestions of learning to rank in the three tests, 76.8% have a citation sentence and 67.9% a positive or negative one.

Source: [citation_sentiment.json](artifacts/citation_sentiment.json).

## Sentences of NeurIPS 2020 reviews, labeled by their section

7,271 reviews of 1,898 papers, crawled from the proceedings. The test set holds the sentences of 379 papers. The section labels a sentence: Strengths positive, Weaknesses negative, Summary and Contributions objective. Intervals come from a bootstrap over test papers. Classifier minus each word list, macro F1: Athar's polar phrases **+0.430 [0.419, 0.439]**; Our review words **+0.376 [0.366, 0.386]**; Lexicon of Hu and Liu **+0.331 [0.322, 0.340]**.

| Method | Macro F1 | 95% interval | F1 positive | F1 negative | F1 objective |
|---|---|---|---|---|---|
| Most common label | 0.213 | [0.210, 0.218] | 0.000 | 0.640 | 0.000 |
| Athar's polar phrases | 0.290 | [0.283, 0.298] | 0.381 | 0.042 | 0.447 |
| Our review words | 0.344 | [0.335, 0.352] | 0.383 | 0.182 | 0.466 |
| Lexicon of Hu and Liu | 0.389 | [0.382, 0.395] | 0.439 | 0.346 | 0.381 |
| TF-IDF + logistic regression | 0.720 | [0.712, 0.727] | 0.665 | 0.806 | 0.688 |

The aspect rules on the test sentences of three sections, sentence by sentence. Chance gives a balanced accuracy of 0.5.

| Aspect | Section | Sentences | Precision | Recall | Balanced accuracy | 95% interval |
|---|---|---|---|---|---|---|
| soundness | Correctness | 2,675 | 0.760 | 0.394 | 0.671 | [0.656, 0.685] |
| clarity | Clarity | 3,685 | 0.717 | 0.360 | 0.630 | [0.618, 0.643] |
| novelty | Relation to Prior Work | 2,571 | 0.652 | 0.076 | 0.530 | [0.524, 0.535] |

Source: [review_sections.json](artifacts/review_sections.json), [neurips_crawl.json](artifacts/neurips_crawl.json).

## Checks added after the test of review sentences

None of these was fixed in advance. On PeerRead reviews scored low (1 or 2) or high (4 or 5) on an aspect, the sign of the aspect sentences against that score, from the word rules and from the classifier's labels; chance gives a balanced accuracy of 0.5.

| Aspect | PeerRead score | Word rules, low / high | Balanced accuracy | Classifier, low / high | Balanced accuracy |
|---|---|---|---|---|---|
| novelty | originality | 20 / 24 | 0.463 [0.379, 0.539] | 27 / 30 | 0.537 [0.390, 0.687] |
| soundness | soundness_correctness | 3 / 6 | 0.667 [0.500, 1.000] | 3 / 10 | 0.467 [0.188, 0.863] |
| clarity | clarity | 7 / 46 | 0.512 [0.338, 0.713] | 5 / 45 | 0.344 [0.186, 0.599] |

Share of positive minus negative aspect sentences against the reviewer's score, Spearman over 1,258 reviews: word rules 0.372 [0.323, 0.420], classifier 0.406 [0.360, 0.454], difference +0.033 [−0.017, 0.084]. Questions among the NeurIPS test sentences: Summary and Contributions 0.2%, Strengths 0.2%, Weaknesses 9.8%. Without the 1,171 questions, the classifier reaches macro F1 0.716 [0.708, 0.723].

Source: [review_label_check.json](artifacts/review_label_check.json).

## Opinion mining of peer reviews

PeerRead ICLR 2017 reviews, 1,082 training, 123 development and 115 test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: 0.447; of the aspect rules, 0.436 with our lexicon and 0.322 with the lexicon of Hu and Liu (2004).

| Method | Macro F1 | 95% interval | Accuracy |
|---|---|---|---|
| Majority label | 0.181 | [0.143, 0.220] | 0.374 |
| Aspect rules, our lexicon | 0.443 | [0.348, 0.531] | 0.452 |
| Aspect rules, Hu and Liu lexicon | 0.382 | [0.280, 0.472] | 0.409 |
| TF-IDF + logistic regression | 0.469 | [0.369, 0.553] | 0.461 |

## Aspect rules against PeerRead's aspect scores

PeerRead scores aspects from 1 to 5 in 234 of the reviews, all splits. A score of 1 or 2 is low and 4 or 5 high. Balanced accuracy of the sign of the aspect sentences, over the low and high reviews where the rules give a sign; chance is 0.5. The last column is the Spearman correlation between the aspect score and the reviewer's overall score.

| Our aspect | PeerRead aspect | Reviews with a score | With a sentence on it | Low / high with a sign | Balanced accuracy | Spearman with overall score |
|---|---|---|---|---|---|---|
| novelty | originality | 141 | 84 | 20 / 24 | 0.463 | 0.008 |
| soundness | soundness correctness | 109 | 27 | 3 / 6 | 0.667 | -0.048 |
| clarity | clarity | 118 | 76 | 7 / 46 | 0.512 | -0.004 |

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
| Random walk (P3, time weighted) | 0 | 0.236 |  | 0.890 | 11.81% |
| Random walk (P3, time weighted) | 0.15 | 0.238 | +0.002 [−0.001, 0.005] | 0.905 | 11.98% |
| Random walk (P3, time weighted) | 0.3 | 0.234 | −0.002 [−0.008, 0.004] | 0.913 | 12.21% |
| Learning to rank | 0 | 0.244 |  | 0.836 | 7.82% |
| Learning to rank | 0.15 | 0.247 | +0.003 [−0.009, 0.015] | 0.871 | 8.05% |
| Learning to rank | 0.3 | 0.244 | 0.000 [−0.018, 0.017] | 0.892 | 8.20% |

## Search check on SciFact

300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). Embedding minus BM25: **+0.070 [0.031, 0.111]**. Merged minus BM25: **+0.046 [0.022, 0.070]**. Merged minus embedding: −0.024 [−0.055, 0.004]. Queries are embedded as they are: on the 809 train claims, nDCG@10 is 0.756 without the prefix of the model card and 0.748 with it. The times were measured at a one minute load average of 3.2 or less.

| Scoring | nDCG@10 | 95% interval | MAP | ms per query |
|---|---|---|---|---|
| TF-IDF | 0.621 | [0.577, 0.665] | 0.571 | 4.2 |
| BM25 | 0.651 | [0.605, 0.697] | 0.616 | 4.1 |
| Embedding | 0.721 | [0.680, 0.763] | 0.686 | 32.1 |
| BM25 + embedding, merged | 0.697 | [0.655, 0.739] | 0.657 | 30.6 |

Source: [results.json](artifacts/results.json), [review_predictions.jsonl](artifacts/review_predictions.jsonl), [retrieval_per_query.jsonl](artifacts/retrieval_per_query.jsonl), [random_split.json](artifacts/random_split.json).

## Collection and citation graph

| Measure | Value |
|---|---|
| Papers in the corpus | 3,439 |
| With an abstract | 2,661 |
| Citation links inside the corpus | 13,358 |
| Papers without an internal link | 509 |
| PeerRead papers among them | 195 |
| Largest weakly connected component | 2,901 |
| Louvain communities, modularity | 530, 0.773 |
| Spearman, PageRank and citations inside the corpus | 0.950 |
| Spearman, PageRank and OpenAlex citation counts | 0.559 |
| Conference catalog papers, with an abstract | 132,097, 74,513 |
| Catalog search, median and 95th percentile ms, one minute load average | 41.7, 145.1, 2.5 |
| Catalog URLs checked against robots.txt, disallowed | 391, 0 |
| NeurIPS review URLs checked against robots.txt, disallowed | 1,899, 0 |

## Largest communities

Louvain uses the links only. Each community is named afterwards by the four terms with the highest mean TF-IDF weight over its papers.

| Papers | Terms | Paper with the highest PageRank |
|---|---|---|
| 410 | reinforcement, learning, rl, deep | Temporal credit assignment in reinforcement learning |
| 410 | deep, learning, neural, networks | Deep learning |
| 409 | graph, neural, networks, gnns | The Graph Neural Network Model |
| 371 | sentiment, analysis, twitter, opinion | Sentiment analysis |
| 348 | recommender, systems, recommendation, user | Application of Dimensionality Reduction in Recommender System: A Case Study |
| 337 | knowledge, graph, graphs, entities | Knowledge Graph Embedding by Translating on Hyperplanes |
| 328 | language, large, models, llms | Large Language Models Are Zero-Shot Reasoners |
| 242 | retrieval, information, language, ir | Information filtering and information retrieval |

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
| Corpus papers searched by title | 1,155 |
| Check set: papers with a known arXiv identifier, matched, right identifier | 377, 373, 373 |
| Check set precision, recall | 1.000, 0.989 |
| Papers without an abstract, found on arXiv, abstracts filled | 778, 98, 98 |
| Not found: no result, only other titles, same title by other authors | 461, 178, 41 |
| Most common primary categories | cs.LG 198, cs.CL 67, stat.ML 49, cs.CV 45, cs.AI 38 |

Test 1 again with the arXiv abstracts filled in (98 papers), nDCG@10. The embedding vectors and the trained learning to rank model stay as they are.

| Method | Snapshot | With arXiv abstracts | Difference |
|---|---|---|---|
| Popularity (PageRank) | 0.030 | 0.030 | 0.000 [0.000, 0.000] |
| Content (TF-IDF) | 0.089 | 0.090 | 0.000 [−0.005, 0.004] |
| Personalized PageRank | 0.141 | 0.141 | 0.000 [0.000, 0.000] |
| Cocitation | 0.212 | 0.212 | 0.000 [0.000, 0.000] |
| Random walk (P3, time weighted) | 0.256 | 0.256 | 0.000 [0.000, 0.000] |
| Hybrid (content + PPR) | 0.138 | 0.137 | 0.000 [−0.004, 0.003] |
| Rank fusion | 0.230 | 0.231 | +0.001 [−0.002, 0.004] |
| Learning to rank | 0.272 | 0.275 | +0.002 [−0.001, 0.006] |

Source: [arxiv_crawl.json](artifacts/arxiv_crawl.json), [temporal_recovery_arxiv.json](artifacts/temporal_recovery_arxiv.json).
