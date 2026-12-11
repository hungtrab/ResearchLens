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
| Learning to rank | 0.278 | 0.734 | 0.158 | 0.478 | 0.245 | 0.633 | 23.6 |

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
| Learning to rank | 0.109 | 0.179 | 0.091 | 0.085 | 0.097 | 0.159 |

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
| Learning to rank − random walk | **+0.022 [0.001, 0.044]** | **+0.022 [0.008, 0.038]** | +0.009 [−0.027, 0.044] |
| Learning to rank − rank fusion | **+0.048 [0.026, 0.070]** | **+0.042 [0.027, 0.059]** | −0.017 [−0.054, 0.020] |

Test 3 split by the publication year of the paper whose links are hidden, nDCG@10.

| Tasks of Test 3 | Tasks | Cocitation | Random walk | Learning to rank | Walk − cocitation | Learning to rank − cocitation |
|---|---|---|---|---|---|---|
| Paper up to 2020 | 64 | 0.330 | 0.227 | 0.246 | **−0.103 [−0.146, −0.064]** | **−0.083 [−0.130, −0.033]** |
| Paper after 2020 | 56 | 0.243 | 0.247 | 0.244 | +0.004 [−0.034, 0.040] | +0.001 [−0.050, 0.051] |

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
| Learning to rank | 0.278 | 0.286 | 0.231 |
| Random walk − cocitation | **+0.044 [0.019, 0.070]** | +0.007 [−0.018, 0.034] | **+0.033 [0.003, 0.066]** |
| Learning to rank − random walk | **+0.022 [0.001, 0.044]** | **+0.045 [0.016, 0.076]** | **+0.034 [0.003, 0.066]** |
| Learning to rank − rank fusion | **+0.048 [0.026, 0.070]** | **+0.048 [0.020, 0.077]** | **+0.068 [0.034, 0.105]** |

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
| Learning to rank | 0.231 | 0.586 | 0.081 | 0.149 |

| Paired difference in nDCG@10 | Mean [95% interval] |
|---|---|
| Random walk − cocitation | −0.006 [−0.030, 0.017] |
| Learning to rank − random walk | **+0.036 [0.011, 0.062]** |
| Learning to rank − rank fusion | **+0.034 [0.008, 0.060]** |

Source: [temporal_recovery_fresh_2026.json](artifacts/temporal_recovery_fresh_2026.json).

## Core citation masking and training ablation

GLM 5.3 Flash (z-ai/glm-5.3-flash) read the title and abstract of each citing paper together with its in-cutoff references (title, year and short abstract) and selected the exact one third most central references for all 607/607 unique citing paper and reference sets (zero fallbacks, zero access to graph or recommender scores). On Test 1 (214 papers after 2020, 782 hidden core links), the GLM core references overlap with the uniform random mask by 29.1%, have higher TF-IDF cosine similarity to the citing paper (0.150 vs 0.107), and have higher in-corpus citation degree at 2020 (22.88 vs 14.09), at virtually the same mean publication year (2015.6 vs 2015.8).

| Method | Core nDCG@10 | Hit@10 | P@10 | MAP@10 |
|---|---|---|---|---|
| Popularity (PageRank) | 0.049 | 0.252 | 0.029 | 0.020 |
| Content (TF-IDF) | 0.102 | 0.318 | 0.045 | 0.061 |
| Personalized PageRank | 0.195 | 0.542 | 0.081 | 0.119 |
| Cocitation | 0.278 | 0.598 | 0.116 | 0.193 |
| Random walk (P3, time weighted) | 0.319 | 0.682 | 0.134 | 0.225 |
| Hybrid (content + PPR) | 0.176 | 0.421 | 0.065 | 0.120 |
| Rank fusion | 0.301 | 0.654 | 0.128 | 0.206 |
| Learning to rank | 0.364 | 0.710 | 0.158 | 0.262 |

| Paired difference in Core nDCG@10 | Mean [95% interval] |
|---|---|
| Random walk − cocitation | **+0.041 [0.015, 0.067]** |
| Learning to rank − random walk | **+0.045 [0.020, 0.071]** |
| Learning to rank − rank fusion | **+0.063 [0.040, 0.087]** |

Training masking ablation across six regimes (all using the same logistic regression, nine signals with percentile ranks, and author history tasks). The selected app model combines two uniform random one-third masks with one GLM 5.3 Flash core mask per training citing paper and assigns 2x training weight to hidden positive targets that belong to the paper's GLM core set.

| Training masking regime | Val rand | Val core | Test 1 core | Test 1 rand | Test 2 | Test 3 | 2026 | Mean 5 |
|---|---|---|---|---|---|---|---|---|
| Three uniform random masks (baseline) | 0.238 | 0.278 | 0.362 | 0.275 | 0.153 | 0.246 | 0.237 | 0.255 |
| One GLM 5.3 Flash core mask only | 0.246 | 0.280 | 0.353 | 0.269 | 0.170 | 0.203 | 0.204 | 0.240 |
| Two random masks plus one core mask | 0.240 | 0.281 | 0.359 | 0.273 | 0.159 | 0.240 | 0.232 | 0.253 |
| Three random masks plus one core mask | 0.242 | 0.280 | 0.363 | 0.273 | 0.152 | 0.243 | 0.236 | 0.254 |
| Three random masks with 2x weight on core positives | 0.237 | 0.278 | 0.363 | 0.275 | 0.154 | 0.249 | 0.238 | 0.256 |
| Two random masks plus one core mask with 2x weight on core positives | 0.240 | 0.279 | 0.364 | 0.278 | 0.158 | 0.245 | 0.231 | 0.255 |

| Selected regime − three random masks (nDCG@10) | Mean [95% interval] |
|---|---|
| Test 1 core | +0.002 [−0.003, 0.008] |
| Test 1 random | +0.003 [−0.004, 0.010] |
| Test 2 author | +0.005 [−0.001, 0.011] |
| Test 3 random split | −0.001 [−0.010, 0.008] |
| Papers of 2026 | **−0.006 [−0.013, 0.000]** |

Source: [core_citation_eval.json](artifacts/core_citation_eval.json), [core_mask_cache.jsonl](artifacts/core_mask_cache.jsonl).

## Learners for the learning to rank model

Same candidates, signals and 2,218 training tasks. Validation uses the 233 tasks of cut year 2018, scored by models trained on the cut years 2010 to 2016, so that no citing paper is on both sides, and a hidden paper outside the candidates counts as missed, as in the tests. Gradient boosting and both XGBoost models are within noise of logistic regression there, so the app takes the simplest, logistic regression. The last two rows change its inputs. Every model is then refit on all cut years for the tests.

| Learner | Validation | Test 1 | Test 2 | Test 3 |
|---|---|---|---|---|
| Logistic regression (app) | 0.240 | 0.278 | 0.158 | 0.245 |
| Gradient boosting | 0.230 | 0.271 | 0.144 | 0.235 |
| XGBoost classifier | 0.232 | 0.263 | 0.146 | 0.253 |
| XGBoost, ranking objective | 0.231 | 0.273 | 0.151 | 0.258 |
| Logistic regression, without the ranks | 0.231 | 0.274 | 0.142 | 0.283 |
| Logistic regression, with two embedding signals | 0.238 | 0.276 | 0.168 | 0.236 |
| Walk score alone | 0.212 |  |  |  |
| Gradient boosting − app model | −0.011 [−0.025, 0.003] | −0.007 [−0.029, 0.013] | **−0.014 [−0.026, −0.002]** | −0.010 [−0.038, 0.016] |
| XGBoost classifier − app model | −0.008 [−0.022, 0.006] | −0.015 [−0.035, 0.005] | −0.012 [−0.025, 0.001] | +0.007 [−0.020, 0.034] |
| XGBoost, ranking objective − app model | −0.010 [−0.022, 0.003] | −0.005 [−0.024, 0.012] | −0.007 [−0.019, 0.004] | +0.013 [−0.009, 0.036] |
| Logistic regression, without the ranks − app model | −0.010 [−0.020, 0.001] | −0.004 [−0.017, 0.009] | **−0.016 [−0.025, −0.007]** | **+0.038 [0.011, 0.063]** |
| Logistic regression, with two embedding signals − app model | −0.002 [−0.012, 0.008] | −0.002 [−0.011, 0.007] | **+0.010 [0.002, 0.020]** | −0.009 [−0.028, 0.010] |
| Walk score alone − app model | **−0.028 [−0.048, −0.009]** |  |  |  |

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

## Diversity on Test 3

MMR reranks the best 150 papers; diversity is one minus the mean TF-IDF cosine between the ten papers of a list, and coverage the share of the corpus in at least one top ten.

| Ranker | MMR weight | nDCG@10 | Change from no MMR | Diversity | Corpus coverage |
|---|---|---|---|---|---|
| Random walk (P3, time weighted) | 0 | 0.236 |  | 0.890 | 11.81% |
| Random walk (P3, time weighted) | 0.15 | 0.238 | +0.002 [−0.001, 0.005] | 0.905 | 11.98% |
| Random walk (P3, time weighted) | 0.3 | 0.234 | −0.002 [−0.008, 0.004] | 0.913 | 12.21% |
| Learning to rank | 0 | 0.245 |  | 0.831 | 8.29% |
| Learning to rank | 0.15 | 0.248 | +0.003 [−0.008, 0.014] | 0.865 | 8.78% |
| Learning to rank | 0.3 | 0.243 | −0.002 [−0.018, 0.013] | 0.886 | 8.99% |

## Search check on SciFact

300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). Embedding minus BM25: **+0.070 [0.031, 0.111]**. Merged minus BM25: **+0.046 [0.022, 0.070]**. Merged minus embedding: −0.024 [−0.055, 0.004]. Queries are embedded as they are: on the 809 train claims, nDCG@10 is 0.756 without the prefix of the model card and 0.748 with it. The times were measured at a one minute load average of 3.2 or less.

| Scoring | nDCG@10 | 95% interval | MAP | ms per query |
|---|---|---|---|---|
| TF-IDF | 0.621 | [0.577, 0.665] | 0.571 | 4.2 |
| BM25 | 0.651 | [0.605, 0.697] | 0.616 | 4.1 |
| Embedding | 0.721 | [0.680, 0.763] | 0.686 | 32.1 |
| BM25 + embedding, merged | 0.697 | [0.655, 0.739] | 0.657 | 30.6 |

Source: [results.json](artifacts/results.json), [retrieval_per_query.jsonl](artifacts/retrieval_per_query.jsonl), [random_split.json](artifacts/random_split.json).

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
| Learning to rank | 0.278 | 0.277 | −0.001 [−0.003, 0.001] |

Source: [arxiv_crawl.json](artifacts/arxiv_crawl.json), [temporal_recovery_arxiv.json](artifacts/temporal_recovery_arxiv.json).
