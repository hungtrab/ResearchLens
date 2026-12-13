# Đối chiếu benchmark ResearchLens

**Personalized Scientific Paper Recommendation using Citation Graph Mining and Learning to Rank**

Mốc đối chiếu là slide 4 và 7 đến 9 trong bản 14 trang mới nhất trên main, commit 8f063ff. Các bảng tô đậm nDCG@10 cao nhất theo cột. Bảng chênh lệch tô đậm khoảng tin cậy bootstrap ghép cặp 95% không chứa 0.

Uniform Random xếp ngẫu nhiên không hoàn lại trong đúng tập paper đủ điều kiện của mỗi truy vấn, sau khi loại paper đã lưu và paper nguồn khi cần. Kết quả là kỳ vọng chính xác của nDCG@10, Recall@10 và Hit@10. Trong bảng rerank, baseline chỉ xáo cùng 100 ứng viên của Rank Fusion.

## Corpus và đồ thị

Slide 4 ghi corpus gốc 3.439 paper và 13.358 cạnh, catalog 132.097 paper từ tám hội nghị trong giai đoạn 2020 đến 2026. [Slide mới nhất](deliverables/Group05_Slide.pdf)

Corpus ứng dụng sau hợp nhất gồm 135.377 paper và 179.689 cạnh citation nội bộ có hướng. Đếm lại bằng các cặp ID nguồn và đích duy nhất cho cùng kết quả. Trong 1.812.624 lượt tham chiếu khác nhau theo paper nguồn, 1.632.935 lượt trỏ ra ngoài corpus. Chỉ 32.965 paper có references. Catalog năm 2026 có 34.889 bản ghi và 4 bản ghi có references.

Bibliographic Coupling dùng cả references ngoài đồ thị. Chỉ số này là cosine giữa hai tập references, lấy giá trị cao nhất so với các paper đã lưu. Một benchmark có thể có nhiều cạnh hơn trên mỗi paper nếu mẫu của nó tập trung vào các bản ghi có references đầy đủ.


### Thống kê graph tại cutoff 2025

Các cạnh dưới đây là cạnh citation có hướng giữa hai paper trong corpus, đã loại self-loop và cạnh trùng. Test 3 tiếp tục xóa 434 cạnh ẩn khi tạo graph dùng để chấm.

| Thống kê | Corpus gốc 3.439 | Corpus mở rộng 100.486 |
|---|---|---|
| Paper | 3,439 | 100,486 |
| Cạnh citation nội bộ | 13,358 | 179,664 |
| Cạnh nội bộ trên mỗi paper | 3.884 | 1.788 |
| Paper có abstract | 2,661 | 67,308 |
| Paper có references | 3,001 | 32,957 |
| Paper có ít nhất một reference nội bộ | 2,478 | 26,885 |
| Paper chưa có citation đến trong graph | 1,323 | 77,589 |
| Paper không có cạnh vào lẫn cạnh ra | 509 | 67,507 |
| Lượt tham chiếu, gồm cả ngoài graph | 220,089 | 1,812,514 |
| Lượt tham chiếu ra ngoài graph | 206,731 | 1,632,850 |
| Thành phần liên thông yếu | 521 | 67,782 |
| Paper trong thành phần liên thông yếu lớn nhất | 2,901 | 32,272 |
| Cộng đồng Louvain | 530 | 67,818 |

## Chạy lại bốn test trên quy mô gốc

Mỗi cột giữ đúng seed, nhãn citation ẩn và tập paper đủ điều kiện ở mốc thời gian của test gốc. Trong Test 3 Random split, 120 paper nguồn giữ các references còn lại làm thư viện. 434 citation links bị ẩn ngẫu nhiên, được loại khỏi đồ thị và khỏi dữ liệu train. Uniform Random là một phương pháp xếp hạng được chấm riêng trên chính split này. Hai LTR đối chứng được fit trên Kaggle với cùng 2.006 tác vụ và nhãn chỉ đến năm 2020.

| Quy mô | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| Paper trong graph | 2,403 | 2,403 | 3,439 | 3,439 |
| Truy vấn | 214 | 245 | 120 | 263 |
| Nhãn citation ẩn | 782 | 1804 | 434 | 696 |

| Phương pháp | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| Uniform Random | 0.002795 | 0.004033 | 0.001944 | 0.001762 |
| Popularity (PageRank) | 0.0302 | 0.0464 | 0.0420 | 0.0275 |
| Content (TF-IDF) | 0.0895 | 0.0466 | 0.0463 | 0.0518 |
| Personalized PageRank | 0.1413 | 0.0498 | 0.1709 | 0.1122 |
| Cocitation | 0.2119 | 0.1103 | **0.2891** | 0.2007 |
| Random walk P3 | 0.2562 | 0.1354 | 0.2360 | 0.1946 |
| Hybrid (content + PPR) | 0.1380 | 0.0500 | 0.0678 | 0.0846 |
| Rank Fusion | 0.2304 | 0.1155 | 0.2620 | 0.1969 |
| LTR gốc | 0.2723 | 0.1537 | 0.2440 | **0.2362** |
| Bibliographic Coupling | 0.1511 | 0.0518 | 0.1014 | 0.0896 |
| LTR không coupling (fit lại) | 0.2723 | 0.1537 | 0.2440 | **0.2362** |
| LTR + Bibliographic Coupling | **0.2762** | **0.1562** | 0.2556 | 0.2360 |

Các điểm đã công bố trên slide được tái lập đến ba chữ số thập phân. Lệch tối đa ở độ chính xác đầy đủ là 0,000071, trên LTR gốc ở Test 1.

### Chênh lệch nDCG@10 và khoảng tin cậy 95%

| Chênh lệch | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| LTR + Coupling trừ Uniform Random | **+0.2734 [+0.2408, +0.3056]** | **+0.1522 [+0.1256, +0.1797]** | **+0.2537 [+0.2116, +0.2981]** | **+0.2342 [+0.2052, +0.2629]** |
| P3 trừ Cocitation | **+0.0443 [+0.0194, +0.0704]** | **+0.0251 [+0.0095, +0.0418]** | **-0.0531 [-0.0836, -0.0251]** | -0.0060 [-0.0296, +0.0171] |
| Rank Fusion trừ Hybrid | **+0.0924 [+0.0666, +0.1182]** | **+0.0655 [+0.0437, +0.0875]** | **+0.1941 [+0.1625, +0.2271]** | **+0.1123 [+0.0875, +0.1372]** |
| LTR gốc trừ P3 | +0.0162 [-0.0064, +0.0395] | **+0.0183 [+0.0046, +0.0330]** | +0.0080 [-0.0253, +0.0424] | **+0.0415 [+0.0164, +0.0667]** |
| LTR gốc trừ Rank Fusion | **+0.0420 [+0.0218, +0.0631]** | **+0.0383 [+0.0247, +0.0530]** | -0.0180 [-0.0527, +0.0167] | **+0.0393 [+0.0152, +0.0629]** |
| LTR + Coupling trừ LTR fit lại | +0.0039 [-0.0046, +0.0126] | +0.0025 [-0.0040, +0.0086] | **+0.0116 [+0.0006, +0.0230]** | -0.0002 [-0.0097, +0.0087] |
| LTR + Coupling trừ P3 | +0.0200 [-0.0036, +0.0450] | **+0.0208 [+0.0055, +0.0365]** | +0.0196 [-0.0137, +0.0539] | **+0.0413 [+0.0184, +0.0638]** |
| LTR + Coupling trừ Rank Fusion | **+0.0458 [+0.0247, +0.0673]** | **+0.0408 [+0.0264, +0.0565]** | -0.0064 [-0.0403, +0.0275] | **+0.0391 [+0.0162, +0.0625]** |

## Rerank đúng 100 ứng viên của Rank Fusion

Mỗi ranker nhận cùng 100 paper theo cùng thứ tự ban đầu trên từng truy vấn, tổng cộng 579 truy vấn. LTR tính hạng phần trăm của các tín hiệu trực tiếp trong pool 100. Slide 9 mới nhất dùng các điểm LTR trên toàn corpus từ slide 8 là 0.272, 0.154 và 0.244. Bảng dưới tính lại LTR trực tiếp trong cùng pool 100 như các language model.

| Phương pháp | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Uniform Random | 0.046309 | 0.034696 | 0.046792 |
| Rank Fusion | 0.2304 | 0.1155 | 0.2620 |
| LTR gốc | 0.2778 | 0.1553 | 0.2492 |
| LTR + Bibliographic Coupling | **0.2841** | **0.1554** | 0.2592 |
| SLM Qwen2.5 1.5B (điểm đã lưu) | 0.1193 | 0.0587 | 0.0784 |
| SLM Qwen2.5 1.5B (chạy lại) | \_ | \_ | \_ |
| LLM GLM 5.3 Flash (chấm lại từ cache) | 0.2804 | 0.1281 | **0.3305** |
| LLM GLM 5.3 Flash (inference mới) | \_ | \_ | \_ |

GLM được chấm lại từ 579 phản hồi có prompt khớp SHA-256 với benchmark gốc. Không có endpoint và khóa GLM trong môi trường để chạy inference mới.

Ô _ biểu thị lượt chạy mới chưa có kết quả. Điểm Qwen đã lưu được tổng hợp lại từ các điểm theo truy vấn của lượt chạy ban đầu.

### Độ trễ

Độ trễ laptop là thời gian chạy recommender trong tiến trình, gồm bước tạo ứng viên và xếp hạng. Các phương pháp nhận cùng 50 thư viện, mỗi thư viện lặp 3 lần sau warm-up trên corpus 3.439 paper.

| Phương pháp | Số lượt | P50 (ms) | P95 (ms) |
|---|---|---|---|
| Rank Fusion | 150 | **11.28** | **16.97** |
| LTR gốc | 150 | 19.65 | 31.22 |
| LTR fit lại | 150 | 19.33 | 30.71 |
| LTR + Bibliographic Coupling | 150 | 21.53 | 36.12 |

Mốc đo trên slide cho Qwen và GLM lần lượt là 25.84 giây và 122.21 giây P50.

## Cùng bốn tập nhãn, mở rộng corpus ở mỗi cutoff

Mọi phương pháp trong mỗi cột nhận cùng tập paper đủ điều kiện. Cutoff 2020 cho Test 1 và 2. Cutoff 2025 cho Test 3 và test 2026. Test 3 giữ nguyên việc xóa 434 cạnh ẩn sau khi hợp nhất corpus. Hai LTR dùng cùng hai model fit trên Kaggle ở bảng quy mô gốc.

| Quy mô | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| Paper trong graph | 11,608 | 11,608 | 100,486 | 100,486 |
| Cạnh nội bộ | 13,304 | 13,304 | 179,230 | 179,664 |

| Phương pháp | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| Uniform Random | 0.000577 | 0.000831 | 0.000066 | 0.000060 |
| Popularity (PageRank) | 0.0410 | 0.0537 | 0.0264 | 0.0232 |
| Content (TF-IDF) | 0.0806 | 0.0389 | 0.0357 | 0.0314 |
| Personalized PageRank | 0.1426 | 0.0498 | 0.1693 | 0.1001 |
| Cocitation | 0.2185 | 0.1105 | **0.2748** | 0.2146 |
| Random walk P3 | 0.2577 | 0.1320 | 0.2233 | 0.2249 |
| Hybrid (content + PPR) | 0.1257 | 0.0444 | 0.0572 | 0.0622 |
| Rank Fusion | 0.2299 | 0.1160 | 0.2482 | 0.2006 |
| Bibliographic Coupling | 0.1393 | 0.0464 | 0.0913 | 0.0706 |
| LTR gốc | 0.2729 | **0.1574** | 0.2331 | **0.2378** |
| LTR + Bibliographic Coupling | **0.2731** | 0.1531 | 0.2336 | 0.2264 |

| Chênh lệch | Test 1 | Test 2 | Test 3 | 2026 |
|---|---|---|---|---|
| LTR + Coupling trừ LTR | +0.0002 [-0.0104, +0.0104] | -0.0043 [-0.0112, +0.0020] | +0.0006 [-0.0121, +0.0139] | **-0.0115 [-0.0228, -0.0003]** |
| LTR + Coupling trừ P3 | +0.0154 [-0.0085, +0.0379] | **+0.0211 [+0.0064, +0.0359]** | +0.0103 [-0.0235, +0.0449] | +0.0015 [-0.0224, +0.0257] |
| LTR + Coupling trừ Rank Fusion | **+0.0432 [+0.0215, +0.0650]** | **+0.0372 [+0.0226, +0.0519]** | -0.0146 [-0.0489, +0.0217] | +0.0258 [-0.0003, +0.0517] |

### Ablation trên đúng hai quy mô 3.439 và 100.486

Test 3 và test 2026 giữ cùng truy vấn, nhãn ẩn và trọng số LTR ở cả hai quy mô. LTR thường dùng chín tín hiệu như slide 6, mỗi tín hiệu đi vào mô hình bằng cả giá trị và hạng. Đồ thị và đặc trưng được tính lại khi corpus thay đổi. Các phương pháp trong mỗi cột được chấm với cùng quy mô.

| Phương pháp | Test 3 (3.439) | Test 3 (100.486) | 2026 (3.439) | 2026 (100.486) |
|---|---|---|---|---|
| Uniform Random | 0.001944 | 0.000066 | 0.001762 | 0.000060 |
| LTR thường (cùng trọng số) | 0.2440 | 0.2331 | **0.2362** | **0.2378** |
| LTR + Bibliographic Coupling | **0.2556** | **0.2336** | 0.2360 | 0.2264 |

| Graph dùng để chấm | Test 3 (3.439) | Test 3 (100.486) | 2026 (3.439) | 2026 (100.486) |
|---|---|---|---|---|
| Cạnh nội bộ | 12,924 | 179,230 | 13,358 | 179,664 |

Với LTR thường, mở rộng corpus làm nDCG@10 Test 3 giảm 0,0109 và nDCG@10 test 2026 tăng 0,0016. Test 3 có đúng 434 cạnh bị ẩn ở cả hai quy mô.

## Benchmark cold-start mở rộng

500 truy vấn năm 2026 dùng cùng graph 100.486 paper tại cutoff 2025. Hai LTR trong bảng này dùng cùng 320 tác vụ train từ các nhãn 2023 và 2024. Những điểm này có protocol mới với nhiều nhãn trong corpus hội nghị.

471/500 truy vấn có ít nhất một paper đã lưu từ ngoài corpus gốc. 437/500 truy vấn có ít nhất một nhãn ngoài corpus gốc. Các paper bổ sung chiếm 1,263/1,814 nhãn citation ẩn.

| Phương pháp | 500 truy vấn |
|---|---|
| Uniform Random | 0.000068 |
| Popularity (PageRank) | 0.0084 |
| Content (TF-IDF) | 0.0456 |
| Personalized PageRank | 0.0596 |
| Cocitation | 0.1114 |
| Random walk P3 | 0.1418 |
| Hybrid (content + PPR) | 0.0691 |
| Rank Fusion | 0.1195 |
| Bibliographic Coupling | 0.0582 |
| LTR gốc | 0.1478 |
| LTR + Bibliographic Coupling | **0.1495** |

| Citation đến | Truy vấn | Nhãn ẩn | Recall ứng viên (%) LTR | Recall ứng viên (%) + Coupling | nDCG@10 LTR | nDCG@10 + Coupling | Chênh lệch nDCG@10 [KTC 95%] |
|---|---|---|---|---|---|---|---|
| Tất cả | 500 | 1814 | 63.69 | **64.83** | 0.1478 | **0.1495** | +0.0017 [-0.0041, +0.0076] |
| 0 | 310 | 576 | 39.78 | **41.39** | 0.0091 | **0.0121** | +0.0030 [-0.0008, +0.0072] |
| 1 đến 5 | 260 | 420 | 62.87 | **64.85** | **0.0816** | 0.0802 | -0.0014 [-0.0090, +0.0057] |
| >5 | 403 | 818 | 81.99 | **82.49** | **0.2209** | 0.2205 | -0.0004 [-0.0111, +0.0107] |

### So với đoán ngẫu nhiên trên cùng corpus

Bảng này đánh giá chất lượng xếp hạng so với mức đoán ngẫu nhiên. Chênh lệch giữa hai LTR ở bảng trên đo tác động riêng của coupling.

| Citation đến | nDCG@10 ngẫu nhiên | nDCG@10 LTR + Coupling | Recall@10 ngẫu nhiên (%) | Recall@10 LTR + Coupling (%) | Chênh lệch nDCG@10 [KTC 95%] |
|---|---|---|---|---|---|
| Tất cả | 0.000068 | **0.1495** | 0.0100 | **18.46** | **+0.1495 [+0.1309, +0.1682]** |
| 0 | 0.000053 | **0.0121** | 0.0100 | **2.57** | **+0.0121 [+0.0057, +0.0198]** |
| 1 đến 5 | 0.000051 | **0.0802** | 0.0100 | **14.03** | **+0.0802 [+0.0586, +0.1030]** |
| >5 | 0.000055 | **0.2205** | 0.0100 | **32.60** | **+0.2204 [+0.1916, +0.2485]** |

Nhóm 0 có nghĩa là tại cutoff chưa quan sát được citation đến trong graph. Số lượng references còn thiếu có thể làm giảm số citation quan sát được.

## Dữ liệu đối chiếu

- [Bốn test trên quy mô gốc, pool 100 và độ trễ](artifacts/slide_benchmark_recheck.json)
- [Bốn test trên corpus mở rộng](artifacts/slide_benchmark_expanded.json)
- [Thống kê hai graph tại cutoff 2025](artifacts/benchmark_corpus_stats.json)
- [500 truy vấn cùng quy mô mở rộng](artifacts/expanded_benchmark_methods.json)
- [Cold-start theo nhóm citation](artifacts/cold_start_results.json)
