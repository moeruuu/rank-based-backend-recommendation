# Benchmark Protocol — Backend Ranking

Tài liệu này chốt **cách tạo nhãn, cách chấm điểm và cách so sánh mô hình** cho bài toán xếp hạng backend lượng tử. Mục tiêu là để mọi mô hình (physics-based hiện có và mô hình học máy thêm sau này) được đo trên cùng một thước, và để một chênh lệch 0,02 Spearman không bị báo cáo như một phát hiện khoa học trong khi nó chỉ là nhiễu.

Áp dụng cho: `Model A`, `Model B`, `baseline calibration`, và mọi mô hình thêm vào ở Phase 3–4 (GBDT, MLP, LSTM, Transformer).

---

## 1. Bài toán

**Input:** một mạch lượng tử (đã transpile cho từng backend) + calibration của từng backend.
**Output:** thứ hạng các backend theo chất lượng thực thi mạch đó.
**Quy mô hiện tại:** 10 mạch × 4 backend = 40 cặp; mỗi ranking có 4 ứng viên.

Quy mô này quyết định mọi thứ bên dưới:

- Ranking 4 ứng viên → Spearman chỉ nhận 7 giá trị (−1; −0,8; …; 1). Một bước nhảy = 0,2, nên "mô hình hơn 0,1" là nửa bước — không phải tín hiệu.
- 40 cặp → mọi kết luận phải có confidence interval, không báo cáo số điểm đơn lẻ.

---

## 2. Nhãn (ground truth)

### 2.1 Nguồn

Nhãn là **mean distribution fidelity** đo bằng Qiskit Aer (`src/simulation/noise.py`), đối chiếu với phân bố lý tưởng của cùng mạch. Đây là nguồn duy nhất được dùng làm nhãn. **Không** dùng `model_a_scores.csv`, `model_b_scores.csv` hay `baseline_predictions.csv` làm nhãn — dùng lại sẽ biến bài toán thành tự dự đoán chính mình.

### 2.2 Độ chính xác của nhãn

| Tham số | Giá trị | Lý do |
|---|---|---|
| `shots` | 16 384 | σ ∝ 1/√shots → so với 4 096 thì σ giảm ~2× |
| `seeds` | 10 (`DEFAULT_SEEDS`) | sai số chuẩn của mean giảm ~3× so với 3 seed |
| `optimization_level` | 1 | cố định để mọi mô hình so trên cùng mạch đã transpile |

Mỗi cặp (mạch, backend) được đo `runs = len(seeds)` lần. Sai số chuẩn:

```
se_fidelity = std_fidelity / sqrt(runs)
```

### 2.3 Quy tắc tie — điều quan trọng nhất

Hai backend **chỉ được xếp hạng khác nhau khi chênh lệch fidelity vượt quá ngưỡng nhiễu**:

```
gap = fidelity(leader) − fidelity(candidate)
sigma = hypot(se_leader, se_candidate)
tie  ⇔  gap <= 0  hoặc  gap < sigma_multiplier × sigma      (sigma_multiplier = 2,0 mặc định)
```

- So sánh với **leader của nhóm tie** (không so với phần tử ngay trước) để tránh hiện tượng "dây xích": một chuỗi gap nhỏ không được phép gộp tất cả thành một nhóm.
- `gap <= 0` luôn là tie, kể cả khi cả hai có `se = 0`.
- Cặp chỉ có 1 lần đo → `se = 0` → không đủ bằng chứng để tie; ghi nhận là hạn chế, không đoán bừa.

Mỗi mạch sau đó có các cột (`src/ranking/ground_truth.py`):

| Cột | Ý nghĩa |
|---|---|
| `ground_truth_rank` | thứ tự tất định 1..N (dùng để tái lập, không phải "hạng thật") |
| `tie_group` | nhóm tie, 1 = tốt nhất; cùng nhóm = không phân biệt được |
| `rank_min`, `rank_max`, `tie_size` | khoảng hạng mà ứng viên có thể chiếm |
| `label_confident` | `True` khi ứng viên đứng một mình trong nhóm |
| `gap_to_leader`, `gap_to_leader_sigma` | khoảng cách tới leader, theo đơn vị σ — để soi lại ngưỡng |
| `ground_truth_relevance` | relevance theo **hạng**: nhóm tốt nhất = 1,0, nhóm cuối = 1/G |
| `fidelity_standard_error` | `std / sqrt(runs)` |

`ground_truth_relevance` **không** dùng fidelity tuyệt đối. Lý do: GHZ nằm ở 0,79–0,94 còn QFT nằm ở 0,999 — nếu lấy fidelity làm gain thì NDCG của mọi mô hình đều ~0,99 và không phân biệt được gì (đây chính là lỗi của bản trước: `ndcg_at_2 = 0,99`).

### 2.4 Kiểm tra bắt buộc trước khi báo cáo

Gọi `ambiguous_circuits(gt)` và nêu rõ trong báo cáo: bao nhiêu mạch có ít nhất một nhóm tie > 1 ứng viên. Nếu tỉ lệ đó cao, kết luận phải nói rằng bài toán chỉ xác định được **một phần** thứ hạng — đó là kết quả khoa học hợp lệ, không phải lỗi cần che.

---

## 3. Chỉ số

Tất cả nằm trong `src/ranking/metrics.py`; `evaluate_predictions` chấm từng mạch rồi lấy macro-average.

| Chỉ số | Định nghĩa | Ghi chú |
|---|---|---|
| `spearman_rho` | tương quan hạng, dùng **hạng trung bình trong nhóm tie** | đổi chỗ hai ứng viên cùng nhóm → không đổi điểm |
| `kendall_tau` | **tau-b**, mẫu số hiệu chỉnh theo cặp tie | giá trị tối đa < 1 khi nhãn có tie — đúng chuẩn thống kê |
| `top1_accuracy` | predicted top-1 == hạng 1 tất định | **chặt**: phạt cả khi nhãn là tie |
| `top1_accuracy_tie_tolerant` | predicted top-1 nằm trong nhóm tie tốt nhất | dùng khi báo cáo "chọn đúng backend tốt nhất" |
| `top2_hit`, `precision_at_2`, `mrr` | như bản cũ | giữ để so với kết quả cũ |
| `ndcg_at_2`, `ndcg_at_all` | NDCG với relevance theo hạng | có ý nghĩa phân biệt thật |
| `*_ci_low`, `*_ci_high` | bootstrap percentile 95 %, 1 000 lần | báo cáo dạng `mean [lo, hi]` |

**Quy ước báo cáo:** luôn in `mean` kèm CI, luôn kèm số mạch và số mạch ambiguous. Không báo cáo một chỉ số mà không có CI khi `num_circuits < 50`.

**So sánh hai mô hình:** dùng `paired_bootstrap_ci(scores_model_1, scores_model_2)` trên **cùng danh sách mạch** (paired), và chỉ tuyên bố "hơn" khi CI của hiệu **không chứa 0**. Không so sánh hai số mean rời.

---

## 4. Chia tập — chống leakage

Đây là phần dễ sai nhất khi thêm mô hình học.

1. **Group theo mạch**, không chia theo dòng. Cùng một mạch với 4 backend vẫn là cùng một mạch → chia ngẫu nhiên theo dòng sẽ để mô hình học thuộc đặc trưng mạch rồi "dự đoán" lại chính nó.
2. **Stratify theo family** (`GHZ`, `QFT`, `RANDOM`) để fold nào cũng có mạch nông và mạch sâu.
3. **Hai test set riêng biệt:**
   - *Test A — mạch chưa thấy, thiết bị đã thấy:* đo khả năng tổng quát hoá theo mạch (mục tiêu chính của sản phẩm).
   - *Test B — thiết bị chưa thấy:* 4 backend fake gốc **không được đưa vào train**; thiết bị tổng hợp (sinh bằng perturb calibration) dùng cho train/augmentation. Test B đo khả năng tổng quát hoá theo thiết bị.
4. **Không tune gì trên test.** Mọi lựa chọn hyperparameter làm bằng `GroupKFold` trên train.
5. Ghi lại `seed` chia tập và commit hash; một con số chỉ có nghĩa khi tái lập được.

Với 10 mạch hiện tại, `GroupKFold(k=5)` = 2 mạch/fold → **chưa đủ** để kết luận. Ngưỡng tối thiểu để bắt đầu báo cáo cross-validation: 50 mạch (Phase 2).

> Cách sinh dataset mở rộng (thiết bị tổng hợp, catalog 24–57 mạch, `splits.json`
> chống leakage): xem [`benchmark-dataset.md`](benchmark-dataset.md).

---

## 5. Mô hình tham gia

| Nhóm | Mô hình | Vai trò |
|---|---|---|
| Physics (không học) | `Model A`, `Model B`, `baseline calibration` | mốc phải vượt qua; kết quả đã có sẵn |
| ML tabular | GBDT/RandomForest, MLP | bắc cầu: nếu ML cổ điển đã không hơn physics thì DL càng không |
| Chuỗi | BiLSTM + attention pooling | thí nghiệm "chuỗi thời gian" |
| Attention | Transformer encoder (2–4 lớp, d_model 64) | so sánh recurrence vs attention |
| Đồ thị (tuỳ chọn) | GNN / Set-Transformer trên DAG | đúng bản chất mạch sau transpile |

**Lưu ý bắt buộc khi báo cáo DL:** mạch sau transpile là **DAG song song**, không phải chuỗi thời gian. LSTM áp một thứ tự tuyến tính lên các layer chạy song song, nên nếu nó kém hơn Transformer/GNN thì đó là kết quả dự kiến và phải được giải thích, không phải bug cần sửa bằng cách tune.

### 5.1 Ngân sách huấn luyện (công bằng giữa các mô hình)

- Cùng input features, cùng split, cùng metric, cùng số seed huấn luyện (≥ 5).
- Giới hạn hyperparameter search như nhau (ví dụ 20 cấu hình/mô hình, chọn theo CV).
- Early stopping trên fold validation; báo cáo cả epoch tốt nhất trung bình.
- Với mô hình có tham số: báo cáo `số tham số` và `số mẫu train` cạnh nhau — đây là bằng chứng trực tiếp cho lập luận về quy mô.

### 5.2 Learning curve — trả lời câu hỏi "quy mô"

Huấn luyện lại từng mô hình học với `n ∈ {50, 100, 300, 1 000, 3 000}` cặp (cùng test set, chia mẫu con theo group mạch). Vẽ đường cong kèm CI. Kết luận cần nêu: **DL chỉ bắt đầu vượt baseline physics từ khoảng bao nhiêu mẫu** (hoặc không vượt ở mức dữ liệu khả thi).

---

## 6. Thế nào là "thắng"

Một mô hình được coi là tốt hơn baseline khi **đồng thời**:

1. `spearman_rho` cao hơn baseline với CI của hiệu không chứa 0 (paired bootstrap, 95 %);
2. không tệ hơn ở `top1_accuracy_tie_tolerant`;
3. thắng ở **cả** Test A và Test B (hoặc báo cáo rõ nó chỉ thắng ở một cái);
4. tái lập được với ≥ 5 seed huấn luyện (mean ± std).

Nếu chỉ thắng trên test set nhỏ hơn 20 mạch: báo cáo là "chưa kết luận được", không phải "vượt baseline".

---

## 7. Cách chạy

```bash
# Nhãn + metric (mặc định 10 seed × 16384 shots)
python -m scripts.run_pipeline

# Nhanh để thử máy (kém chính xác hơn, tie nhiều hơn)
python -m scripts.run_pipeline --shots 4096 --seeds 42 100 202

# Đổi ngưỡng tie (ví dụ chặt hơn: 3σ)
python -m scripts.run_pipeline --sigma-multiplier 3

# Chỉ dựng lại nhãn + metric từ dữ liệu mô phỏng đã có (không chạy lại Aer)
python -c "from src.ranking.ground_truth import save_ground_truth; from src.ranking.evaluate import save_evaluation; save_ground_truth(); print(save_evaluation()[1].to_string(index=False))"

# Test
python -m unittest discover -s tests -v
```

Artifact:

| File | Nội dung |
|---|---|
| `data/results/noise_simulation_runs.csv` | từng lần đo (seed, shots, counts) |
| `data/results/noise_simulation_summary.csv` | mean/std/`se_fidelity`/runs cho mỗi cặp |
| `data/results/ground_truth.csv` | nhãn tie-aware + relevance theo hạng |
| `data/results/ranking_metrics_per_circuit.csv` | điểm từng mạch + `num_tie_groups`, `has_ambiguous_pairs` |
| `data/results/ranking_metrics_summary.csv` | macro-average + CI 95 % |
| `data/benchmark/` | dataset mở rộng: calibration, mạch, runs, nhãn tie-aware, `splits.json` (xem [`benchmark-dataset.md`](benchmark-dataset.md)) |

---

## 8. Không được làm

- Dùng chính output của Model A/B/baseline làm nhãn.
- Chia train/test theo dòng khi nhiều dòng thuộc cùng một mạch.
- So sánh hai mô hình bằng hai lần chạy khác `shots`/`seeds`/`optimization_level`.
- Báo cáo NDCG khi relevance là fidelity tuyệt đối (mọi giá trị ~1 → NDCG ~1 vô nghĩa).
- Tune hyperparameter trên test set, hoặc chọn seed đẹp nhất để báo cáo.
- Sửa ngưỡng `sigma_multiplier` **sau khi** đã xem kết quả của mô hình — chốt trước, ghi vào báo cáo.

---

## 9. Tái lập

Mỗi lần báo cáo kết quả, ghi kèm:

- commit hash của repo;
- `shots`, danh sách `seeds`, `optimization_level`, `sigma_multiplier`;
- `num_circuits`, `num_ambiguous_circuits`;
- phiên bản qiskit / qiskit-aer;
- seed chia fold và seed huấn luyện của từng mô hình.

Thiếu một trong các mục trên thì con số chỉ mang tính tham khảo nội bộ, không dùng để kết luận.
