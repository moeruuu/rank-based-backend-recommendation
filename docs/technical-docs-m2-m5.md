# Tài liệu kỹ thuật – M2 và M5
## Rank-Based Quantum Backend Recommendation Tool

**Người thực hiện:** Nguyễn Lê Trọng Nhân (Member 2)

| Hạng mục | Trạng thái |
|---|---|
| M2 – Baseline A (xác suất thành công của cổng và phép đọc) | Hoàn thành (11/2026); bổ sung sai số đọc 22/12/2026 |
| M2 – Baseline B (chất lượng theo lớp, kiểu EPLG) | Hoàn thành (11/2026) |
| M2 – Model C (Random Forest) | Hoàn thành, merge qua PR #7 (12/2026) |
| M5 – Prototype công cụ khuyến nghị (Streamlit) | Hoàn thành, merge qua PR #7 (12/2026) |

> Tài liệu này mô tả chi tiết phần M2 và M5. Bản tóm tắt nằm ở mục 4 và mục 16 của
> [`TECHNICAL_DOCS_VI.md`](TECHNICAL_DOCS_VI.md). Mọi số liệu so sánh mô hình (mục 6)
> lấy từ `data/benchmark/eval_results.csv`, `data/benchmark/model_c_*.csv` và
> `data/benchmark/model_a_readout*.csv`.

---

## 1. Tổng quan

Đề tài đánh giá và xếp hạng các backend lượng tử dựa trên dữ liệu calibration và cấu trúc
mạch. Phần M2 và M5 gồm:

- **Baseline A:** ước lượng xác suất mọi cổng trong mạch thực thi thành công.
- **Baseline B:** chỉ số chất lượng trung bình theo lớp, lấy ý tưởng từ EPLG.
- **Model C:** Random Forest học từ nhãn mô phỏng, dự đoán độ trung thực rồi xếp hạng backend.
- **M5:** ứng dụng web nhận một mạch và trả về thứ hạng backend kèm mức tin cậy.

Baseline A và B không cần huấn luyện, dùng làm mốc so sánh. Điểm Baseline A còn được dùng
làm đặc trưng vật lý cho Model C và làm tín hiệu đồng thuận trong mức tin cậy của M5.

Lịch sử thực hiện: Baseline A/B và bước transpile theo từng backend được xây dựng tháng
11/2026 (commit `5039350`, `3f15673`). Ngày 12/12, phần tính điểm được đưa vào hàm dùng
chung `gate_success` và `layer_quality` trong `src/benchmark/physics.py` khi nhóm dựng
benchmark 42 mạch × 28 thiết bị. Model C và M5 được xây trên benchmark đó (PR #7).

## 2. Môi trường

| Thành phần | Phiên bản |
|---|---|
| Python | 3.11 – 3.13 |
| Qiskit | 2.6.1 |
| Qiskit Aer | 0.18.2 |
| Qiskit IBM Runtime | 0.51.0 |
| Scikit-learn | ≥ 1.5 (đã thử 1.9.1) |
| Streamlit | ≥ 1.40 |

Cài đặt: `pip install -r requirements.txt` (cần thêm `qiskit-aer` nếu chưa có).

---

## 3. Dữ liệu đầu vào cho Baseline A/B

### 3.1. Calibration

Lưu trong `data/calibration/`:

| File | Nội dung |
|---|---|
| `backend_summary.csv` | Số qubit, cổng cơ sở, kết nối của backend |
| `gate_calibration.csv` | Sai số và thời gian của từng cổng |
| `qubit_calibration.csv` | T1, T2, sai số đọc của từng qubit |

4 fake backend (Manila, Lima, Athens, Belem), mỗi backend 5 qubit; 112 bản ghi calibration
cổng, 20 bản ghi calibration qubit.

### 3.2. Mạch

Baseline độc lập ban đầu chạy trên 10 mạch: `GHZ_3`, `GHZ_5`, `QFT_3`, `QFT_5` và 6 mạch
Random (`RANDOM_{3,5}_{42,100,202}`). Sau đó thư mục `data/circuits/` được thành viên khác
mở rộng (51 mạch, thêm Bernstein–Vazirani và QAOA). Ngày 22/12/2026 điểm Baseline A/B trong
`data/processed/` được tính lại trên toàn bộ `data/transpiled/` (70 mạch × 4 backend = 280 dòng,
gồm cả 10 mạch cũ). Phép so sánh chính thức giữa các mô hình dùng benchmark chung (mục 6) và
ground truth M3 (`data/results/ground_truth.csv`, 60 mạch).

### 3.3. Transpile theo từng backend

Mỗi mạch được transpile riêng cho từng backend, vì sau transpile số cổng, cổng SWAP và độ
sâu thay đổi theo topology.

- Mã nguồn: `src/transpilation/transpile_circuits.py`
- Lệnh: `python -m src.transpilation.transpile_circuits`
- Đầu ra: `data/transpiled/` (QPY) và `data/processed/transpiled_features.csv`

10 mạch × 4 backend = 40 mạch đã transpile, không có trường hợp lỗi. Đặc trưng trích xuất
gồm số qubit vật lý, độ sâu, tổng số cổng, số cổng 1 và 2 qubit, thành phần cổng (CX, SX,
RZ, X).

---

## 4. M2 – Baseline A và Baseline B

### 4.1. Baseline A – Xác suất thành công của cổng và phép đọc

**Mã nguồn:** `src/models/model_a.py` (hàm lõi `gate_success`, `readout_success`,
`gate_readout_success` trong `src/benchmark/physics.py`)

**Công thức.** Với mạch đã transpile \(C\) gồm \(N\) cổng và tập qubit được đo \(M\):

$$
P_A(C) = \underbrace{\prod_{i=1}^{N}(1-e_i)}_{\text{cổng}} \times
\underbrace{\prod_{q \in M}(1-r_q)}_{\text{phép đọc}}
$$

trong đó \(e_i\) là sai số calibration của cổng thứ \(i\) và \(r_q\) là sai số đọc của qubit
vật lý \(q\) (cột `readout_error` trong `qubit_calibration.csv`). Sai số càng nhỏ thì \(P_A\) càng lớn.

**Ghép calibration.** Mỗi cổng được ghép theo bộ ba (tên backend, tên cổng, bộ chỉ số qubit
vật lý); mỗi qubit được đo ghép theo (tên backend, chỉ số qubit). Bỏ qua `barrier`, `measure`,
`delay` ở phần cổng.

**Qubit được đo.** Mô phỏng tạo nhãn gọi `measure_all()` trước khi transpile, nên các qubit được
đo là qubit vật lý giữ qubit logic sau transpile. `measured_qubits()` lấy chúng từ
`layout.final_index_layout()` của mạch đã transpile; nếu mạch có lệnh `measure` thì dùng đúng các
qubit đó. Kiểm tra trên benchmark: trùng với qubit mà mô phỏng thật sự đo ở 167/168 cặp mạch × họ
thiết bị (cặp lệch duy nhất: `RANDOM_4_21` trên `fake_athens`).

**Vì sao phải thêm sai số đọc.** Bản 11/2026 chỉ có phần cổng. Sai số đọc của các fake backend
(khoảng 2–5% mỗi qubit) lớn hơn nhiều sai số cổng 1 qubit, và nhãn mô phỏng có nhiễu đọc, nên bản
cũ xếp sai khi một backend có cổng tốt nhưng đọc kém. Ví dụ `GHZ_3`: chỉ tính cổng thì `fake_lima`
đứng đầu (0,9856 so với 0,9806 của `fake_athens`), nhưng `fake_lima` đọc kém hơn (0,9386 so với
0,9545), nên khi tính cả phép đọc `fake_athens` đứng đầu (0,9361 so với 0,9250).

**Ổn định số.** Tính theo log rồi lấy mũ để tránh underflow:

$$
\log P_A(C) = \sum_{i=1}^{N}\log(1-e_i) + \sum_{q \in M}\log(1-r_q)
$$

Chạy `python -m src.models.model_a --gate-only` để xếp hạng theo bản cũ (chỉ cổng).

**Kiểm tra đầu vào** (`src/models/check_model_a_inputs.py`): 112 bản ghi calibration,
1.498 cổng được kiểm tra, 0 cổng thiếu calibration. Sai số ngoài khoảng [0, 1) bị báo lỗi.

**Đầu ra:** `data/processed/model_a_scores.csv` (280 dòng) với các cột `circuit_id`,
`backend_name`, `gate_count`, `log_success_probability` và `success_probability` (phần cổng),
`measured_qubits`, `log_readout_success`, `readout_success` (phần đọc),
`log_total_success_probability`, `total_success_probability` (tích hai phần), `rank_gate_only`
(hạng theo bản cũ) và `rank` (hạng theo cổng + đọc).

### 4.2. Baseline B – Chất lượng theo lớp (kiểu EPLG)

**Mã nguồn:** `src/models/model_b.py` (hàm lõi `layer_quality` trong `src/benchmark/physics.py`)

**Tách lớp.** Dùng DAG của Qiskit:

```python
from qiskit.converters import circuit_to_dag
for layer in circuit_to_dag(circuit).layers():
    ...
```

**Công thức.** Sai số gộp của lớp \(l\):

$$
E_l = 1 - \prod_{g \in L_l}(1-e_g)
$$

Sai số lớp trung bình và điểm Baseline B, với \(D\) là số lớp:

$$
\overline{E} = \frac{1}{D}\sum_{l=1}^{D}E_l, \qquad P_B = 1-\overline{E}
$$

**Cách hiểu.** \(P_B\) là chất lượng trung bình mỗi lớp, không phải xác suất cả mạch thành
công, nên không so sánh trực tiếp giá trị \(P_B\) với \(P_A\). Đây là chỉ số tự xây dựng theo ý
tưởng EPLG, không phải EPLG chính thức của IBM.

**Chỉ số phụ:** sai số lớp lớn nhất, độ lệch chuẩn sai số lớp, xác suất thành công trung bình mỗi lớp.

**Đầu ra:** `data/processed/model_b_scores.csv` (40 dòng) và
`data/processed/circuit_layer_features.csv` (do `src/models/check_all_circuit_layers.py`
tạo). Trên 40 mạch đã transpile: 898 lớp; 716 cổng RZ, 478 CX, 296 SX, 8 X; 464 lớp có
nhiều cổng; 442 lớp có ít nhất một cổng 2 qubit.

### 4.3. So sánh Baseline A (bản cũ, chỉ cổng) và B trên 10 mạch ban đầu (11/2026)

| Chỉ số | Kết quả |
|---|---:|
| Trùng hạng chính xác | 36/40 (90%) |
| Sai lệch hạng tuyệt đối trung bình | 0,1 |
| Trùng backend hạng 1 | 10/10 |
| Số mạch có Spearman = 1,0 | 8/10 |

Chỉ hai mạch khác thứ hạng, và chỉ khác ở hạng 2–3:

| Mạch | Baseline A | Baseline B |
|---|---|---|
| GHZ_5 | Manila > Athens > Lima > Belem | Manila > Lima > Athens > Belem |
| QFT_5 | Lima > Manila > Belem > Athens | Lima > Belem > Manila > Athens |

Hai baseline đồng thuận cao, nhưng đồng thuận không chứng minh mô hình nào đúng hơn. Độ
chính xác được đánh giá với ground truth mô phỏng ở mục 6.

---

## 5. M2 – Model C (Random Forest)

**Mã nguồn:** `src/models/model_c.py`; đánh giá bằng `scripts/run_model_c.py`; đăng ký vào
`scripts/run_benchmark_eval.py` dưới tên `random_forest`.

### 5.1. Thiết kế

- **Mô hình:** `RandomForestRegressor` (300 cây, `min_samples_leaf=2`, `max_features=0.5`).
  Siêu tham số cố định từ trước, không dò theo tập test.
- **Đầu vào:** 22 đặc trưng của cặp (mạch, backend) trong `data/benchmark/features.csv`:
  cấu trúc mạch sau transpile, calibration của backend và đặc trưng vật lý (điểm Baseline A,
  sai số lớp trung bình).
- **Mục tiêu:** \(y = \log_{10}(1 - F + 10^{-3})\), với \(F\) là độ trung thực mô phỏng Aer.
  Thang log giúp phân biệt các backend khi \(F\) đều gần 1. Xếp hạng backend theo \(-y\).
- **Độ bất định:** dự đoán của từng cây (`tree_predictions`) dùng để tính phiếu bầu cho M5.

### 5.2. Giao thức đánh giá

Dùng chung benchmark và độ đo tie-aware của nhóm (42 mạch × 28 thiết bị = 1.176 cặp):

- **Test A:** mạch chưa thấy, 5 fold theo mạch, 28 ứng viên.
- **Test A4:** như Test A nhưng chỉ 4 ứng viên.
- **Test B:** thiết bị chưa thấy, huấn luyện trên 24 thiết bị tổng hợp, kiểm thử trên 4 fake
  backend thật.

Model C chạy 5 seed; so sánh cặp bằng paired bootstrap.

---

## 6. Kết quả so sánh các mô hình

Spearman trung bình (Model C: trung bình 5 seed):

| Mô hình | Test A | Test A4 | Test B |
|---|---:|---:|---:|
| Baseline A cũ (chỉ cổng) | 0,800 | 0,796 | 0,245 |
| **Baseline A (cổng + đọc)** | **0,919** | **0,864** | **0,593** |
| Baseline B (layer quality) | 0,790 | 0,791 | 0,198 |
| Baseline calibration | 0,859 | 0,646 | 0,287 |
| Ranker pairwise (Thuận) | 0,894 | 0,802 | 0,395 |
| Ranker listwise (Thuận) | 0,894 | 0,794 | 0,374 |
| **Model C (Random Forest)** | **0,888** | **0,808** | **0,593** |
| Model C bỏ đặc trưng vật lý | 0,886 | 0,803 | 0,509 |

Top-1 (tie-tolerant): Test A – Model C 0,505, Baseline A cũ 0,619, Baseline A (cổng + đọc) 0,762;
Test B – Model C 0,562, Baseline A cũ 0,333, Baseline A (cổng + đọc) 0,524.

### 6.1. Ảnh hưởng của sai số đọc (`scripts/run_readout_ablation.py`)

Baseline A (cổng + đọc) so với Baseline A cũ, kiểm định cặp theo mạch (`model_a_readout_paired.csv`):

| Test | Spearman cũ → mới | Chênh [KTC 95%] | nDCG@2 cũ → mới |
|---|---|---|---|
| A (28 ứng viên) | 0,800 → 0,919 | +0,119 [0,083; 0,159] | 0,879 → 0,950 |
| A4 (4 ứng viên) | 0,796 → 0,864 | +0,068 [−0,010; 0,145] | 0,940 → 0,974 |
| B (4 fake backend) | 0,245 → 0,593 | +0,347 [0,171; 0,535] | 0,794 → 0,890 |

Kiểm chứng độc lập trên ground truth M3 (60 mạch, nhiễu `from_backend` của 4 fake backend,
`data/results/model_a_readout_m3.csv`): Spearman 0,107 → 0,513 (+0,406 [0,213; 0,594]); theo họ
mạch: BV −0,600 → 0,872, GHZ 0,067 → 0,933, QAOA 0,234 → 0,933, Random 0,138 → 0,439, QFT
0,133 → 0,000 (QFT gần như không phân biệt được giữa các backend).

So với Model C (cùng các mạch, Model C trung bình 5 seed):

| Test | Spearman: A mới / Model C | Chênh [KTC 95%] | Top-1 tie-tolerant: A mới / Model C |
|---|---|---|---|
| A | 0,919 / 0,888 | +0,031 [−0,005; 0,061] | 0,762 / 0,505 (+0,257 [0,119; 0,395]) |
| A4 | 0,864 / 0,808 | +0,056 [−0,014; 0,129] | 0,810 / 0,771 |
| B | 0,593 / 0,593 | 0,000 [−0,125; 0,124] | 0,524 / 0,562 |

### 6.2. Kiểm định cặp của Model C (paired bootstrap)

- Test B: Model C hơn Baseline A cũ +0,347 [0,154; 0,544], hơn pairwise +0,198 [0,044; 0,352],
  hơn listwise +0,219 [0,061; 0,380]. Khoảng tin cậy không chứa 0.
- Test A: Model C hơn Baseline A cũ +0,088 [0,046; 0,141], nhưng không khác có ý nghĩa so với
  pairwise/listwise (−0,006) và baseline calibration (+0,029).
- Top-1 trên Test A: Model C kém Baseline A cũ −0,114 [−0,262; 0,033], không có ý nghĩa thống kê.

**Phân tích thêm** (`data/benchmark/model_c_*.csv`):

- Learning curve (5/10/20/33 mạch huấn luyện): 0,855 / 0,882 / 0,870 / 0,885 trên Test A.
- Độ nhạy siêu tham số: Test A 0,857–0,890; Test B 0,532–0,611.
- Đặc trưng quan trọng nhất: độ sâu (0,259), số cổng 1 qubit (0,148), sai số lớp trung bình
  (0,130), số cổng 2 qubit (0,105).

**Nhận xét.**

- Thiếu sai số đọc là lý do chính khiến Baseline A cũ yếu. Khi thêm vào, Baseline A không cần
  huấn luyện mà ngang Model C ở Test B và hơn Model C về top-1 ở Test A.
- Vì vậy lợi thế của Model C ở Test B chỉ đúng khi so với Baseline A cũ và các ranker học khác
  (pairwise, listwise); không nên tuyên bố Model C vượt mô hình vật lý.
- Ở Test A, Model C ngang các ranker học khác.
- Feature `log_success_probability` mà Model C dùng vẫn là bản chỉ có cổng, để kết quả đã báo cáo
  không đổi. Thêm `log_success_with_readout` vào feature của Model C là hướng thử tiếp theo.
 Lý do chọn Random Forest: dữ liệu nhỏ, dạng bảng; các mô hình chuỗi
LSTM/Transformer của nhóm cho kết quả thấp hơn trên Test A (−0,134 và 0,549).

---

## 7. M5 – Prototype công cụ khuyến nghị backend

**Mã nguồn:** `app/streamlit_app.py` (giao diện), `src/recommender/core.py` (xử lý)

**Chạy:** `streamlit run app/streamlit_app.py`

### 7.1. Chức năng

- **Đầu vào:** mạch mẫu 3–5 qubit hoặc dán OpenQASM 2/3 (2–5 qubit). Phép đo ở cuối mạch
  được bỏ trước khi tính. Mạch dưới 2 hoặc trên 5 qubit, mạch rỗng, mạch có đo giữa mạch /
  reset / cổng có điều kiện bị từ chối kèm thông báo tiếng Việt.
- **Mạch mẫu:** GHZ, QFT, Random và, từ 23/12/2026, hai họ thuật toán của bộ mạch M1:
  - **Bernstein–Vazirani:** n − 1 qubit đầu vào + 1 qubit phụ; người dùng nhập chuỗi bí mật
    n − 1 bit (mặc định như `BV_CONFIGS`: 10, 101, 1011).
  - **QAOA MaxCut:** đồ thị ring hoặc line, số lớp p từ 1 đến 3, góc cố định như
    `src/benchmark/additional_circuits.py`.
  Hai họ này không có trong 42 mạch huấn luyện Model C, nên kết quả là ngoại suy; app ghi chú
  điều này và khuyên đối chiếu Aer.
- **Xử lý:** transpile mạch cho từng backend (optimization level 1, seed 42), tạo đúng hàng
  đặc trưng như `build_feature_table`, rồi dự đoán bằng Model C huấn luyện trên toàn bộ 1.176 cặp.
- **Đầu ra:** backend khuyến nghị, mức tin cậy, bảng và biểu đồ xếp hạng 4 backend (fidelity
  dự đoán, phiếu hạng 1, hạng theo Baseline A, số cổng, độ sâu, sai số đọc và cổng 2 qubit
  trung bình), giới hạn của công cụ, và tùy chọn đối chiếu với mô phỏng Aer.

### 7.2. Mức tin cậy

Kết hợp bốn tín hiệu:

1. Phiếu bầu của cây: tỷ lệ cây chọn cùng backend hạng 1.
2. Đồng thuận với Baseline A (cổng + đọc, từ 22/12/2026) về backend hạng 1.
3. Khoảng cách fidelity dự đoán giữa hạng 1 và hạng 2.
4. Cảnh báo: số qubit, độ sâu hoặc số cổng 2 qubit vượt vùng dữ liệu huấn luyện (dự đoán
   là ngoại suy), hoặc hai backend đầu chênh dưới 1% (gần như hòa).

Quy tắc:

- Có cảnh báo: **Trung bình** nếu phiếu ≥ 0,6 và đồng thuận với Baseline A, ngược lại **Thấp**.
- Không có cảnh báo: **Cao** khi phiếu ≥ 0,7, đồng thuận và khoảng cách ≥ 0,03;
  **Trung bình** khi phiếu ≥ 0,5; còn lại là **Thấp**.

Hiệu chỉnh out-of-fold trên 42 mạch × 3 seed (`scripts/calibrate_confidence.py`,
`data/benchmark/recommender_confidence.csv`):

| Mức | Số trường hợp | Top-1 đúng (tie-tolerant) |
|---|---:|---:|
| Thấp | 23 | 27% |
| Trung bình | 19 | 64% |
| Cao | 0 | – |

Ứng dụng hiển thị tỷ lệ này cạnh mức tin cậy để người dùng biết độ tin cậy thực tế.

Khi chuyển tín hiệu đồng thuận sang Baseline A có sai số đọc, bảng trên không đổi (trong benchmark
không có cảnh báo, và chưa ca nào đủ điều kiện mức Cao), nhưng tín hiệu này trở nên có ý nghĩa: khi
Model C và Baseline A đồng thuận, top-1 đúng 49% so với 35% khi không đồng thuận. Với Baseline A cũ
thì ngược lại (28% và 61%), tức tín hiệu cũ làm sai lệch mức tin cậy. Bây giờ một mạch mới có thể
đạt mức "Cao" trong app (ví dụ GHZ 4 qubit), nhưng mức này chưa có số liệu hiệu chỉnh lịch sử.

### 7.3. Kiểm chứng

- Đặc trưng do công cụ tạo khớp với bảng benchmark: 3.696 giá trị (42 mạch × 4 thiết bị ×
  22 đặc trưng), 0 sai lệch; test cũng kiểm tra hai cột sai số đọc.
- Lỗi đã sửa: Qiskit 2.6 trên Python 3.13 bị crash khi tạo mạch trong luồng ngắn của
  Streamlit, nên mọi thao tác Qiskit chạy qua một luồng worker cố định (`run_in_worker`).
  Bộ đọc OpenQASM 2 không nhận `sx`, `cp`, `cu`, `rzz`, nên đã bật
  `qasm2.LEGACY_CUSTOM_INSTRUCTIONS`.
- 17 test mới trong `tests/test_model_c.py` và `tests/test_recommender.py` (thêm 2 test cho mạch mẫu
  Bernstein–Vazirani và QAOA ngày 23/12/2026).

---

## 8. Cấu trúc file

```text
src/
├── benchmark/physics.py                    # gate_success, readout_success, gate_readout_success, layer_quality
├── transpilation/transpile_circuits.py     # transpile theo backend
├── models/
│   ├── check_model_a_inputs.py             # kiểm tra calibration cho Baseline A
│   ├── check_all_circuit_layers.py         # trích xuất lớp cho Baseline B
│   ├── model_a.py                          # Baseline A (cổng + đọc)
│   ├── model_b.py                          # Baseline B
│   └── model_c.py                          # Model C (Random Forest)
└── recommender/core.py                     # lõi của M5

app/streamlit_app.py                        # giao diện M5

scripts/
├── run_model_c.py                          # đánh giá Model C nhiều seed
├── run_readout_ablation.py                 # Baseline A có/không sai số đọc, so với Model C
└── calibrate_confidence.py                 # hiệu chỉnh mức tin cậy

data/
├── processed/                              # điểm Baseline A/B, đặc trưng lớp
├── results/model_a_readout_m3.csv          # sai số đọc trên ground truth M3
└── benchmark/
    ├── model_a_readout.csv                 # Baseline A có/không sai số đọc theo test
    ├── model_a_readout_paired.csv          # kiểm định cặp (với bản cũ và với Model C)
    ├── model_c_results.csv                 # kết quả theo test
    ├── model_c_paired.csv                  # kiểm định cặp
    ├── model_c_importance.csv              # độ quan trọng đặc trưng
    ├── model_c_learning.csv                # learning curve
    ├── model_c_sensitivity.csv             # độ nhạy siêu tham số
    └── recommender_confidence*.csv         # hiệu chỉnh mức tin cậy

tests/test_model_c.py, tests/test_recommender.py, tests/test_readout.py
```

---

## 9. Giới hạn

1. Nhãn là fidelity mô phỏng Aer; 24/28 thiết bị là biến thể tổng hợp chỉ có nhiễu
   depolarizing. Chưa kiểm chứng trên phần cứng IBM thật.
2. Benchmark chỉ có 42 mạch (36 Random, 3 GHZ, 3 QFT); các mạch QFT gần như không phân biệt
   được giữa các backend.
3. Test B chỉ có 4 thiết bị ứng viên nên khoảng tin cậy rộng.
4. Cả hai baseline giả định lỗi độc lập, bỏ qua crosstalk, lỗi tương quan và decoherence lúc
   qubit chờ. Baseline B chưa có sai số đọc; Baseline A đã có từ 22/12/2026.
5. Baseline B là chỉ số tự xây dựng theo ý tưởng EPLG, không phải EPLG chính thức của IBM.
6. Model C chỉ hơn rõ Baseline A **cũ** và các ranker học khác ở Test B; Baseline A có sai số
   đọc thì ngang Model C ở Test B và hơn Model C về top-1 ở Test A.
7. M5 chỉ xếp hạng 4 fake backend 5 qubit; mức tin cậy "Cao" chưa có số liệu hiệu chỉnh lịch sử.

## 10. Tái tạo kết quả

Chạy từ thư mục gốc của repo, sau khi kích hoạt môi trường:

```bash
# Baseline A/B (mọi mạch trong data/transpiled)
python -m src.models.check_model_a_inputs
python -m src.models.check_all_circuit_layers
python -m src.models.model_a
python -m src.models.model_b

# Model C và so sánh trên benchmark chung
python -m scripts.run_benchmark_eval
python -m scripts.run_model_c
python -m scripts.calibrate_confidence
python -m scripts.run_readout_ablation      # sai số đọc: benchmark, Model C, ground truth M3

# Kiểm thử và ứng dụng
python -m unittest tests.test_model_c tests.test_recommender tests.test_readout tests.test_physics
streamlit run app/streamlit_app.py
```

Nếu thiếu `data/benchmark/transpiled/*.qpy` (bị gitignore), chạy
`python -m scripts.build_benchmark` một lần trước. Cột sai số đọc trong `features.csv` được tạo bởi
`src.benchmark.features.write_feature_table` (cần thư mục `transpiled/` đó).
