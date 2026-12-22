## 1. Mục đích và phạm vi
 
Dự án **rank-based-backend-recommendation** cần đề xuất backend lượng tử
phù hợp cho một quantum circuit. Bản mở rộng này dựa **trực tiếp** trên
các mạch và bảng calibration có trong repository được cung cấp; không
thay thế mã gốc.
 
Pipeline mới gồm:
 
```
10 quantum circuits (.qpy) ──────┐
                                 ├── Noise Simulation (AerSimulator.from_backend)
4 fake backends (calibration) ────┘         │
                                          ▼
                      noise_simulation_runs.csv (mỗi seed)
                                          │
                                          ▼
                      noise_simulation_summary.csv (mean/std)
                                          │
                                          ▼
                      ground_truth.csv (xếp hạng đo bằng simulation)
 
circuit_features.csv + calibration/*.csv
                  │
                  ▼
       baseline_predictions.csv (ước lượng từ calibration, độc lập labels)
                  │
                  └──────────┬────────── ground_truth.csv
                             ▼
                     ranking/evaluate.py
                             ▼
        ranking_metrics_per_circuit.csv + ranking_metrics_summary.csv
```
 
## 2. Dữ liệu đầu vào
 
-   `data/circuits/*.qpy`: GHZ_3/5, QFT_3/5, RANDOM_3/5 với seed
    42/100/202 (**10 circuits**).
-   `data/circuits/circuit_features.csv`: đặc trưng của từng mạch; mã
    `circuit_id` phải trùng stem file `.qpy`.
-   `data/calibration/backend_summary.csv`: backend, số qubit, coupling
    map, basis gates.
-   `data/calibration/qubit_calibration.csv`: T1, T2, readout error.
-   `data/calibration/gate_calibration.csv`: error của gate và duration.
-   Fake devices hiện có trong base: `fake_manila`, `fake_lima`,
    `fake_athens`, `fake_belem`, mỗi backend **5 qubit**.
**Nguồn noise:** simulator lấy mô hình noise bằng
`AerSimulator.from_backend(fake_backend)`; mô hình backend/calibration
được Qiskit Aer xây dựng từ dữ liệu fake backend, gồm lỗi gate, readout
và các thông số relaxation được hỗ trợ. **Không phải kết quả đo từ máy
IBM thật trong thời gian thực**. CSV calibration còn được dùng cho
baseline độc lập.
 
## 3. Phần công việc Member 1 -- Backend Calibration và Quantum Circuit Dataset
 
Member 1 phụ trách chuẩn bị dữ liệu đầu vào cho toàn bộ pipeline: thu
thập thông số calibration từ bốn fake backends, tạo bộ quantum circuits,
trích xuất đặc trưng mạch và lưu mạch ở định dạng QPY để các thành viên
khác có thể tái sử dụng.
 
### 3.1. Kiểm tra và lựa chọn fake backends
 
Dự án sử dụng bốn backend giả lập có sẵn trong `qiskit-ibm-runtime`:
 
| Backend | Số qubit | Đặc điểm topology |
|---------|---------:|-------------------|
| `fake_manila` | 5 | Coupling map dạng tuyến tính |
| `fake_lima` | 5 | Coupling map có nhánh |
| `fake_athens` | 5 | Coupling map dạng tuyến tính |
| `fake_belem` | 5 | Coupling map có nhánh |
 
Các backend được khởi tạo trực tiếp từ các lớp fake provider, không cần
tải riêng thiết bị hoặc calibration file từ IBM Quantum. Mục đích của
bước kiểm tra là xác nhận có thể import backend, đọc số qubit, basis
gates và coupling map trước khi thu thập dữ liệu.
 
Ví dụ import:
 
```python
from qiskit_ibm_runtime.fake_provider import (
    FakeManilaV2,
    FakeLimaV2,
    FakeAthensV2,
    FakeBelemV2,
)
 
backends = {
    "fake_manila": FakeManilaV2(),
    "fake_lima": FakeLimaV2(),
    "fake_athens": FakeAthensV2(),
    "fake_belem": FakeBelemV2(),
}
```
 
### 3.2. Thu thập backend calibration
 
Mã thu thập calibration nằm trong
`src/calibration/collect_calibration.py`. Thông tin được đọc từ cấu hình
backend (`backend.target`) và thuộc tính qubit mà Qiskit cung cấp.
 
Dữ liệu được xuất thành ba tệp:
 
| Tệp | Nội dung |
|-----|----------|
| `data/calibration/backend_summary.csv` | Tên backend, số qubit, coupling map và basis gates |
| `data/calibration/qubit_calibration.csv` | Thông số từng qubit như T1, T2 và readout error |
| `data/calibration/gate_calibration.csv` | Gate, qubit liên quan, gate error và duration nếu backend cung cấp |
 
Ý nghĩa các thông số chính:
 
-   **T1:** thời gian thư giãn năng lượng của qubit.
-   **T2:** thời gian mất coherence/pha của qubit.
-   **Readout error:** xác suất phép đo đọc sai trạng thái qubit.
-   **Gate error:** mức lỗi được mô tả cho một phép toán lượng tử trên
    backend.
-   **Gate duration:** thời gian thực thi gate nếu thông tin này có
    trong calibration.
Các giá trị được thu thập từ fake backend snapshot, không phải dữ liệu
calibration trực tiếp theo thời gian thực của máy lượng tử IBM. Một số
trường có thể không được backend cung cấp; khi đó cần giữ giá trị thiếu
thay vì tự gán một giá trị giả.
 
### 3.3. Tạo bộ quantum circuits
 
Các hàm tạo mạch được tổ chức trong `src/circuits/`:
 
-   `ghz.py`: tạo mạch GHZ.
-   `qft.py`: tạo mạch Quantum Fourier Transform.
-   `random_circuit.py`: tạo mạch ngẫu nhiên có seed cố định.
Bộ dữ liệu gồm 10 mạch:
 
| Circuit ID | Loại mạch | Số qubit | Cấu hình |
|------------|-----------|---------:|----------|
| `GHZ_3` | GHZ | 3 | 3 qubit |
| `GHZ_5` | GHZ | 5 | 5 qubit |
| `QFT_3` | QFT | 3 | 3 qubit |
| `QFT_5` | QFT | 5 | 5 qubit |
| `RANDOM_3_42` | Random | 3 | Seed 42 |
| `RANDOM_3_100` | Random | 3 | Seed 100 |
| `RANDOM_3_202` | Random | 3 | Seed 202 |
| `RANDOM_5_42` | Random | 5 | Seed 42 |
| `RANDOM_5_100` | Random | 5 | Seed 100 |
| `RANDOM_5_202` | Random | 5 | Seed 202 |
 
**GHZ circuit:** áp dụng Hadamard lên qubit đầu tiên, sau đó dùng các
cổng CNOT nối tuần tự các qubit để tạo trạng thái liên đới GHZ.
 
**QFT circuit:** sử dụng Hadamard và controlled-phase (`cp`) theo từng
cặp qubit, sau đó hoán đổi các qubit đối xứng để hoàn thành thứ tự đầu
ra theo cách cài đặt của dự án.
 
**Random circuit:** sử dụng `qiskit.circuit.random.random_circuit`, với
số qubit, độ sâu và seed được chỉ định. Seed cố định giúp tái tạo cùng
một mạch khi chạy lại hoặc khi các thành viên khác cần sử dụng dữ liệu.
 
Các mạch được tạo chưa gắn measurement ở bước lưu QPY. Measurement được
thêm trong bước noise simulation để có thể tính phân phối kết quả đo.
 
### 3.4. Trích xuất đặc trưng circuit
 
File `src/circuits/extract_features.py` đọc/tạo các mạch và trích xuất
thông tin để tạo `data/circuits/circuit_features.csv`.
 
Các trường đặc trưng gồm:
 
| Trường | Ý nghĩa |
|--------|---------|
| `circuit_id` | Mã định danh duy nhất của circuit |
| `circuit_type` | Loại mạch: GHZ, QFT hoặc RANDOM |
| `num_qubits` | Số qubit logic |
| `depth` | Độ sâu mạch theo Qiskit |
| `num_gates` | Tổng số gate được tính, không bao gồm barrier, measure và delay |
| `single_qubit_gates` | Số gate một qubit |
| `two_qubit_gates` | Số gate hai qubit |
| `h_count`, `cx_count`, `cp_count`, `swap_count` | Số lần xuất hiện của các gate tương ứng |
| `gate_composition` | Phân bố các loại gate, lưu dưới dạng JSON string |
| `random_seed` | Seed đối với random circuit; để trống với mạch không ngẫu nhiên |
 
Các đặc trưng này mô tả độ phức tạp và thành phần gate của mạch. Chúng
được dùng làm đầu vào cho baseline và các mô hình ranking ở những phần
tiếp theo. `circuit_id` phải trùng với tên file QPY tương ứng để ghép dữ
liệu chính xác.
 
### 3.5. Lưu và chia sẻ circuit bằng QPY
 
File `src/circuits/save_circuits.py` lưu từng circuit thành một tệp
`.qpy` trong `data/circuits/`, ví dụ `GHZ_3.qpy` hoặc `QFT_5.qpy`.
 
QPY là định dạng tuần tự hóa của Qiskit, giúp lưu cấu trúc circuit để
thành viên khác có thể nạp lại mà không cần tự viết lại hàm tạo mạch. Ví
dụ:
 
```python
from qiskit import qpy
 
with open("data/circuits/GHZ_3.qpy", "rb") as file:
    circuit = qpy.load(file)[0]
```
 
Khi chia sẻ repository, nhóm cần commit mã nguồn tạo mạch, file đặc
trưng CSV và các file QPY cần thiết. Không cần tải hoặc commit riêng các
lớp fake backend từ IBM vì chúng được cung cấp thông qua package
`qiskit-ibm-runtime`.
 
### 3.6. Kiểm tra tính nhất quán và bàn giao
 
Trước khi bàn giao dữ liệu cho các thành viên khác, cần kiểm tra:
 
1.  Có đủ 4 backend và mỗi backend có 5 qubit.
2.  Ba CSV calibration có đúng tên và nằm trong `data/calibration/`.
3.  Có đủ 10 file `.qpy` và tên file khớp với `circuit_id`.
4.  `circuit_features.csv` có 10 dòng dữ liệu tương ứng với 10 circuit.
5.  Có thể nạp lại ít nhất một file QPY và đọc được `num_qubits`,
    `depth` và `count_ops()`.
Các artifact của Member 1 là đầu vào cho noise simulation, baseline và
ranking evaluation. Vì vậy, cần giữ thống nhất tên backend,
`circuit_id`, cấu trúc thư mục và phiên bản Qiskit giữa các thành viên.
 
## 4. Phần công việc Member 2 -- Baseline Models và Backend Ranking

> Mô tả kỹ thuật chung của baseline độc lập có từ trước xem ở mục 9. Mọi con số dưới đây
> lấy từ `data/benchmark/eval_results.csv` (Baseline A/B, ranker học) và
> `data/benchmark/model_c_*.csv` (Model C); chưa có kết quả nào trên phần cứng thật.

### 4.1. Mục tiêu và phạm vi

Member 2 xây dựng các phương pháp dự đoán điểm backend và xếp hạng backend cho từng quantum
circuit, chỉ từ calibration và đặc trưng circuit.

**Phạm vi thực hiện:**

-   Baseline A và Baseline B: tính điểm vật lý (`src/benchmark/physics.py`, chạy qua
    `src/models/model_a.py`, `src/models/model_b.py`).
-   Model C (Random Forest, scikit-learn): `src/models/model_c.py`, đánh giá nhiều seed bằng
    `scripts/run_model_c.py`.
-   Cả ba được chấm trên cùng bộ benchmark 42 mạch × 28 thiết bị và cùng độ đo tie-aware
    (mục 15), nên số liệu so sánh trực tiếp được.

### 4.2. Dữ liệu đầu vào

| Tệp dữ liệu | Mục đích sử dụng | Trạng thái |
|-------------|------------------|------------|
| `data/calibration/gate_calibration.csv` | Gate error của 4 backend thật cho `model_a.py`, `model_b.py` | Đã dùng |
| `data/benchmark/devices.json` | Calibration của 28 thiết bị (4 thật + 24 tổng hợp) | Đã dùng (qua bảng feature) |
| `data/benchmark/features.csv` | Bảng 1 176 cặp mạch-thiết bị: feature và nhãn | Đã dùng cho Model C |
| `data/benchmark/ground_truth.csv` | `mean_fidelity` làm nhãn huấn luyện của Model C | Chỉ dùng ở các fold huấn luyện, không bao giờ ở fold kiểm thử |
| `data/benchmark/splits.json` | 5 fold nhóm theo mạch; 4 thiết bị thật là tập Test B | Đã dùng |

### 4.3. Baseline A -- Xác suất thành công của cổng và phép đọc

-   **File triển khai:** `src/models/model_a.py`; công thức ở `src/benchmark/physics.py`
    (`gate_success`, `readout_success`, `gate_readout_success`).
-   **Ý tưởng:** circuit chạy đúng khi mọi cổng thành công **và** mọi qubit được đọc đúng; các lỗi độc lập.
-   **Công thức (từ 22/12/2026):**
    `log P_A = Σ_cổng log(1 − ε_gate) + Σ_qubit được đo log(1 − ε_readout)`, bỏ `barrier`, `measure`,
    `delay` ở phần cổng; `ε_gate` lấy theo từng gate và từng cặp qubit vật lý, `ε_readout` theo từng
    qubit vật lý (`qubit_calibration.csv`, hoặc `readout_error` của thiết bị trong benchmark).
-   **Qubit được đo:** các qubit vật lý giữ qubit logic sau biên dịch
    (`layout.final_index_layout`), đúng nơi mô phỏng nhãn đặt `measure_all` (trùng ở 167/168 cặp
    mạch × họ thiết bị của benchmark; cặp còn lại là `RANDOM_4_21` trên `fake_athens`).
-   **Bản cũ (11/2026) chỉ có phần cổng**, không có sai số đọc, nên xếp sai khi một thiết bị có cổng tốt
    nhưng đọc kém. Bản cũ vẫn được giữ để so sánh: cột `log_success_probability` (feature của các mô hình
    học, không đổi) và mô hình `model_a_gate_success` trong các bảng kết quả; bản mới là cột
    `log_success_with_readout` và mô hình `model_a_gate_readout`. Số hạng đọc trung bình theo thiết bị
    cũng có trong `calibration_baseline_score` (`(1−p1)^n1 · (1−p2)^n2 · (1−p_readout)^n`).
-   **Cách chuyển score thành ranking:** xếp giảm dần theo score; hòa thì theo tên backend
    (`rank_within_group`, xác định).

### 4.4. Baseline B -- EPLG-like / Circuit-aware Baseline

-   **File triển khai:** `src/models/model_b.py`; `physics.py::layers`, `layer_quality`.
-   **Ý tưởng:** xét circuit theo từng lớp (DAG layer) thay vì từng cổng riêng lẻ.
-   **Công thức:** với mỗi lớp, `layer_error = 1 − Π(1 − ε)` trên các cổng của lớp; điểm là
    `mean_layer_error` (thấp là tốt), kèm `max_layer_error` và `layer_error_std`.
-   **Các thông số calibration sử dụng:** gate error theo qubit/cặp qubit. Không dùng T1/T2 hay sai số đọc.
-   **Khác Baseline A:** gộp theo lớp nên các cổng chạy song song không bị cộng dồn như chuỗi
    tuần tự. Đây là xấp xỉ "kiểu EPLG" từ calibration, không phải layer fidelity đo bằng thực nghiệm.

### 4.5. Model C -- Machine Learning (Random Forest)

-   **File triển khai:** `src/models/model_c.py` (`RandomForestRanker`), `scripts/run_model_c.py`.
-   **Thư viện và phiên bản:** scikit-learn 1.9.1 (`RandomForestRegressor`).
-   **Input features:** 22 cột `FEATURE_COLUMNS` của `src/benchmark/features.py`: 8 cột cấu trúc circuit (số qubit, depth,
    số cổng 1q/2q trước và sau biên dịch), 7 cột calibration thiết bị (trung bình/lớn nhất của sai
    số 1q, 2q, đọc, bậc kết nối), 6 cột vật lý (kết quả Baseline A/B) và `calibration_baseline_score`.
-   **Target/label:** `y = log10(1 − F + 10⁻³)` với F là `mean_fidelity` mô phỏng. Thang log để
    GHZ (F ≈ 0,9) và QFT (F ≈ 0,999) cùng được học; xếp hạng theo `−y`.
-   **Cách chia train/test:** Test A: 5 fold nhóm theo mạch (`splits.json`), mạch kiểm thử
    không có mặt trong huấn luyện. Test B: huấn luyện trên 24 thiết bị tổng hợp, kiểm thử trên 4 backend thật.
-   **Các tham số Random Forest:** `n_estimators=300`, `min_samples_leaf=2`, `max_features=0.5`,
    `max_depth` không giới hạn. Cố định trước, không chỉnh trên dữ liệu kiểm thử. 5 seed (0–4).
-   **Cách tạo ranking:** dự đoán `y` cho từng backend ứng viên của một mạch, xếp theo `−y`; độ lệch giữa các cây dùng làm độ bất định.

### 4.6. Kết quả và kiểm thử

| Nội dung kiểm tra | Kết quả thực tế | Bằng chứng / tệp output |
|-------------------|-----------------|-------------------------|
| Baseline A chạy thành công | Có, 42 mạch × 28 thiết bị | `eval_results.csv`, `data/processed/model_a_scores.csv`, `tests/test_physics.py` |
| Baseline B chạy thành công | Có | `eval_results.csv`, `data/processed/model_b_scores.csv` |
| Random Forest chạy thành công | Có, 5 seed × 3 bài test | `model_c_results.csv`, `tests/test_model_c.py` |
| Tạo ranking cho mỗi circuit | Có, 42/42 mạch | `model_c_results.csv` |
| Xử lý missing/invalid data | Gate error ngoài [0,1) gây `ValueError` (`physics.py`); NaN/inf đổi thành 0 trước khi đưa vào forest | `physics._validated`, `RandomForestRanker._clean` |

**Spearman (trung bình 5 seed của Model C; `±` là độ lệch giữa các seed):**

| Mô hình | Test A (28 ứng viên) | Test A4 (4 ứng viên) | Test B (thiết bị thật chưa thấy) |
|---------|----------------------|----------------------|----------------------------------|
| Baseline calibration | 0,859 | 0,646 | 0,287 |
| Baseline A cũ (chỉ cổng) | 0,800 | 0,796 | 0,245 |
| **Baseline A (cổng + đọc)** | **0,919** | **0,864** | **0,593** |
| Baseline B (layer) | 0,790 | 0,791 | 0,198 |
| Pairwise logistic | 0,894 | 0,802 | 0,395 |
| Listwise softmax | 0,893 | 0,794 | 0,374 |
| **Model C (RF)** | 0,888 ± 0,003 | 0,808 ± 0,016 | **0,593 ± 0,025** |

Top-1 tie-tolerant của Model C: 0,505 (A), 0,771 (A4), 0,562 (B); Baseline A cũ: 0,619, 0,714, 0,333;
Baseline A (cổng + đọc): 0,762, 0,810, 0,524.

**Thêm sai số đọc vào Baseline A** (`scripts/run_readout_ablation.py`, `model_a_readout*.csv`):

-   So với Baseline A cũ, Spearman tăng +0,119 [0,083; 0,159] ở Test A và +0,347 [0,171; 0,535] ở Test B.
    Ở Test A4 tăng +0,068 nhưng khoảng tin cậy chứa 0 [−0,010; 0,145].
-   So với Model C, Baseline A mới **ngang hoặc hơn**: Test A +0,031 [−0,005; 0,061] (Spearman),
    top-1 tie-tolerant +0,257 [0,119; 0,395], nDCG@2 +0,046 [0,020; 0,078]; Test B bằng nhau
    (0,593 và 0,593, chênh 0,000 [−0,125; 0,124]).
-   Kiểm chứng độc lập trên ground truth M3 (`data/results/ground_truth.csv`, 60 mạch gồm BV và QAOA,
    nhiễu `from_backend` của 4 fake backend): Spearman 0,107 → 0,513 (+0,406 [0,213; 0,594]), nDCG@2
    0,701 → 0,841; tăng ở BV, GHZ, QAOA và Random, không tăng ở QFT (`data/results/model_a_readout_m3.csv`).

**Kiểm định ghép cặp (bootstrap theo mạch, khoảng tin cậy 95%, `model_c_paired.csv`):**

-   Test B, Spearman: Model C hơn Baseline A **+0,347** [0,154; 0,544], hơn pairwise +0,198
    [0,044; 0,352], hơn listwise +0,219 [0,061; 0,380]. Khoảng tin cậy đều loại trừ 0.
-   Test A: Model C hơn Baseline A **+0,088** [0,046; 0,141], nhưng **ngang** pairwise/listwise
    (−0,006, khoảng tin cậy chứa 0) và ngang baseline calibration (+0,029 [−0,008; 0,065]).
-   Top-1 tie-tolerant ở Test A: Model C kém Baseline A (−0,114 [−0,262; 0,033]), chưa có ý nghĩa thống kê.
-   Bỏ các feature vật lý (`forest_no_physics`): A 0,886, B 0,509; chênh ở B không có ý nghĩa
    (+0,084 [−0,013; 0,183]), nên chưa chứng minh được feature vật lý giúp Model C.

**Nhận xét:**

1.  Model C hơn rõ Baseline A **cũ** ở Test B, nhưng khoảng cách đó chủ yếu do Baseline A cũ thiếu sai số
    đọc: Baseline A (cổng + đọc) đạt đúng 0,593 ở Test B mà không cần huấn luyện. Vì vậy không nên
    tuyên bố Model C vượt mô hình vật lý; lợi thế còn lại của Model C so với các ranker học khác (pairwise,
    listwise) ở Test B vẫn giữ nguyên.
2.  Trên mạch chưa thấy với thiết bị đã thấy (Test A), Model C ngang các ranker học của mục 15; không nên tuyên bố vượt.
3.  Kết quả không nhạy với siêu tham số: đổi `min_samples_leaf`, `max_features`, `n_estimators` cho
    Spearman 0,857–0,890 (A) và 0,532–0,611 (B) (`model_c_sensitivity.csv`).
4.  Đường cong học (số mạch huấn luyện 5/10/20/33, Test A): 0,855 / 0,882 / 0,870 / 0,885, bão hòa sớm.
5.  Độ quan trọng (impurity, thiên lệch về feature liên tục nên chỉ mang tính tham khảo): `depth` 0,26,
    `single_qubit_gates` 0,15, `mean_layer_error` 0,13, `two_qubit_gates` 0,11.

### 4.7. Artifact bàn giao

| Tệp | Nội dung | Trạng thái |
|-----|----------|------------|
| `src/models/model_c.py` | Random Forest ranker, giao diện tương thích `fit_out_of_fold` | Hoàn thành |
| `scripts/run_model_c.py` | Test A/A4/B nhiều seed, bootstrap ghép cặp, độ quan trọng, đường cong học, độ nhạy siêu tham số | Hoàn thành |
| `data/benchmark/model_c_results.csv` | Trung bình và độ lệch theo seed của mọi mô hình tham chiếu | Hoàn thành |
| `data/benchmark/model_c_paired.csv` | Bootstrap ghép cặp của Model C với các mô hình khác | Hoàn thành |
| `data/benchmark/model_c_{importance,learning,sensitivity}.csv` | Phân tích bổ sung | Hoàn thành |
| `tests/test_model_c.py` | Kiểm thử Model C | Hoàn thành |
| `src/benchmark/physics.py` (`readout_success`, `gate_readout_success`) | Baseline A có sai số đọc | Hoàn thành (22/12) |
| `scripts/run_readout_ablation.py` | So Baseline A cũ và mới trên Test A/A4/B, với Model C và trên ground truth M3 | Hoàn thành (22/12) |
| `data/benchmark/model_a_readout.csv`, `model_a_readout_paired.csv`, `data/results/model_a_readout_m3.csv` | Kết quả so sánh | Hoàn thành (22/12) |
| `tests/test_readout.py` | Kiểm thử công thức sai số đọc | Hoàn thành (22/12) |

### 4.8. Giới hạn và hướng cải thiện

-   Nhãn là mô phỏng Aer; thiết bị tổng hợp chỉ có nhiễu depolarizing nên không có relaxation, drift hay
    crosstalk. Test B thực chất đo khả năng chuyển từ nhiễu depolarizing sang nhiễu `from_backend` của 4 thiết bị
    thật, và chỉ có 4 ứng viên mỗi mạch.
-   Chỉ 42 mạch (36 Random, 3 GHZ, 3 QFT), 3–5 qubit; QFT không phân biệt được thiết bị.
    Khoảng tin cậy của top-1 rộng (SE ≈ 0,075).
-   Chưa kiểm chứng trên phần cứng thật.
-   Baseline A đã có sai số đọc (22/12/2026) nhưng vẫn giả định lỗi độc lập; chưa có crosstalk, lỗi tương
    quan, decoherence khi qubit chờ. Feature `log_success_probability` của các mô hình học vẫn là bản chỉ có
    cổng (để không làm đổi kết quả đã báo cáo); thêm `log_success_with_readout` vào feature của Model C là
    hướng thử tiếp theo.

## 5. Phần công việc Member 3 -- Noise Simulation, Ground Truth và Ranking Evaluation
 
> **Member 3 điền phần này.** Nội dung bên dưới là khung báo cáo. Cần
> xác nhận theo implementation và kết quả chạy thực tế trước khi hoàn
> thiện. Mô tả kỹ thuật chung xem ở các mục 7, 8 và 10.
 
### 5.1. Mục tiêu và phạm vi
 
Member 3 phụ trách mô phỏng ảnh hưởng của noise lên quantum circuits,
tạo simulation-derived ground truth và đánh giá chất lượng thứ hạng
backend.
 
**Phạm vi thực hiện:**
[Điền các chức năng Member 3 thực sự phụ trách.]
 
### 5.2. Noise Simulation
 
-   **File triển khai:**
    `[Điền đường dẫn file, ví dụ src/simulation/noise.py]`
-   **Simulator:** `[Điền simulator và phiên bản thực tế]`
-   **Backend noise model:** [Giải thích cách lấy noise model từ fake
    backend.]
-   **Circuit input:** [Nêu cách đọc QPY và thêm measurement.]
-   **Cấu hình mô phỏng:** [Điền shots, seeds, optimization level,
    transpiler seed.]
-   **Chỉ số tính toán:** [Nêu fidelity/TVD hoặc các chỉ số thực sự
    được code tính.]
-   **Cách lưu kết quả:** [Điền tên CSV và các cột quan trọng.]
### 5.3. Ground Truth Generation
 
-   **File triển khai:**
    `[Điền đường dẫn file, ví dụ src/ranking/ground_truth.py]`
-   **Định nghĩa ground truth:** [Giải thích ground truth được suy ra
    từ kết quả mô phỏng như thế nào.]
-   **Tiêu chí sắp xếp backend:** [Điền metric chính, chiều sắp xếp và
    quy tắc tie-break.]
-   **Relevance/label:** [Giải thích giá trị được dùng làm relevance
    hoặc label.]
-   **Lưu ý:** Nêu rõ đây là ground truth từ mô phỏng hay từ phần cứng
    thật; không gọi kết quả mô phỏng là số đo hardware thật.
### 5.4. Ranking Evaluation Metrics
 
-   **File triển khai:** `[Điền đường dẫn file metrics/evaluate]`
| Metric | Ý nghĩa trong project | Kết quả / ghi chú |
|--------|-----------------------|-------------------|
| Spearman correlation | [Điền cách diễn giải] | [Điền] |
| Kendall tau | [Điền cách diễn giải] | [Điền] |
| Top-1 accuracy | [Điền cách diễn giải] | [Điền] |
| Top-2 hit | [Điền cách diễn giải] | [Điền] |
| Precision@2 | [Điền cách diễn giải] | [Điền] |
| MRR | [Điền cách diễn giải] | [Điền] |
| NDCG@2 | [Điền cách diễn giải] | [Điền] |
| NDCG@all | [Điền cách diễn giải] | [Điền] |
 
**Cách đánh giá:**
[Điền cách ghép predicted ranking với ground-truth ranking, cách xử lý
thiếu backend/tie và cách tính trung bình.]
 
### 5.5. Pipeline và cách chạy
 
**Lệnh chạy:**
 
```bash
[Điền lệnh chạy thực tế từ thư mục gốc repository]
```
 
**Thứ tự thực thi:**
 
1.  [Điền bước đầu tiên.]
2.  [Điền bước tiếp theo.]
3.  [Điền bước tạo ground truth.]
4.  [Điền bước đánh giá ranking.]
### 5.6. Kết quả thực nghiệm
 
| Tệp output | Nội dung | Trạng thái |
|------------|----------|------------|
| `data/results/noise_simulation_runs.csv` | [Điền nội dung thực tế] | [Đã tạo/Chưa tạo] |
| `data/results/noise_simulation_summary.csv` | [Điền nội dung thực tế] | [Đã tạo/Chưa tạo] |
| `data/results/ground_truth.csv` | [Điền nội dung thực tế] | [Đã tạo/Chưa tạo] |
| `data/results/ranking_metrics_per_circuit.csv` | [Điền nội dung thực tế] | [Đã tạo/Chưa tạo] |
| `data/results/ranking_metrics_summary.csv` | [Điền nội dung thực tế] | [Đã tạo/Chưa tạo] |
 
**Kết quả nổi bật:**
[Điền số liệu thực tế, backend đứng đầu theo từng circuit hoặc metric
tổng hợp. Nếu chưa chạy được, ghi rõ nguyên nhân.]
 
**Nhận xét:**
[Phân tích kết quả, độ ổn định giữa các seeds, ảnh hưởng của shots và
các trường hợp ranking khác nhau.]
 
### 5.7. Kiểm thử và xác minh
 
| Kiểm thử | Kết quả thực tế | Ghi chú |
|----------|-----------------|---------|
| Unit tests | [PASS/FAIL/SKIP] | [Điền] |
| Qiskit integration tests | [PASS/FAIL/SKIP] | [Điền] |
| Simulation chạy với đủ backend | [Điền] | [Điền] |
| Ground truth có đủ circuit/backend | [Điền] | [Điền] |
| Ranking metrics được tính | [Điền] | [Điền] |
 
### 5.8. Giới hạn và hướng cải thiện
 
[Điền giới hạn của noise model, shot noise, fake backend calibration
snapshot, measurement basis, runtime và hướng cải thiện.]
 
## 6. Chạy dự án
 
Đứng tại **thư mục gốc** repo (nơi có `src`, `data`, `scripts`). Dùng
Python 3.11 theo `enviroment.yaml` của dự án.
 
```bash
python -m venv .venv
source .venv/bin/activate            # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install numpy pandas scipy 'qiskit>=2,<3' 'qiskit-aer>=0.15' 'qiskit-ibm-runtime>=0.35'
python -m unittest discover -s tests -v
python -m scripts.run_pipeline --shots 4096 --seeds 42 100 202 --optimization-level 1
```
 
**Quan trọng:** File `requirements.txt` gốc là UTF-16 (không phải
UTF-8), và bản dependency hiện có có thể không đồng bộ với Qiskit Aer.
Khuyến nghị dùng các lệnh cài tối thiểu bên trên hoặc chuẩn hóa riêng
dependency khi tích hợp CI. Việc import fake backend thuộc phiên bản
`qiskit_ibm_runtime` tương thích; nếu các lớp fake backend bị loại bỏ
trong bản tương lai, cần cập nhật provider tương ứng và kiểm chứng lại
mô hình nhiễu.
 
**Kết quả chạy mô phỏng phụ thuộc môi trường/Qiskit:** Có thể thay số
shots và seeds, nhưng phải giữ cấu hình giữa các backend khi so sánh.
 
## 7. Noise Simulation
 
File: `src/simulation/noise.py`.
 
Với mỗi `(circuit_id, backend_name)`:
 
1.  Đọc mạch QPY, tính phân phối xác suất đo lý tưởng `p(x)` bằng
    `Statevector.from_instruction` (trước measurement).
2.  Sao chép circuit, thêm đo tất cả qubit logic, `transpile` theo
    topology, basis gates của backend với `optimization_level` và
    `seed_transpiler=42`.
3.  Tạo `AerSimulator.from_backend(backend)` để áp dụng noise từ fake
    backend.
4.  Chạy nhiều lần với `seed_simulator` khác nhau, mỗi lần `shots=4096`
    mặc định, lấy `counts` và chuẩn hóa thành phân phối quan sát `q(x)`.
5.  Tính độ tương đồng phân phối (classical distribution fidelity), TVD,
    lưu cả counts gốc và thống kê mean/std.
Công thức:
 
-   **Distribution fidelity**: `F(p,q) = (Σ_x sqrt(p(x) q(x)))²` (0..1;
    **không phải** quantum state fidelity).
-   **Total variation distance**: `TVD(p,q) = 1/2 Σ_x |p(x)-q(x)|`
    (0..1, càng thấp càng tốt).
Lưu ý: chỉ số dựa trên phân phối đo ở computational basis; nó không đo
được đầy đủ sự khác biệt quantum phase/coherence. Với mạch QFT cụ thể,
distribution fidelity vẫn là một proxy thực nghiệm, không thay cho
state/process fidelity. Circuit có gate count nhiều, topology không khớp
có thể cần SWAP và noise cao hơn.
 
**Shot noise:** kết quả đo hữu hạn shots có sai số thống kê; ngay cả mô
phỏng lý tưởng cũng có thể có `F < 1`. Nên dùng nhiều seeds và phân tích
CI khi đánh giá chính thức. Cùng số shots, seeds, optimization level
được dùng cho tất cả backend.
 
## 8. Ground Truth
 
File: `src/ranking/ground_truth.py`.
 
Ground truth **không** được định nghĩa bằng calibration heuristic hoặc
label sinh từ thuật toán dự đoán. Nó lấy từ kết quả simulation độc lập:
đối với mỗi circuit, xếp backend theo `mean_fidelity` **giảm dần**, nếu
hòa theo `mean_tvd` **tăng dần**, sau cùng theo `backend_name` (đảm bảo
reproducible). Gán `ground_truth_rank = 1..N`.
`ground_truth_relevance = mean_fidelity` để NDCG dùng được relevance
liên tục.
 
Đây là **simulation-derived proxy ground truth**, không phải ground
truth đo trên hardware thực. Các backend có fidelity cực sát nhau có thể
hoán đổi vị trí do shot noise; khi báo cáo học thuật nên kiểm tra khoảng
tin cậy hoặc độ ổn định thứ hạng.
 
## 9. Baseline độc lập
 
File: `src/ranking/baseline.py`.
 
Baseline từ **đặc trưng mạch + trung bình calibration**, không đọc kết
quả mô phỏng/nhãn:
 
`predicted_score = (1 - e_1)^n_1 × (1 - e_2)^n_2 × (1 - e_readout)^n_qubits`
 
Trong đó `e_1`, `e_2` là gate error trung bình của gate 1/2 qubit,
`e_readout` là readout error trung bình của backend; `n_1`, `n_2` lấy từ
mạch gốc. Điểm cao hơn xếp hạng cao hơn. Đây là baseline **rất đơn
giản**; chưa tính SWAP bổ sung do routing, thời lượng gate, decoherence
cụ thể từng qubit hoặc mapping layout thực, nên không coi đây là mô hình
vật lý chính xác.
 
## 10. Ranking metrics
 
File: `src/ranking/metrics.py`, `src/ranking/evaluate.py`.
 
Đánh giá **trên từng circuit**, so sánh danh sách backend dự đoán với
danh sách ground truth, sau đó lấy trung bình không trọng số qua các
circuit (macro-average). Các cột:
 
| Metric | Diễn giải | Tốt nhất |
|--------|-----------|---------:|
| `spearman_rho` | Tương quan thứ hạng (hoàn toàn đảo ngược = -1) | 1 |
| `kendall_tau` | Tỷ lệ cặp backend đồng thuận trừ bất đồng | 1 |
| `top1_accuracy` | Backend ground-truth tốt nhất có đứng vị trí 1 không | 1 |
| `top2_hit` | Backend ground-truth tốt nhất có xuất hiện trong 2 gợi ý đầu | 1 |
| `precision_at_2` | Tỷ lệ giao nhau giữa top-2 dự đoán và top-2 ground truth | 1 |
| `mrr` | Nghịch đảo vị trí của backend tốt nhất thật sự | 1 |
| `ndcg_at_2` | NDCG@2 dùng fidelity làm relevance | 1 |
| `ndcg_at_all` | NDCG toàn bộ danh sách backend | 1 |
 
Định nghĩa `top2_hit` **khác** `precision_at_2`; danh sách ít hơn 2
backend thì tính `min(2,N)`. NDCG dùng gain `2^relevance - 1` và
discount `log2(rank+1)`. Với relevance rất gần nhau, NDCG có thể cao
ngay cả khi thứ hạng sai; nên báo cáo kèm Spearman/Kendall/Top1.
 
Các hàm có validation: thiếu backend, thừa backend, lặp tên, ranks không
liên tiếp, missing relevance → lỗi rõ ràng; không tự bỏ dòng và làm méo
kết quả.
 
## 11. Artifact / output
 
| Tệp | Nội dung |
|-----|----------|
| `data/results/noise_simulation_runs.csv` | Từng `(circuit, backend, seed)` với shots, fidelity, TVD, counts |
| `data/results/noise_simulation_summary.csv` | Fidelity mean/std, mean TVD và số runs |
| `data/results/ground_truth.csv` | Rank và relevance đo theo noisy simulation |
| `data/results/baseline_predictions.csv` | Điểm/rank ước lượng không dùng nhãn |
| `data/results/ranking_metrics_per_circuit.csv` | Metrics mỗi circuit |
| `data/results/ranking_metrics_summary.csv` | Macro-average metrics trên tất cả circuit |
 
Không tự tạo file GT/metrics từ dữ liệu giả trước khi simulation chạy
thành công. `baseline_predictions.csv` có thể chạy riêng không cần
Qiskit nếu đã có 3 CSV calibration và `circuit_features.csv`.
 
## 12. Kiểm thử và tình trạng thực thi
 
-   Test thuần Python: `python -m unittest tests.test_ranking -v`.
-   Test tích hợp Qiskit:
    `python -m unittest tests.test_qiskit_integration -v`; tự **SKIP**
    nếu thiếu thư viện, không coi là PASS.
-   Trong môi trường tạo bản bàn giao,
    `qiskit`/`qiskit_aer`/`qiskit_ibm_runtime` **chưa được cài** do môi
    trường không truy cập package index; vì vậy **chưa có số liệu noisy
    simulation hoặc ranking metrics thực nghiệm thật**.
-   `baseline_predictions.csv` được tính **thật** từ CSV calibration của
    ZIP, tách biệt với ground truth.
## 13. Giới hạn và bước mở rộng
 
1.  **Measurement-only proxy:** bổ sung nhiều measurement bases /
    observables nếu đánh giá độ trung thực quantum đầy đủ.
2.  **Statistical stability:** tăng shots, seeds; bootstrap CI và kiểm
    tra khi 2 backend gần như đồng hạng.
3.  **Calibration drift:** fake backend snapshots không mô tả chính xác
    hardware live; ghi timestamp/version trong báo cáo thí nghiệm.
4.  **Prediction quality:** mở rộng baseline thành ranking model học có
    giám sát với circuit-level train/test split, tránh data leakage bằng
    cách tách toàn bộ circuit family nếu cần đánh giá
    out-of-distribution.
5.  **Architecture:** mô phỏng có thể rất nặng khi tăng số circuit, số
    seed, shots; cần cache, logging, và batch/parallel có kiểm soát.
## 14. Tổng kết đóng góp và tích hợp giữa các thành viên
 
| Thành viên | Phụ trách | Artifact bàn giao chính | Trạng thái |
|------------|-----------|-------------------------|------------|
| Member 1 (mục 3) | Backend calibration và circuit dataset | Calibration CSV, circuit QPY, `circuit_features.csv` | [Điền] |
| Member 2 (mục 4, 16) | Baseline A/B, Random Forest và predicted ranking; prototype M5 | `data/processed/model_{a,b}_scores.csv`, `src/models/model_c.py`, `data/benchmark/model_c_*.csv`, `app/streamlit_app.py`, `src/recommender/core.py` (chi tiết: `docs/technical-docs-m2-m5.md`) | Hoàn thành (PR #7) |
| Member 3 (mục 5) | Noise simulation, ground truth và ranking evaluation | [Điền các file output] | [Điền] |
 
### 14.1. Luồng tích hợp
 
[Điền cách các thành viên ghép module, dữ liệu đầu vào/đầu ra, tên
branch hoặc pull request nếu có.]
 
### 14.2. Cách tái tạo kết quả cuối cùng
 
```bash
[Điền các lệnh cài đặt môi trường]
[Điền lệnh chạy test]
[Điền lệnh chạy pipeline hoàn chỉnh]
```
 
### 14.3. Tình trạng hoàn thành tại thời điểm nộp
 
-   **Đã hoàn thành:** [Liệt kê chức năng đã chạy và có bằng chứng.]
-   **Chưa hoàn thành:** [Liệt kê chức năng còn thiếu.]
-   **Vấn đề đã gặp và cách xử lý:** [Điền.]

## 15. Phần công việc bổ sung -- Benchmark dataset, nhãn tie-aware và mô hình học

### 15.1. Mục tiêu và phạm vi

Dataset gốc có 10 mạch × 4 backend = 40 cặp, mỗi ranking chỉ 4 ứng viên. Ở quy mô đó
Spearman chỉ nhận 7 giá trị khả dĩ và mỗi bậc là 0,2, nên không thể kết luận mô hình
này hơn mô hình kia. Phần việc này giải quyết ba việc theo thứ tự:

1. **Nhãn và metric** phải trung thực trước đã: hai backend mà mô phỏng không phân biệt
   được thì không được ghi thành hạng 1 và hạng 2.
2. **Mở rộng dữ liệu** để ranking có độ phân giải: 40 → 672 cặp, 4 → 28 ứng viên.
3. **Mô hình học đầu tiên** ở mức nhỏ nhất có thể, để biết có nên đi tiếp hay không.

Hai tài liệu đi kèm: `docs/benchmark-protocol.md` (cách tạo nhãn, chia tập, chấm điểm)
và `docs/benchmark-dataset.md` (bộ sinh dữ liệu, chi phí, giới hạn).

### 15.2. Nhãn tie-aware

-   **File triển khai:** `src/ranking/ground_truth.py`
-   **Quy tắc:** hai backend chỉ được xếp khác hạng khi chênh lệch fidelity vượt
    `sigma_multiplier × hypot(se_leader, se_candidate)`, với `se = std/sqrt(runs)` và
    `sigma_multiplier = 2,0` (đổi được bằng `--sigma-multiplier`). So sánh với **leader
    của nhóm tie**, không so với phần tử liền trước, để một chuỗi gap nhỏ không gộp tất
    cả thành một nhóm.
-   **Cột mới:** `tie_group`, `rank_min`, `rank_max`, `tie_size`, `label_confident`,
    `gap_to_leader`, `gap_to_leader_sigma`, `fidelity_standard_error`.
-   **Relevance:** `ground_truth_relevance` chuyển từ fidelity tuyệt đối sang **theo
    hạng** (nhóm tốt nhất 1,0 → nhóm cuối 1/G). Lý do: GHZ nằm ở 0,79–0,94 còn QFT ở
    0,999, nên nếu lấy fidelity làm gain thì NDCG của mọi mô hình đều ~0,99 và vô nghĩa
    (đây đúng là lỗi của bản trước: `ndcg_at_2 = 0,99`).
-   **Độ chính xác nhãn:** mặc định mô phỏng 10 seed × 16 384 shot (`DEFAULT_SEEDS`,
    `DEFAULT_SHOTS` trong `src/simulation/noise.py`), `se_fidelity` được ghi vào summary.
-   **Kết quả trên dataset 40 cặp:** số mạch có cặp không phân biệt được giảm **7/10 →
    4/10**. QFT_3 từ 2 nhóm tie còn 4 nhóm, tức thứ hạng chi tiết trước đây của nó là
    nhiễu; baseline ra Spearman −1,0 ở đó là **lỗi thật**, không phải nhiễu nhãn.

### 15.3. Ranking metrics tie-aware

-   **File triển khai:** `src/ranking/metrics.py`, `src/ranking/evaluate.py`
-   **Spearman** dùng hạng trung bình trong nhóm tie: đổi chỗ hai ứng viên cùng nhóm
    không làm đổi điểm.
-   **Kendall** đổi sang **tau-b** (mẫu số hiệu chỉnh theo cặp tie). Vì vậy giá trị tối
    đa nhỏ hơn 1 khi nhãn có tie — đúng chuẩn thống kê, không phải lỗi.
-   **`top1_accuracy_tie_tolerant`** (mới) cộng điểm khi mô hình chọn đúng một ứng viên
    trong nhóm tốt nhất; `top1_accuracy` giữ nguyên nghĩa chặt để so với kết quả cũ.
-   **Bootstrap CI 95 %** (1 000 lần) cho Spearman, Top-1 và NDCG@2, cộng
    `paired_bootstrap_ci` để so hai mô hình trên cùng danh sách mạch.
-   `evaluate_predictions` báo thêm `num_ambiguous_circuits` — số mạch mà bài toán chỉ
    xác định được một phần thứ hạng. Đây là thông tin phải nêu, không phải để che.

### 15.4. Dataset mở rộng

-   **File triển khai:** `src/benchmark/devices.py`, `src/benchmark/circuits.py`,
    `src/benchmark/dataset.py`, `scripts/build_benchmark.py`
-   **Thiết bị tổng hợp:** nhiễu hoá calibration của 4 fake backend (chất lượng tổng
    ×0,5–2,0; hệ số theo qubit/cặp ×0,7–1,4; lỗi kẹp trong ngưỡng vật lý hợp lý; seed
    theo từng thiết bị nên sinh lại cho kết quả y hệt). 4 thiết bị thật vẫn mô phỏng
    bằng `AerSimulator.from_backend` → dataset cũ giữ nguyên khả năng so sánh.
-   **Hợp đồng tự nhất quán:** `gate_error` ghi vào `calibration/gate_calibration.csv`
    **chính là** xác suất depolarizing dùng trong noise model của thiết bị tổng hợp. Mô
    hình đọc con số đó làm feature, simulator biến đúng con số đó thành nhãn. `t1`/`t2`
    được ghi cho đủ bộ feature nhưng **không** được mô phỏng.
-   **Catalog mạch:** GHZ 3–5, QFT 3–5, RANDOM 3–5 × 6 seed = 24 mạch, tái dùng
    `src/circuits/*` nên tên mạch giữ nguyên quy ước (`GHZ_3`, `RANDOM_3_42`).
-   **Chia tập:** `splits.json` chia fold **theo mạch** (mỗi fold có đủ GHZ/QFT/RANDOM)
    và đánh dấu 4 thiết bị thật là `test_device`.
-   **Chi phí đo được:** 672 cặp, 5 seed × 8192 shot (3 360 lần chạy) = **8 giây**;
    bản nhãn protocol 10 seed × 16 384 (6 720 lần chạy) = **18 giây** với 8 job. Compute
    không phải nút cổ chai.

### 15.5. Feature table và mô hình học

-   **File triển khai:** `src/benchmark/physics.py`, `src/benchmark/features.py`,
    `src/benchmark/ranker.py`, `scripts/run_benchmark_eval.py`
-   **Physics dùng chung:** `gate_success()` (Model A), `layer_quality()` (Model B),
    `layer_tokens()` (đầu vào chuỗi cho LSTM/Transformer sau này) nhận một hàm
    `error_of(gate, qubits)`, nên cùng code chạy từ calibration dict hoặc device spec.
    `src/models/model_a.py` và `model_b.py` đã chuyển sang gọi lại đây; `tests/test_physics.py`
    kiểm chứng chúng tái tạo đúng `model_a_scores.csv` / `model_b_scores.csv` (sai khác < 1e-12).
-   **Feature table:** 672 cặp × 24 feature (35 cột, gồm cả id, metadata và nhãn),
    ba nhóm tách riêng để ablation được:
    `circuit_*` (kích thước mạch đã transpile), `device_*` (calibration tổng hợp),
    `physics_*` (điểm Model A/B, tức prior phải vượt qua), cộng baseline heuristic.
-   **`PairwiseLogisticRanker`:** Bradley-Terry, chỉ dùng numpy. Học từ chênh lệch
    feature giữa hai ứng viên **cùng mạch**, nên không bị scale fidelity chi phối.
    Cặp có gap dưới `min_gap` bị bỏ (nhãn không phân biệt được thì không dạy gì).
-   **Quyết định dependency:** không thêm scikit-learn/LightGBM. Mô hình học hiện tại chỉ
    cần numpy; `requirements.txt` chỉ được sửa encoding (UTF-16 → UTF-8) và bổ sung
    matplotlib vì `tao_bieu_do_do_an.py` cần mà file chưa khai báo.

### 15.6. Kết quả thực nghiệm

**Test A — mạch chưa thấy (24 mạch × 28 thiết bị, 5-fold nhóm theo mạch):**

| Mô hình | Spearman (CI 95 %) | Top-1 tie-tolerant | NDCG@2 |
|---------|--------------------|--------------------|--------|
| Baseline calibration | 0,841 [0,791; 0,889] | 0,375 | 0,834 |
| Model A (gate success) | 0,768 [0,676; 0,840] | 0,583 | 0,868 |
| Model B (layer quality) | 0,757 [0,660; 0,834] | 0,542 | 0,875 |
| Pairwise logistic | 0,868 [0,811; 0,912] | 0,375 | 0,913 |

**Test B — thiết bị chưa thấy** (train trên thiết bị tổng hợp, test 4 fake backend thật,
chỉ 4 ứng viên/mạch): baseline 0,224 [−0,065; 0,467]; Model A 0,142 [−0,108; 0,364];
Model B 0,133 [−0,081; 0,358]; pairwise logistic 0,328 [0,030; 0,586].

**Theo họ mạch (Test A, Spearman):**

| Họ mạch | Baseline | Model A | Model B | Pairwise logistic |
|---------|----------|---------|---------|-------------------|
| GHZ (3 mạch) | 0,919 | 0,738 | 0,701 | 0,933 |
| RANDOM (18 mạch) | 0,846 | 0,849 | 0,847 | 0,900 |
| QFT (3 mạch) | 0,727 | 0,314 | 0,273 | 0,609 |

**Đọc kết quả:**

1. **Chưa mô hình nào "thắng"** theo tiêu chí §6 của protocol: CI của pairwise logistic
    chồng lấn CI của baseline calibration, nên không được tuyên bố hơn.
2. Baseline calibration (heuristic thô nhất) lại **hơn Model A và Model B** trên mạch
    chưa thấy — hai mô hình physics bám vào calibration từng gate nên nhạy với thiết bị
    tổng hợp hơn là với cấu trúc mạch.
3. **Top-1 là điểm yếu của mô hình học** (0,375 so với 0,583 của Model A): xếp đúng thứ
    tự chung nhưng chọn sai thiết bị tốt nhất — với 28 ứng viên thì đây mới là thứ người
    dùng thấy.
4. **QFT không phân biệt được thiết bị**: 28 ứng viên chỉ còn 5 nhóm tie, NDCG@2 = 1,0
    cho mọi mô hình. Ở 3–5 qubit, mọi mô hình đều "đúng" trên QFT, nên QFT không dùng để
    xếp hạng; số liệu phải báo tách theo họ mạch.
5. **Test B vẫn mở**: mọi mô hình ở 0,13–0,33. Đây là lý do chưa nên chuyển sang
    LSTM/Transformer — gate của protocol là vượt physics baseline rõ ràng trước khi tăng
    độ phức tạp mô hình.

**Ablation feature** (`--ablation`, `data/benchmark/ablation.csv`): bỏ `t1`/`t2` cho
0,864 thay vì 0,868 (CI chồng lấn) → hai cột metadata không đóng góp gì, nên bỏ hẳn.
Bộ `circuit_only` cho Spearman **−0,084**, tức mô hình chỉ thấy mạch thì không xếp hạng
được thiết bị — đây là kiểm tra chống leakage và nó pass. `device_only` (0,862) ≈
`physics_only` (0,870) ≈ full 24 feature (0,868): thông tin nằm ở calibration thiết bị,
feature cấu trúc mạch không thêm gì, và bộ 7 feature là đủ.

**Learning curve** (`--learning-curve 50,100,300,672`,
`data/benchmark/learning_curve.csv`): 56 cặp → 0,722; 112 → 0,855; 308 → 0,865;
672 → 0,868. Đường cong **bão hoà quanh 110–300 cặp**, thêm mẫu sau đó không cải thiện.
Trả lời định lượng cho câu hỏi quy mô: nút cổ chai là độ phân giải nhãn và chất lượng
feature, không phải số dòng dữ liệu.

**Top-1 và mô hình listwise:** thêm `ListwiseSoftmaxRanker` (softmax trên toàn bộ ứng
viên của một mạch, cross-entropy với relevance tie-aware) để nhắm trực tiếp Top-1. Trên
28 ứng viên, Top-1 tolerant tăng 0,250 (pairwise) → **0,417** (listwise) nhưng vẫn kém
Model A 0,583; trên 4 ứng viên thì listwise **vượt** Model A (0,792 so với 0,583). Lưu ý
24 mạch → SE của Top-1 ≈ 0,10, nên chênh lệch 0,17 chưa đủ kết luận.

**Chẩn đoán Test B (Test A4):** giữ nguyên mạch và mô hình, chỉ đổi ứng viên thành 4 thiết
bị tổng hợp — đúng số ứng viên của Test B. Kết quả: listwise 0,808 (A4) so với 0,319 (B).
Vậy Test B yếu vì **dịch chuyển phân phối** giữa noise model tổng hợp và thiết bị thật,
không phải vì ranking 4 phần tử quá thô.

**Mô hình chuỗi (attention pooling, LSTM, Transformer):** ba mô hình đọc trực tiếp chuỗi
layer (`physics.layer_tokens`, 6 chiều/layer) với cùng listwise loss. Test A: listwise
tabular **0,870** > attention pooling numpy 0,769 > Transformer 0,439 > BiLSTM **−0,253**
(âm trên họ RANDOM). Test A4: listwise 0,808 > attention pooling 0,758 > Transformer 0,549.
Kết luận: **chuỗi layer không thêm thông tin ở quy mô này**; BiLSTM âm là overfit điển
hình với 24 mạch, đúng như learning curve dự đoán. Quyết định của protocol (chưa chuyển
sang kiến trúc lớn) vì thế là đúng và giờ có số liệu chứng minh.

### 15.7. Cách chạy

```bash
# Test (48 test, gồm kiểm chứng physics và tie-aware labels)
python -m unittest discover -s tests -v

# Pipeline gốc 40 cặp: nhãn tie-aware + metric có CI
python -m scripts.run_pipeline

# Dataset benchmark: xem chi phí trước, chạy nhỏ, rồi chạy đầy đủ
python -m scripts.build_benchmark --estimate-only
python -m scripts.build_benchmark --pilot
python -m scripts.build_benchmark --protocol-label --jobs 8

# Bảng feature + chấm điểm mọi mô hình (Test A / Test B / theo họ mạch)
python -c "from src.benchmark.features import write_feature_table; write_feature_table()"
python -m scripts.run_benchmark_eval
```

### 15.8. Artifact bàn giao

| Artifact | Nội dung |
|----------|----------|
| `data/results/*.csv` | nhãn tie-aware, metric từng mạch + CI (pipeline 40 cặp) |
| `data/benchmark/calibration/*.csv` | calibration của 28 thiết bị, cùng schema `data/calibration` |
| `data/benchmark/circuits/`, `transpiled/` | 24 mạch .qpy + 672 mạch đã transpile, một file cho mỗi (mạch, thiết bị) |
| `data/benchmark/devices.json` | spec đầy đủ của từng thiết bị (topology, lỗi, t1/t2, seed, kind) |
| `data/benchmark/ground_truth.csv` | nhãn tie-aware cho 672 cặp |
| `data/benchmark/features.csv` | bảng feature 672 cặp × 35 cột (24 feature + id/nhãn) |
| `data/benchmark/splits.json` | fold theo mạch + vai trò thiết bị (train/test) |
| `data/benchmark/eval_results.csv` | điểm mọi mô hình theo Test A / Test B / họ mạch |
| `data/benchmark/runs.csv` | từng lần đo (không commit vì 3 MB, tái sinh bằng lệnh ở 15.7) |

### 15.9. Kiểm thử

Tổng **48 test**, chạy bằng `python -m unittest discover -s tests -v`:

| File | Nội dung |
|------|----------|
| `tests/test_ranking.py` | tie rule, tau-b, Spearman tie-aware, bootstrap CI, evaluate với tie |
| `tests/test_benchmark.py` | sinh thiết bị tất định + ngưỡng vật lý, schema calibration, chia fold không leak |
| `tests/test_physics.py` | physics tái tạo đúng `model_a_scores.csv` và `model_b_scores.csv` |
| `tests/test_ranker.py` | ranker học được thứ tự, bỏ cặp dưới `min_gap`, out-of-fold, feature table |

Ba bug do chạy thật bắt được (đã sửa, có test): worker đọc `circuit.circuit_id` trên
`QuantumCircuit`; chia fold `index % k` trong từng family khiến fold cuối không bao giờ
được dùng; `evaluate_predictions` đòi rank liên tiếp 1..N nên khi chấm 4 ứng viên thật
phải đánh số lại.

### 15.10. Giới hạn và hướng cải thiện

1. **Thiết bị tổng hợp không mô phỏng relaxation, crosstalk, drift** — chỉ depolarizing +
    readout. Nhãn vì thế sạch hơn thực tế, và Test B (4 thiết bị thật) là con số duy
    nhất dùng để tuyên bố tổng quát hoá cho phần cứng thật.
2. **Top-1 trên 28 ứng viên** cần cải thiện: thử feature tương tác (mạch × thiết bị)
    hoặc listwise loss; hiện model chỉ học từ chênh lệch cặp nên bỏ qua độ lớn tuyệt đối.
3. **Test B yếu**: cần kiểm tra xem thiếu relaxation/crosstalk trong thiết bị tổng hợp
    có phải nguyên nhân, bằng cách thêm nhiễu phi-depolarizing rồi đo lại transfer.
4. **`t1`/`t2` đã được ablation xác nhận vô dụng** (0,868 → 0,864 khi bỏ). Việc còn lại
    là xoá hẳn khỏi `FEATURE_COLUMNS`; hoặc giữ lại nhưng phải mô phỏng relaxation thật
    cho thiết bị tổng hợp thì chúng mới có ý nghĩa.
5. Chỉ sau khi vượt được các mục trên mới nên thử LSTM/Transformer, dùng
    `physics.layer_tokens()` làm đầu vào chuỗi (hàm và test đã có, chưa mô hình nào gọi).
-   **Hướng phát triển tiếp theo:** [Điền.]

## 16. Prototype M5 -- Công cụ khuyến nghị backend

### 16.1. Chức năng

Công cụ nhận một circuit (OpenQASM 2/3 hoặc mạch mẫu GHZ/QFT/Random), biên dịch cho 4 backend
thật (`fake_manila`, `fake_lima`, `fake_athens`, `fake_belem`), tính cùng bảng đặc trưng với
benchmark, rồi xếp hạng backend bằng Model C và trả về mức tin cậy.

| Thành phần | File |
|------------|------|
| Lõi (đọc mạch, đặc trưng, xếp hạng, tin cậy, đối chiếu Aer) | `src/recommender/core.py` |
| Giao diện web (Streamlit) | `app/streamlit_app.py` |
| Bảng độ tin cậy lịch sử | `scripts/calibrate_confidence.py` → `data/benchmark/recommender_confidence.csv` |
| Kiểm thử | `tests/test_recommender.py` |

Chạy: `streamlit run app/streamlit_app.py`. Mô hình được huấn luyện lại khi khởi động trên toàn bộ
1 176 cặp (khoảng vài giây).

### 16.2. Mức tin cậy

Gồm bốn tín hiệu quan sát được, không phải xác suất đã hiệu chỉnh: tỷ lệ cây chọn cùng backend hạng 1
(phiếu bầu), Model A (cổng + đọc) có chọn cùng backend không, độ chênh fidelity dự đoán giữa hạng 1 và hạng 2, và cảnh
báo ngoài vùng huấn luyện (số qubit, depth, cổng 2 qubit). Ngưỡng đặt trước (Cao: phiếu ≥ 0,7, đồng thuận,
chênh ≥ 0,03, không cảnh báo). Bảng độ tin cậy lịch sử dùng dự đoán ngoài fold (huấn luyện không có mạch
đó) của 42 mạch × 3 seed, xếp trong 4 backend thật:

| Mức | Số mạch | Top-1 tie-tolerant |
|-----|---------|--------------------|
| Cao | 0 | không có mẫu |
| Trung bình | 19 | 0,64 |
| Thấp | 23 | 0,27 |

Thứ tự đúng chiều (mức cao hơn đúng nhiều hơn), nhưng mẫu nhỏ và mức "Cao" chưa xuất hiện, nên không nên coi các con số này là chính xác.

### 16.3. Kiểm tra

-   `test_features_match_the_benchmark_table`: đặc trưng do công cụ tạo khớp với `features.csv` cho các cặp
    kiểm tra; kiểm thủ công trên toàn bộ 42 mạch × 4 backend × 22 đặc trưng (3 696 giá trị) không có sai lệch.
-   Đầu vào sai (rỗng, không phải QASM, > 5 qubit, < 2 qubit, đo giữa mạch) bị từ chối bằng thông báo tiếng Việt.
-   Đã chạy thử trên server Streamlit thật bằng trình duyệt: chạy lại nhiều lần, đầu vào sai, tùy chọn đối chiếu Aer.
-   Ghi chú kỹ thuật: với Qiskit 2.6.1 trên Python 3.13, tạo circuit trong các luồng ngắn của Streamlit gây segfault, nên
    mọi thao tác Qiskit của ứng dụng chạy trong một luồng cố định (`run_in_worker`). `streamlit.testing.AppTest` bị
    crash vì cùng lý do nên không dùng để kiểm thử.

### 16.4. Giới hạn

Cùng giới hạn của mục 4.8: nhãn là mô phỏng, thiết bị tổng hợp không có relaxation/drift/crosstalk, chỉ 42 mạch
3–5 qubit, chưa kiểm chứng trên phần cứng. Công cụ chỉ ghi nhận mạch tối đa 5 qubit (giới hạn của 4 thiết bị).
