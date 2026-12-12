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
 
> **Member 2 điền phần này.** Thay các nội dung trong dấu `[Điền ...]`
> bằng thông tin đúng với code và kết quả thực tế. Nếu một chức năng
> chưa hoàn thành, ghi rõ `Chưa triển khai` hoặc `Chưa kiểm thử`; không
> ghi kết quả dự kiến như kết quả thực nghiệm.
>
> Mô tả kỹ thuật chung của baseline độc lập hiện có xem ở mục 9.
 
### 4.1. Mục tiêu và phạm vi
 
Member 2 phụ trách xây dựng các phương pháp dự đoán điểm backend và xếp
hạng backend cho từng quantum circuit, dựa trên calibration data và
circuit features do Member 1 bàn giao.
 
**Phạm vi thực hiện:**
[Điền các chức năng Member 2 thực sự phụ trách.]
 
### 4.2. Dữ liệu đầu vào
 
| Tệp dữ liệu | Mục đích sử dụng | Trạng thái |
|-------------|------------------|------------|
| `data/calibration/backend_summary.csv` | Thông tin tổng quan backend | [Đã dùng/Chưa dùng/Ghi chú] |
| `data/calibration/qubit_calibration.csv` | Thông số calibration từng qubit | [Đã dùng/Chưa dùng/Ghi chú] |
| `data/calibration/gate_calibration.csv` | Gate error và duration | [Đã dùng/Chưa dùng/Ghi chú] |
| `data/circuits/circuit_features.csv` | Đặc trưng của từng circuit | [Đã dùng/Chưa dùng/Ghi chú] |
| `data/results/ground_truth.csv` | Nhãn đánh giá từ simulation | [Có dùng hay không; giải thích] |
 
### 4.3. Baseline A -- Gate và Readout Error
 
-   **File triển khai:**
    `[Điền đường dẫn file, ví dụ src/ranking/baseline.py]`
-   **Ý tưởng:** [Mô tả cách tính điểm.]
-   **Công thức:** [Điền công thức đúng theo code.]
-   **Các feature sử dụng:** [Điền feature thực tế.]
-   **Cách chuyển score thành ranking:** [Điền quy tắc sắp xếp và xử lý
    trường hợp bằng điểm.]
### 4.4. Baseline B -- EPLG-like / Circuit-aware Baseline
 
-   **File triển khai:** `[Điền đường dẫn file]`
-   **Ý tưởng:** [Giải thích cách baseline xem xét cấu trúc/layer của
    circuit.]
-   **Công thức hoặc thuật toán:** [Điền công thức/diễn giải từng
    bước.]
-   **Các thông số calibration sử dụng:** [Điền các trường thực tế.]
-   **Điểm khác biệt so với Baseline A:** [Điền phần khác biệt.]
### 4.5. Model C -- Machine Learning (Random Forest)
 
-   **File triển khai:** `[Điền đường dẫn file]`
-   **Thư viện và phiên bản:**
    `[Điền scikit-learn và phiên bản thực tế]`
-   **Input features:** [Liệt kê feature circuit và backend được đưa
    vào model.]
-   **Target/label:** [Nêu rõ model dự đoán score, fidelity, rank hay
    nhãn nào.]
-   **Cách chia train/test:** [Điền cách chia dữ liệu, random state và
    lý do.]
-   **Các tham số Random Forest:** [Điền n_estimators, max_depth và các
    tham số đã cấu hình.]
-   **Cách tạo ranking:** [Mô tả cách chuyển prediction thành thứ hạng
    backend.]
### 4.6. Kết quả và kiểm thử
 
| Nội dung kiểm tra | Kết quả thực tế | Bằng chứng / tệp output |
|-------------------|-----------------|-------------------------|
| Baseline A chạy thành công | [Điền] | [Điền] |
| Baseline B chạy thành công | [Điền] | [Điền] |
| Random Forest chạy thành công | [Điền] | [Điền] |
| Tạo ranking cho mỗi circuit | [Điền] | [Điền] |
| Xử lý missing/invalid data | [Điền] | [Điền] |
 
**Nhận xét:**
[So sánh sơ bộ ba phương pháp. Chỉ nhận xét dựa trên kết quả đã chạy.]
 
### 4.7. Artifact bàn giao
 
| Tệp | Nội dung | Trạng thái |
|-----|----------|------------|
| `[Điền file]` | [Mô tả] | [Hoàn thành/Chưa hoàn thành] |
| `[Điền file]` | [Mô tả] | [Hoàn thành/Chưa hoàn thành] |
 
### 4.8. Giới hạn và hướng cải thiện
 
[Điền các giả định, hạn chế của baseline/model, vấn đề dữ liệu hoặc
hướng cải thiện.]
 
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
| Member 2 (mục 4) | Baseline A/B, Random Forest và predicted ranking | [Điền các file output] | [Điền] |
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
