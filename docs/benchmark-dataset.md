# Benchmark Dataset — Synthetic Devices và Catalog mở rộng

Tài liệu này mô tả **dữ liệu** dùng cho benchmark; cách chấm điểm nằm ở
[`benchmark-protocol.md`](benchmark-protocol.md).

## 1. Vì sao cần

| | Dataset gốc | Dataset Phase 2 (mặc định) |
|---|---|---|
| Mạch | 10 | 42 (GHZ 3–5, QFT 3–5, RANDOM 3 sizes × 12 seed) |
| Thiết bị | 4 (thật) | 28 (4 thật + 24 tổng hợp) |
| Cặp (mẫu) | 40 | 1 176 |
| Ứng viên mỗi ranking | 4 | 28 |

42 mạch là mức tối thiểu để SE của Top-1 xuống ~0,075; ở 24 mạch SE ≈ 0,10 nên chênh
lệch Top-1 giữa hai mô hình chưa kết luận được.

Bốn ứng viên chỉ cho Spearman 7 mức khả dĩ — không đủ để so hai mô hình. Bộ sinh
này tăng số ứng viên mà **không** cần thêm phần cứng: mỗi thiết bị tổng hợp là một
bản nhiễu hoá của một backend thật, giữ nguyên topology và basis gates.

## 2. Hai loại thiết bị

| | `real` | `synthetic` |
|---|---|---|
| Nguồn | 4 fake backend (manila, lima, belem, athens) | perturb từ 4 backend đó |
| Mô phỏng | `AerSimulator.from_backend(...)` | `AerSimulator(noise_model=...)` dựng từ spec |
| Vai trò | **Test B** — thiết bị chưa thấy, không dùng để train | train + augmentation |
| Nhãn | giống hệt dataset 40 cặp cũ → so sánh trực tiếp được | do noise model depolarizing sinh ra |

**Hợp đồng tự nhất quán của thiết bị tổng hợp:** `gate_error` ghi vào
`calibration/gate_calibration.csv` **chính là** xác suất depolarizing dùng trong
noise model. Mô hình đọc con số đó làm feature, simulator biến đúng con số đó thành
nhãn — hai bên không thể lệch nhau. `t1`/`t2` được ghi lại cho đủ bộ feature nhưng
**không** được mô phỏng; đừng đọc chúng như một tuyên bố vật lý.

## 3. Nhiễu hoá calibration

Mọi phép nhân đều log-uniform, seed theo từng thiết bị
(`"{seed}:{family}:{index}"`) nên kết quả không phụ thuộc thứ tự sinh.

| Tham số | Khoảng | Ghi chú |
|---|---|---|
| chất lượng tổng thể (mỗi thiết bị) | ×0,5 … ×2,0 | tạo thiết bị tốt/xấu rõ rệt |
| hệ số theo qubit / theo cặp | ×0,7 … ×1,4 | phá tính đồng đều giữa các qubit |
| lỗi 1 qubit | kẹp trong [1e-5, 5e-3] | |
| lỗi 2 qubit | kẹp trong [5e-4, 5e-2] | |
| readout | kẹp trong [1e-4, 5e-2] | |
| `t1`, `t2` | ×0,6 … ×1,5, bảo đảm `t2 ≤ 2·t1` | metadata, không mô phỏng |

## 4. Catalog mạch

`src/benchmark/circuits.py`, tái dùng generator sẵn có nên tên mạch giữ nguyên quy ước
(`GHZ_3`, `QFT_5`, `RANDOM_3_42`).

| Họ | Mặc định | Ghi chú |
|---|---|---|
| GHZ | n = 3, 4, 5 | mạch nông, entangle toàn mạch |
| QFT | n = 3, 4, 5 | mạch sâu nhất, nhiều gate 2 qubit |
| Random | n = 3, 4, 5 × seed = 42, 100, 202, 7, 13, 21 (depth 5) | đa dạng cấu trúc |

Mạch `n` qubit chỉ chạy trên thiết bị có ≥ `n` qubit (mọi thiết bị hiện tại đều 5 qubit).

## 5. Artifact

```
data/benchmark/
├── calibration/            # cùng schema với data/calibration, để Model A/B/baseline đọc được
│   ├── backend_summary.csv
│   ├── qubit_calibration.csv
│   └── gate_calibration.csv
├── circuits/               # .qpy cho từng mạch + circuit_features.csv
├── devices.json            # spec đầy đủ (topology, lỗi, t1/t2, seed, kind)
├── runs.csv                # từng lần đo: seed, shots, counts, fidelity, depth đã transpile
├── summary.csv             # mean/std/se_fidelity/runs cho mỗi cặp
├── ground_truth.csv        # nhãn tie-aware (xem benchmark-protocol §2)
└── splits.json             # fold theo mạch + vai trò thiết bị (train/test)
```

`splits.json` chia fold **theo mạch** (mỗi fold có đủ GHZ/QFT/Random) và đánh dấu
4 thiết bị thật là `test_device`. Không mạch nào nằm ở hai fold, không thiết bị thật
nào lọt vào train.

## 6. Cách chạy

```bash
# Xem quy mô và chi phí trước, không chạy gì
python -m scripts.build_benchmark --estimate-only

# Pilot: cấu hình nhỏ để kiểm tra toàn bộ đường ống
python -m scripts.build_benchmark --pilot

# Cấu hình mặc định: 24 mạch x 28 thiết bị = 672 cặp, 5 seed x 8192 shot
python -m scripts.build_benchmark --jobs 8

# Mở rộng ~2.500 cặp
python -m scripts.build_benchmark --per-family 10 --random-seeds 42 100 202 7 13 21 8 9 10 11 12 13 14 15 16 17 18 19 --jobs 8

# Nhãn theo đúng benchmark-protocol (10 seed x 16384 shot) — chậm hơn nhiều
python -m scripts.build_benchmark --protocol-label --jobs 8
```

Chi phí **đo được** trên máy này (5 qubit, Aer statevector, 8 job):

| Cấu hình | Cặp | Lần chạy | Thời gian |
|---|---|---|---|
| Mặc định (24 mạch × 28 thiết bị, 5 seed × 8192) | 672 | 3 360 | **8 s** |
| Nhãn theo protocol (10 seed × 16384) | 672 | 6 720 | **18 s** |
| Mở rộng ~2 500 cặp (5 seed × 8192) | 2 508 | 12 540 | ~1,5 min |

`--estimate-only` đo thật 6 cặp mẫu (0,034–0,058 s/lần chạy) rồi ngoại suy — trước
đây nó dùng hằng số 2 s/lần chạy, sai gần ba bậc độ lớn.

**Hệ quả: compute không còn là nút cổ chai.** Bản nhãn đầy đủ chỉ tốn 18 giây, nên có
thể tăng lên 10 000+ cặp nếu muốn. Giới hạn thật nằm ở mục 7.

## 7. Giới hạn cần nói rõ trong báo cáo

1. **Độ phân giải nhãn phụ thuộc họ mạch, không phụ thuộc số ứng viên.** Với 28 thiết bị
   và nhãn 10 seed × 16384 shot: GHZ cho 18–23 nhóm tie, RANDOM cho 11–23 nhóm — xếp
   hạng dùng được. Nhưng **QFT 3–5 qubit chỉ còn 5 nhóm**, trong đó một nhóm gộp 24 thiết
   bị (fidelity 0,99989–0,99991, SE 1,2e-5) và 4 fake backend thật nằm riêng phía dưới.
   Ở mức 3–5 qubit, QFT gần như **không phân biệt được** các thiết bị tốt với nhau.
   → Không dùng QFT để chấm Spearman; coi nó là bài toán "nhóm", hoặc cần QFT sâu hơn /
   nhiều qubit hơn. Báo cáo phải tách số liệu theo họ mạch, đừng gộp trung bình.
2. Thiết bị tổng hợp **không** mô phỏng relaxation, crosstalk, drift hay nhiễu thời gian
   — chỉ depolarizing + readout. Nhãn vì thế sạch hơn thực tế, và các mô hình học trên
   chúng có thể học đúng mô hình nhiễu đã chọn thay vì hiểu thiết bị thật.
3. Vì vậy Test B (4 thiết bị thật) là con số duy nhất được dùng để tuyên bố "tổng quát
   hoá cho phần cứng thật". Kết quả chỉ trên thiết bị tổng hợp phải ghi rõ là in-silico.
4. Nhãn vẫn là distribution fidelity của mô phỏng, không phải kết quả chạy trên máy lượng tử thật.
5. `t1`/`t2` là metadata: mô hình dùng chúng làm feature sẽ học một tín hiệu không có
   trong quá trình sinh nhãn. Phase 3 nên bỏ chúng khỏi feature set hoặc mô phỏng
   relaxation thật.

## 8. Kết quả

Đường ống: `features.csv` (1 176 cặp × 22 feature) → `scripts/run_benchmark_eval.py`
→ `eval_results.csv`. Mọi mô hình chấm bằng cùng metric tie-aware của protocol.
Số liệu dưới đây là bản **42 mạch / 1 176 cặp**; các mục ghi rõ "(24 mạch)" là bản trước
khi tăng số mạch.

**Test A — mạch chưa thấy (42 mạch × 28 thiết bị, 5-fold theo mạch):**

| Mô hình | Spearman (CI 95 %) | Top-1 (tie-tolerant) | NDCG@2 |
|---|---|---|---|
| baseline calibration | 0,859 [0,823; 0,887] | 0,333 | 0,843 |
| Model A (gate success) | 0,800 [0,745; 0,851] | **0,619** | 0,879 |
| Model B (layer quality) | 0,790 [0,728; 0,843] | 0,571 | 0,879 |
| pairwise logistic | **0,894** [0,865; 0,920] | 0,405 | **0,887** |
| listwise softmax | 0,893 [0,867; 0,918] | 0,476 | 0,872 |
| attention pooling (numpy) | 0,798 [0,745; 0,848] | 0,571 | 0,882 |
| Transformer (torch) | 0,549 [0,424; 0,666] | 0,524 | 0,830 |
| BiLSTM (torch) | −0,134 [−0,336; 0,046] | 0,214 | 0,464 |

**Test B — thiết bị chưa thấy (4 fake backend thật, train trên thiết bị tổng hợp):**

| Mô hình | Spearman (CI 95 %) | Top-1 |
|---|---|---|
| baseline calibration | 0,287 [0,110; 0,454] | 0,476 |
| Model A | 0,245 [0,074; 0,408] | 0,333 |
| Model B | 0,198 [0,027; 0,360] | 0,286 |
| pairwise logistic | **0,395** [0,221; 0,586] | 0,524 |
| listwise softmax | 0,374 [0,198; 0,551] | 0,524 |

**Theo họ mạch (Test A):**

| Họ mạch | Baseline | Model A | Model B | Pairwise | Listwise |
|---|---|---|---|---|---|
| GHZ (3 mạch) | 0,919 | 0,738 | 0,701 | **0,930** | 0,906 |
| RANDOM (36 mạch) | 0,865 | 0,846 | 0,841 | **0,907** | 0,903 |
| QFT (3 mạch) | 0,727 | 0,314 | 0,273 | 0,706 | **0,762** |

Đọc kết quả cho đúng:

1. **Mô hình học vượt physics trên mạch chưa thấy**: 0,894 so với 0,859 (baseline) và
   0,800 (Model A), CI không chồng lấn với Model A. Trước đây (24 mạch) chưa kết luận
   được vì CI chồng nhau; tăng số mạch đã giải quyết đúng điểm nghẽn đó.
2. **Top-1 vẫn thuộc về Model A** (0,619 so với 0,405 của pairwise, 0,476 của listwise).
   Mô hình học xếp đúng thứ tự cả danh sách nhưng chọn sai thiết bị tốt nhất — với 28
   ứng viên thì đây là thứ người dùng cuối thấy, nên đây là việc còn lại thật sự.
3. **Test B giờ có tín hiệu rõ**: pairwise 0,395 với CI [0,221; 0,586] không chứa 0, và
   hơn cả 4 mô hình physics. Ở bản 24 mạch con số này chỉ là "tín hiệu yếu"; tăng số mạch
   đã biến nó thành kết luận.
4. QFT vẫn không phân biệt được thiết bị (mọi mô hình đều đạt NDCG@2 ≈ 1,0), nên số liệu
   QFT chỉ đọc theo họ mạch, không gộp trung bình.

### 8.1. Ablation feature (Test A, mạch chưa thấy)

`python -m scripts.run_benchmark_eval --ablation` → `data/benchmark/ablation.csv`

| Bộ feature | Số feature | Spearman (CI 95 %) | Top-1 | NDCG@2 |
|---|---|---|---|---|
| full | 22 | 0,894 [0,865; 0,920] | 0,405 | 0,887 |
| with_t1_t2 | 24 | 0,895 [0,861; 0,926] | 0,476 | 0,906 |
| circuit_only | 8 | **−0,061** [−0,143; 0,016] | 0,000 | 0,464 |
| device_only | 7 | 0,868 [0,841; 0,892] | 0,333 | 0,811 |
| physics_only | 7 | 0,889 [0,866; 0,909] | 0,381 | 0,819 |
| no_physics | 16 | 0,877 [0,853; 0,899] | 0,357 | 0,854 |

- **Thêm lại `t1`/`t2` không giúp gì** (0,895 so với 0,894, CI chồng lấn). Đúng như dự
  đoán ở mục 7: hai cột này là metadata, không tham gia sinh nhãn.
- **`circuit_only` cho Spearman −0,061**: mô hình chỉ thấy mạch thì không xếp hạng được
  thiết bị nào. Đây là kiểm tra hợp lệ — nếu nó ra số dương, tức là có leakage.
- **`device_only` ≈ `physics_only` ≈ full**: thông tin nằm ở calibration thiết bị; feature
  cấu trúc mạch không thêm gì. Bộ 7 feature (physics + baseline) đạt 0,889 với CI hẹp hơn
  full 22 feature.
- **`no_physics` = 0,877**: mô hình tự học lại được từ feature thiết bị, tức physics prior
  không còn là nguồn thông tin duy nhất.

### 8.2. Learning curve (Test A, mạch chưa thấy)

`--learning-curve 50,100,300,672` → `data/benchmark/learning_curve.csv`

| Cặp train | Số mạch train | Spearman (CI 95 %) |
|---|---|---|
| 56 | 2 | 0,722 [0,548; 0,836] |
| 112 | 4 | 0,855 [0,784; 0,914] |
| 308 | 11 | 0,865 [0,815; 0,909] |
| 672 | 24 | 0,868 [0,811; 0,912] |

Đường cong **bão hoà quanh 110–300 cặp**: từ 112 lên 672 chỉ tăng 0,013 với CI chồng lấn.
Câu trả lời định lượng cho câu hỏi "quy mô bài toán": với feature hiện tại, thêm mẫu
không còn cải thiện thứ hạng — nút cổ chai là **độ phân giải nhãn và chất lượng feature**,
không phải số dòng. Muốn chứng minh một mô hình lớn (LSTM/Transformer) là cần thiết thì
phải đổi chế độ bài toán (mạch sâu hơn, nhiều họ mạch hơn), không phải nhân bản dữ liệu.

### 8.3. Top-1: mô hình listwise và giới hạn 28 ứng viên

> Các bảng trong 8.3–8.5 là bản **24 mạch** (khi đó chưa tăng số mạch). Số liệu hiện
> hành của cùng các mô hình nằm ở bảng đầu mục 8 và trong `eval_results.csv`; kết luận
> định tính của 8.3–8.5 không đổi.

`ListwiseSoftmaxRanker` (softmax trên toàn bộ ứng viên của một mạch, cross-entropy với
relevance tie-aware) được thêm để nhắm trực tiếp vào Top-1:

| Test | Baseline | Model A | Model B | Pairwise | Listwise |
|---|---|---|---|---|---|
| A — 28 ứng viên, Spearman | 0,841 | 0,768 | 0,757 | 0,864 | **0,870** |
| A — 28 ứng viên, Top-1 | 0,375 | **0,583** | 0,542 | 0,250 | 0,417 |
| A4 — 4 ứng viên, Spearman | 0,631 | 0,758 | 0,767 | 0,773 | **0,808** |
| A4 — 4 ứng viên, Top-1 | 0,542 | 0,583 | 0,583 | 0,750 | **0,792** |
| B — thiết bị thật, Spearman | 0,224 | 0,142 | 0,133 | 0,269 | **0,319** |
| B — thiết bị thật, Top-1 | 0,500 | 0,208 | 0,167 | 0,542 | 0,500 |

- Listwise nâng Top-1 trên 28 ứng viên từ 0,250 (pairwise) lên 0,417, nhưng **vẫn kém
  Model A 0,583**. Trên 4 ứng viên thì listwise **vượt** Model A (0,792 so với 0,583).
  Nghĩa là điểm yếu Top-1 phần lớn đến từ số ứng viên và từ loss pairwise, không phải
  từ thiếu thông tin.
- Cảnh báo thống kê: 24 mạch → mỗi mạch chiếm 4,2 %, SE của Top-1 ≈ 0,10. Chênh lệch
  0,17 giữa listwise (0,417) và Model A (0,583) chỉ khoảng 1,7 SE — **chưa kết luận được**.
  Muốn chốt phải tăng số mạch, không phải tăng số thiết bị.

### 8.4. Chẩn đoán Test B: hoán vị thiết bị, không phải số ứng viên

Test A4 giữ nguyên mạch và mô hình, chỉ đổi ứng viên thành **4 thiết bị tổng hợp** — đúng
bằng số ứng viên của Test B. Kết quả:

| Mô hình | A4 (4 synthetic) | B (4 real) | Khoảng cách |
|---|---|---|---|
| baseline calibration | 0,631 | 0,224 | −0,407 |
| Model A | 0,758 | 0,142 | −0,616 |
| Model B | 0,767 | 0,133 | −0,634 |
| pairwise logistic | 0,773 | 0,269 | −0,504 |
| listwise softmax | 0,808 | 0,319 | −0,489 |

Với **cùng 4 ứng viên**, A4 đạt 0,808 còn B chỉ 0,319. Vậy nguyên nhân Test B yếu là
**dịch chuyển phân phối** giữa thiết bị tổng hợp (chỉ depolarizing + readout) và thiết bị
thật (có relaxation, crosstalk, lỗi phụ thuộc cổng), **không** phải ranking 4 phần tử quá
thô. Hệ quả: mọi nỗ lực cải thiện Test B phải nhắm vào việc làm noise model tổng hợp giống
thật hơn, hoặc bỏ thiết bị tổng hợp và tăng số mạch trên thiết bị thật.

### 8.5. Mô hình chuỗi: attention pooling, LSTM, Transformer

Ba mô hình đọc trực tiếp chuỗi layer (`physics.layer_tokens`, 6 chiều mỗi layer), cùng
listwise loss trên relevance tie-aware, cùng 5-fold nhóm theo mạch:

- `attention_pool_numpy` — attention pooling viết tay bằng numpy (`w · Σ a_t t_t`,
  `a = softmax(T v)`), `v` và `w` huấn luyện đồng thời. Không dependency.
- `lstm_sequence` — BiLSTM 2 lớp + masked attention pooling (torch).
- `transformer_sequence` — Transformer encoder 2 lớp, 4 head, d_model 32, CLS token,
  positional embedding (torch), early stopping theo nhóm mạch giữ lại.

| Mô hình | Test A (28 ứng viên) | Top-1 | Test A4 (4) | Top-1 | NDCG@2 (A) |
|---|---|---|---|---|---|
| listwise softmax (tabular) | **0,870** | 0,417 | **0,808** | 0,792 | 0,869 |
| attention pooling (numpy) | 0,769 | 0,542 | 0,758 | 0,583 | **0,883** |
| Transformer (torch) | 0,439 | 0,375 | 0,549 | 0,583 | 0,770 |
| BiLSTM (torch) | **−0,253** | 0,208 | 0,002 | 0,333 | 0,381 |

**Kết luận: chuỗi layer không thêm thông tin gì ở quy mô này.** Cả ba mô hình đều thua
mô hình tabular (0,870) và thua cả baseline calibration (0,841):

- Attention pooling sát nhất (0,769) và có NDCG@2 cao nhất (0,883) — nó không vô dụng,
  nhưng không vượt được feature tổng hợp.
- Transformer 0,439: học được một phần nhưng vẫn kém xa.
- **BiLSTM âm trên RANDOM (−0,396)**: với 24 mạch, một mô hình hồi quy hai chiều 2 lớp
  đơn giản là overfit; nó "học" theo hướng ngược lại trên tập test. Đây là minh chứng
  định lượng cho dự đoán từ learning curve (bão hoà ở ~110 cặp): thiếu dữ liệu, không
  phải thiếu kiến trúc.

Vì vậy quyết định trong protocol — chưa chuyển sang kiến trúc lớn khi chưa vượt physics
baseline — là đúng, và giờ có số liệu để chứng minh chứ không chỉ là suy đoán.

### 8.6. Thí nghiệm relaxation + ZZ crosstalk: kết quả âm

Giả thuyết từ §8.4: Test B yếu vì thiết bị tổng hợp chỉ có depolarizing, thiếu relaxation
và crosstalk. Để kiểm chứng, `--noise-model relaxation` dựng một bản dataset thứ hai
(`data/benchmark-relaxed`) **dùng đúng cùng calibration** với bản mặc định — cùng seed
nhiễu hoá, cùng `gate_error`, cùng feature — chỉ khác cách mô phỏng:

- 1 qubit: `depolarizing(p) ∘ thermal_relaxation(t1, t2, duration)`
- cx: `depolarizing(p) ∘ thermal⊗thermal ∘ ZZ(crosstalk)`, với `crosstalk = 0,1 × gate_error`
- `p` được suy ra để **tổng lỗi của kênh vẫn bằng đúng `gate_error` đã báo** (hàm
  `depolarizing_for`), nên hai dataset chia sẻ một bảng calibration.

| Mô hình | Test B — depolarizing | Test B — relaxation | Δ |
|---|---|---|---|
| baseline calibration | 0,287 | 0,283 | −0,004 |
| Model A | 0,245 | 0,282 | +0,037 |
| Model B | 0,198 | 0,237 | +0,039 |
| pairwise logistic | 0,395 | 0,311 | −0,085 |
| listwise softmax | 0,374 | 0,336 | −0,038 |

| Mô hình | Test A — depolarizing | Test A — relaxation | Δ |
|---|---|---|---|
| baseline calibration | 0,859 | 0,763 | −0,096 |
| Model A | 0,800 | 0,687 | −0,113 |
| pairwise logistic | 0,894 | 0,777 | −0,117 |
| listwise softmax | 0,893 | 0,779 | −0,114 |

**Kết quả: giả thuyết không được xác nhận.** Thêm relaxation + ZZ không cải thiện Test B
(hai mô hình physics nhích lên ~0,04, các mô hình học giảm 0,04–0,09), trong khi Test A
**giảm đều ~0,1**. Nghĩa là:

1. Khoảng cách Test B **không** chỉ do thiếu relaxation. Phần còn lại phải đến từ thứ
   khác: cấu trúc lỗi phụ thuộc cổng của thiết bị thật, readout bất đối xứng, hoặc đơn
   giản là 4 ứng viên thật trải rất sát nhau nên xếp hạng không ổn định.
2. Relaxation làm nhãn **khó hơn** (Test A giảm): nhiễu relaxation san phẳng chênh lệch
   fidelity giữa các thiết bị, nên các nhóm tie rộng ra và thứ hạng mất độ phân giải.
3. Vì vậy bản mặc định (`data/benchmark`, depolarizing) vẫn là dataset chính; bản
   relaxation ở lại như một artifact thí nghiệm (`comparison.csv`) để chứng minh kết
   luận âm này thay vì kể lại bằng lời.

## 9. Việc còn lại

### 8.7. Fusion với physics prior: giữ Top-1 của Model A, lấy thứ tự của listwise

Model A chọn đúng thiết bị tốt nhất (Top-1 0,619) nhưng xếp cả danh sách kém (0,800);
listwise ngược lại (0,476 / 0,893). `--fusion` z-score từng mô hình **trong phạm vi một
mạch** rồi trộn: `score = α·listwise + (1−α)·Model A`
(`data/benchmark/fusion.csv`):

| α | Spearman | CI 95 % | Top-1 |
|---|---|---|---|
| 0,00 (Model A) | 0,800 | 0,745 – 0,851 | **0,619** |
| 0,25 | 0,858 | 0,814 – 0,895 | 0,595 |
| 0,50 | 0,887 | 0,856 – 0,917 | **0,619** |
| 0,75 | **0,898** | 0,871 – 0,922 | 0,595 |
| 1,00 (listwise) | 0,893 | 0,867 – 0,918 | 0,476 |

**α = 0,5 là điểm đáng dùng**: Top-1 giữ nguyên 0,619 của Model A trong khi Spearman
tăng từ 0,800 lên **0,887**. Đây là kết quả thực chất của mục tiêu (a): không có mô
hình học nào tự nó vượt Model A ở Top-1, nhưng trộn hai tín hiệu thì được cả hai.

**Interaction feature thì không giúp**: `with_interactions` (28 feature, thêm
`gate_count × 1q_error`, `twoq × 2q_error`, `depth × max 2q`, `qubits × readout`, tỉ lệ
2q/1q, layers per gate) cho 0,895 so với 0,894 của bộ 22 feature, Top-1 0,452 so với
0,405 — chênh lệch nằm trong nhiễu. Tức là thông tin còn thiếu **không** phải một tích
của các đặc trưng tổng hợp.

### 8.8. Nguyên nhân khoảng cách thiết bị thật (sau khi đã loại relaxation)

`scripts/diagnose_test_b.py` đọc `test_b_scores.csv` (điểm của từng mô hình cho 4 thiết bị
thật trên 42 mạch) và trả lời bằng số:

- **Thứ hạng thật thay đổi theo mạch**: trong 4 thiết bị thật, **3 thiết bị** từng đứng
  nhất; `fake_athens` chỉ nhất 43 % số mạch.
- **Mô hình học đoán đúng thứ tự thiết bị tổng thể**: Spearman giữa thứ tự thiết bị dự
  đoán và thứ tự theo fidelity trung bình là **1,0** (baseline 0,8; Model A và Model B
  **−0,4**). Nhưng nó chọn `fake_athens` đứng đầu **81–83 %** số mạch, gần với một hằng
  số hơn là một quyết định theo mạch.
- Hệ quả: điểm Spearman theo từng mạch chỉ 0,395. Mô hình đã học một **device prior**
  ("athens nói chung tốt nhất") chứ không học **tương tác mạch × thiết bị** — trong khi
  sự thật chính là tương tác đó.

Ba giả thuyết đã bị loại bằng số liệu: (1) thiếu relaxation → §8.6; (2) ranking 4 phần
tử quá thô → Test A4 đạt 0,808 với cùng 4 ứng viên; (3) thiếu interaction feature →
§8.7. Cái còn lại là thiếu **thông tin cấu trúc ở mức cổng**: các đặc trưng tổng hợp
(kể cả tích chéo) không phân biệt được "với mạch này, cặp qubit (2,3) là nút cổ chai".
Đó là việc của biểu diễn gate-level — hướng duy nhất còn lại, và cũng là lý do kết quả
chuỗi ở §8.5 đáng thử lại khi có nhiều mạch hơn.

- Top-1 trên 28 ứng viên: thử feature tương tác (mạch × thiết bị) hoặc listwise loss;
  hiện model chỉ học từ chênh lệch cặp nên bỏ qua độ lớn tuyệt đối.
- Test B yếu: kiểm tra xem thiếu relaxation/crosstalk trong thiết bị tổng hợp có phải
  nguyên nhân (thử thêm nhiễu phi-depolarizing rồi đo lại transfer).
- Làm noise model tổng hợp giống thiết bị thật hơn (relaxation + crosstalk) rồi đo lại
  Test B — theo §8.4 đây mới là nguyên nhân.
- Tăng số **mạch** (không phải số thiết bị) để thu hẹp SE của Top-1 trước khi kết luận
  mô hình nào chọn đúng thiết bị tốt nhất.
- Chỉ thử lại mô hình chuỗi khi quy mô đổi (nhiều mạch hơn, mạch sâu hơn, hoặc thiết bị
  thật): hiện chúng thua cả baseline, nên thêm độ phức tạp không đem lại gì.
