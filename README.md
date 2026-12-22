# Rank-based Backend Recommendation

Project cung cấp calibration và feature extraction cho 4 fake quantum backends và 10 circuits.

**Mới bổ sung**: Noise simulation (Qiskit Aer), Ground Truth xếp hạng từ kết quả mô phỏng, baseline calibration và Ranking Metrics.

- **Hướng dẫn chi tiết bằng tiếng Việt:** [docs/TECHNICAL_DOCS_VI.md](docs/TECHNICAL_DOCS_VI.md)
- Cài dependencies: `python -m pip install numpy pandas scipy 'qiskit>=2,<3' 'qiskit-aer>=0.15' 'qiskit-ibm-runtime>=0.35'`
- Chạy tests: `python -m unittest discover -s tests -v`
- Chạy pipeline: `python -m scripts.run_pipeline --shots 4096 --seeds 42 100 202`
- Chạy benchmark dataset (24 mạch × 28 thiết bị = 672 cặp): `python -m scripts.build_benchmark --protocol-label --jobs 8`
- Chấm điểm mọi mô hình trên benchmark: `python -m scripts.run_benchmark_eval`
- Baseline A/B, Model C (Random Forest) và prototype M5: [docs/technical-docs-m2-m5.md](docs/technical-docs-m2-m5.md)
- Đánh giá Model C nhiều seed: `python -m scripts.run_model_c`
- Baseline A có/không sai số đọc (readout): `python -m scripts.run_readout_ablation`
- Chạy công cụ gợi ý backend (M5): `streamlit run app/streamlit_app.py`
- Protocol và mô tả dataset: [docs/benchmark-protocol.md](docs/benchmark-protocol.md), [docs/benchmark-dataset.md](docs/benchmark-dataset.md)

Các file kết quả sinh trong `data/results/`. **Không coi dự đoán baseline là ground truth.**
