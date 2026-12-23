"""Prototype web tool (M5): paste an OpenQASM circuit, get the four fake IBM backends ranked.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.recommender.core import (SAMPLE_KINDS, TRAINED_KINDS, CircuitError, Recommender,  # noqa: E402
                                  default_bv_secret, parse_circuit, run_in_worker, sample_circuit)

st.set_page_config(page_title="Gợi ý backend lượng tử", layout="wide")


@st.cache_resource(show_spinner="Đang nạp dữ liệu và huấn luyện Model C (Random Forest)…")
def get_recommender() -> Recommender:
    return run_in_worker(Recommender)


def sample_qasm(kind: str, n: int, options: tuple = ()) -> str:
    from qiskit import qasm2
    return run_in_worker(lambda: qasm2.dumps(sample_circuit(kind, n, **dict(options))))


st.title("Gợi ý backend IBM cho một mạch lượng tử")
st.caption("Đồ án NT409 · A Rank-Based Backend Recommendation Tool · prototype M5. Xếp hạng 4 backend giả lập "
           "(fake_manila, fake_lima, fake_athens, fake_belem) từ calibration, không cần chạy mô phỏng.")

with st.sidebar:
    st.header("Mạch đầu vào")
    source = st.radio("Nguồn", ["Mạch mẫu", "Dán OpenQASM"], horizontal=True)
    if source == "Mạch mẫu":
        kind = st.selectbox("Loại", list(SAMPLE_KINDS))
        n = st.slider("Số qubit", 3, 5, 4)
        options = {}
        if kind == "Bernstein-Vazirani":
            options["secret"] = st.text_input(f"Chuỗi bí mật ({n - 1} bit, mạch dùng thêm 1 qubit phụ)",
                                              value=default_bv_secret(n), key=f"bv_secret_{n}")
        elif kind == "QAOA":
            options["graph"] = st.selectbox("Đồ thị MaxCut", ["ring", "line"])
            options["p"] = st.selectbox("Số lớp p", [1, 2, 3])
        if kind not in TRAINED_KINDS:
            st.caption("Họ mạch này không có trong 42 mạch huấn luyện Model C (GHZ/QFT/Random): "
                       "kết quả là ngoại suy, nên đối chiếu Aer.")
        try:
            qasm = sample_qasm(kind, n, tuple(sorted(options.items())))
        except CircuitError as exc:
            st.error(str(exc))
            st.stop()
        st.code(qasm, language="text")
    else:
        qasm = st.text_area("OpenQASM 2.0 / 3.0 (tối đa 5 qubit)", height=300,
                            value='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\ncx q[1],q[2];\n')
    verify = st.checkbox("Đối chiếu bằng mô phỏng Aer (chậm hơn vài giây)", value=False)
    run = st.button("Xếp hạng backend", type="primary")

if run:
    try:
        circuit = run_in_worker(parse_circuit, qasm)
        rec = run_in_worker(get_recommender().recommend, circuit)
    except CircuitError as exc:
        st.error(str(exc))
        st.stop()

    top, conf = rec.table.iloc[0], rec.confidence
    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"Khuyến nghị: {top.backend}")
        st.write(f"Độ trung thực dự đoán: **{top.predicted_fidelity:.3f}** · độ sâu sau biên dịch "
                 f"{int(top.transpiled_depth)} · {int(top.two_qubit_gates)} cổng 2 qubit")
    with right:
        st.metric("Mức tin cậy", conf.level)
        st.write(f"Phiếu bầu của cây: **{conf.tree_vote:.0%}** chọn cùng backend")
        st.write("Model A " + ("**đồng thuận**" if conf.models_agree else "**không đồng thuận**"))
        if conf.historical_top1 is not None:
            st.write(f"Mức này trên mạch chưa thấy khi kiểm thử: top-1 đúng {conf.historical_top1:.0%} "
                     f"(n={conf.historical_n} mạch)")
    for message in conf.warnings:
        st.warning(message)

    shown = rec.table.rename(columns={
        "backend": "Backend", "rank_model_c": "Hạng (C)", "predicted_fidelity": "Fidelity dự đoán (C)",
        "rank_model_a": "Hạng (A)", "top_vote_share": "Phiếu hạng 1", "uncertainty_y": "Độ lệch giữa cây",
        "gate_count": "Số cổng", "two_qubit_gates": "Cổng 2q", "transpiled_depth": "Độ sâu",
        "mean_readout_error": "Sai số đọc TB", "mean_2q_error": "Sai số 2q TB"})
    st.dataframe(shown[["Hạng (C)", "Backend", "Fidelity dự đoán (C)", "Phiếu hạng 1", "Hạng (A)", "Số cổng",
                        "Cổng 2q", "Độ sâu", "Sai số đọc TB", "Sai số 2q TB"]], hide_index=True, width="stretch")
    st.bar_chart(rec.table.set_index("backend")[["predicted_fidelity"]])

    if verify:
        with st.spinner("Đang chạy Aer…"):
            check = run_in_worker(get_recommender().verify_with_simulation, circuit)
        check["Hạng mô phỏng"] = range(1, len(check) + 1)
        st.subheader("Đối chiếu với mô phỏng nhiễu (1 seed, 4096 shots)")
        st.dataframe(check, hide_index=True, width="stretch")
        st.caption("Mô phỏng chỉ là nhãn tham chiếu của đồ án; chưa kiểm chứng trên phần cứng thật.")

    with st.expander("Giới hạn cần biết"):
        st.markdown(
            "- Nhãn huấn luyện đến từ mô phỏng Aer; thiết bị tổng hợp chỉ có nhiễu depolarizing, nên **không có "
            "drift, crosstalk hay relaxation thật**; chưa kiểm chứng trên phần cứng.\n"
            "- Mô hình học trên 42 mạch GHZ/QFT/Random 3–5 qubit; mạch ngoài vùng này bị cảnh báo. Bernstein–Vazirani "
            "và QAOA có trong ground truth M3 nhưng không có trong dữ liệu huấn luyện, nên là ngoại suy.\n"
            "- Mức tin cậy là tín hiệu thực nghiệm (phiếu cây, đồng thuận, vùng huấn luyện), không phải xác "
            "suất đã hiệu chỉnh; bảng độ tin cậy lịch sử chỉ dựa trên 42 mạch.")
else:
    st.info("Chọn hoặc dán một mạch ở thanh bên rồi bấm **Xếp hạng backend**.")
