"""Read-only dashboard for saved research artifacts. Launch with streamlit run dashboard.py."""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


def load(relative):
    path = ROOT / relative
    if not path.exists():
        st.info(f"Unavailable: {relative}")
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except (OSError, ValueError) as error:
        st.error(f"Cannot load {relative}: {error}")
        return None


st.set_page_config(page_title="Cross-hospital FYP", layout="wide")
st.title("Cross-hospital disease prediction")
st.caption("Academic prototype · simulated hospitals · public datasets · no clinical validation")
st.info("Revised v1: group-disjoint train/validation/test splits. Shared preprocessing is fitted on simulated training data only.")
disease = st.selectbox("Disease task", ["cardiovascular", "diabetes"])
representation = st.selectbox("Diabetes representation", ["full", "reduced"]) if disease == "diabetes" else None
hospital_view, server_view = st.tabs(["Hospital", "Central server"])
summary = load("results/revised_partition_summary.json")
with hospital_view:
    name = st.selectbox("Simulated hospital", ["A", "B", "C"])
    if summary and disease in summary:
        info = summary[disease]
        st.info(info["status"])
        client = next(c for c in info["clients"] if c["hospital"] == name)
        st.metric("Training records", client["sample_count"])
        st.table([{"Class": label, "Count": count} for label, count in sorted(client["class_counts"].items())])
        if min(client["class_counts"].values()) / client["sample_count"] < 0.01:
            st.warning("Extreme class imbalance: fewer than 1% of this hospital's training records belong to its minority class.")
        st.caption(f"Dirichlet alpha={info['alpha']} · seed={info['seed']} · training indices only")
    st.write("Local training: Not run. Local metrics: Unavailable. Federated participation: Not run.")
with server_view:
    st.subheader("Global model")
    st.write("Federated training: Not implemented. Completed rounds: Unavailable. Global metrics: Unavailable.")
    st.write("Configured simulated clients: 3. Communication measurements: Unavailable.")
    suffix = f"_{representation}" if representation else ""
    baseline = load(f"results/revised_v1/{disease}/centralized_baseline{suffix}.json")
    if baseline:
        st.subheader("Saved centralized Logistic Regression baseline")
        st.caption("Revised v1 fixed baseline · held-out test performance · not federated results")
        metrics = baseline["metrics"]
        st.table([{"Metric": key, "Value": metrics[key]} for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]])
        st.write("Confusion matrix: rows=true, columns=predicted; class order [0, 1]")
        st.table(metrics["confusion_matrix_labels_0_1"])
    st.write("Centralized / local-only / federated comparison: Unavailable until matching runs exist.")
    st.subheader("Privacy")
    st.write("Not implemented. Federated learning alone does not guarantee privacy.")
