"""Read-only dashboard for saved research artifacts. Launch with streamlit run dashboard.py."""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
FEDAVG_RUN = "results/revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular"
LOCAL_RESULT = "results/revised_v1/local_fnn/cardiovascular/result.json"
VALIDATION_METRICS = {
    "ROC-AUC": "roc_auc", "Recall": "recall", "F1": "f1", "Loss": "binary_crossentropy"
}


def load(relative, expected_type=dict):
    path = ROOT / relative
    if not path.exists():
        st.info(f"Unavailable: {relative}")
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, expected_type):
            raise ValueError(f"Expected JSON data of type {expected_type.__name__}")
        return result
    except (OSError, ValueError) as error:
        st.error(f"Cannot load {relative}: {error}")
        return None


def validation_row(label, metrics):
    return {"Model": label, **{name: metrics[key] for name, key in VALIDATION_METRICS.items()}}


def show_cardiovascular_results():
    st.subheader("Saved FedAvg simulation")
    st.caption("Cardiovascular · sequential simulation · validation split")
    rounds = load(f"{FEDAVG_RUN}/rounds.json", list)
    run = load(f"{FEDAVG_RUN}/result.json")
    if rounds is None or run is None:
        return
    if not rounds or rounds != run.get("history"):
        st.error("Saved FedAvg rounds do not match the run record.")
        return
    try:
        rows = [
            {"Round": entry["round"],
             "Hospitals": ", ".join(c["hospital"] for c in entry["clients"]),
             "Validation loss": entry["validation_metrics"]["binary_crossentropy"],
             "Validation ROC-AUC": entry["validation_metrics"]["roc_auc"]}
            for entry in rounds
        ]
        st.table(rows)
        local = load(LOCAL_RESULT)
        if local is None:
            return
        if local.get("data_sha256") != run["data_sha256"]:
            st.error("Local and FedAvg results use different data splits.")
            return
        final_round = rounds[-1]
        comparison = [
            validation_row(f"Hospital {entry['hospital']} only", entry["validation_metrics"])
            for entry in local["hospitals"]
        ]
        comparison.append(validation_row(f"FedAvg round {final_round['round']}",
                                         final_round["validation_metrics"]))
    except (KeyError, TypeError) as error:
        st.error(f"Invalid cardiovascular training results: {error}")
        return
    st.subheader("Local-only and FedAvg comparison")
    st.caption("Preliminary · shared validation split · threshold 0.5 for recall and F1. "
               "Local models retain Adam state across two epochs. FedAvg resets Adam each round.")
    st.table(comparison)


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
    if disease == "cardiovascular":
        st.write("See Central server for local validation results and FedAvg participation.")
    else:
        st.write("Local training and federated results are unavailable for diabetes.")
with server_view:
    st.subheader("Global model")
    suffix = f"_{representation}" if representation else ""
    baseline = load(f"results/revised_v1/{disease}/centralized_baseline{suffix}.json")
    if baseline:
        st.subheader("Saved centralized Logistic Regression baseline")
        st.caption("Revised v1 fixed baseline · held-out test performance · not federated results")
        metrics = baseline["metrics"]
        st.table([{"Metric": key, "Value": metrics[key]} for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]])
        st.write("Confusion matrix: rows=true, columns=predicted; class order [0, 1]")
        st.table(metrics["confusion_matrix_labels_0_1"])
    if disease == "cardiovascular":
        show_cardiovascular_results()
    st.subheader("Privacy")
    st.write("Not implemented. Federated learning alone does not guarantee privacy.")
