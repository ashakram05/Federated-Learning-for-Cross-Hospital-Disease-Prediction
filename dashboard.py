"""Read-only dashboard for saved research artifacts. Launch with streamlit run dashboard.py."""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
FEDAVG_RUN = "results/revised_v1/notebook_fedavg_smoke/20261119T134708695132Z/cardiovascular"
LOCAL_RESULT = "results/revised_v1/local_fnn/cardiovascular/result.json"
MATCHED_RESULTS = "results/revised_v1/matched_fnn"
NETWORK_RESULTS = "results/revised_v1/network_fedavg/summary.json"
VALIDATION_METRICS = {
    "ROC-AUC": "roc_auc", "Recall": "recall", "F1": "f1", "Loss": "binary_crossentropy"
}
TEST_METRICS = {
    "ROC-AUC": "roc_auc", "Average precision": "average_precision",
    "Precision": "precision", "Recall": "recall", "F1": "f1",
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


def show_matched_results(task):
    st.subheader("Held-out neural network comparison")
    report = load(f"{MATCHED_RESULTS}/{task}/result.json")
    if report is None:
        return
    try:
        labels = {"centralized": "Centralized FNN", "fedavg": "FedAvg",
                  **{f"hospital_{name}": f"Hospital {name} only" for name in "ABC"}}
        if report["task"] != task:
            raise ValueError("Result task does not match selection")
        rows = []
        for name, label in labels.items():
            entry = report["models"][name]
            rows.append({"Model": label, "Threshold": entry["threshold"],
                         **{title: entry["test"][key] for title, key in TEST_METRICS.items()}})
        st.caption(f"Shared test split with {report['test_rows']:,} rows. "
                   f"Up to {report['max_passes_per_training_row']} passes over each training row. "
                   "Checkpoints and diabetes thresholds were selected on validation data.")
        st.table(rows)
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Invalid held-out comparison: {error}")
        return
    with st.expander("FedAvg rounds and participation"):
        rounds = load(f"{MATCHED_RESULTS}/{task}/fedavg/rounds.json", list)
        if rounds:
            try:
                st.table([
                    {"Round": entry["round"],
                     "Hospitals": ", ".join(client["hospital"] for client in entry["clients"]),
                     "Validation loss": entry["validation_metrics"]["binary_crossentropy"],
                     "Uploaded array bytes": sum(client["payload_bytes"] for client in entry["clients"])}
                    for entry in rounds
                ])
                st.caption("Uploaded array sizes are measured in the sequential simulation before serialization.")
            except (KeyError, TypeError) as error:
                st.error(f"Invalid round history: {error}")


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


def show_network_results(task):
    if not (ROOT / NETWORK_RESULTS).exists():
        return
    summary = load(NETWORK_RESULTS)
    if not summary:
        return
    task_results = summary.get("tasks", {}).get(task)
    if not task_results:
        return
    with st.expander("Networked FedAvg and measured traffic"):
        try:
            rows = [
                {"Seed": seed, "Validation ROC-AUC": auc, "TCP payload bytes": size}
                for seed, auc, size in zip(summary["seeds"], task_results["roc_auc"]["values"],
                                           task_results["tcp_payload_bytes"], strict=True)
            ]
            st.caption(f"{summary['rounds']} rounds per seed over localhost gRPC. "
                       "TCP payload includes HTTP/2 and gRPC framing.")
            st.table(rows)
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Invalid network results: {error}")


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
    st.write("See Central server for the hospital-local and FedAvg test comparison.")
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
    show_matched_results(f"{disease}{suffix}")
    show_network_results(f"{disease}{suffix}")
    if disease == "cardiovascular":
        show_cardiovascular_results()
    st.subheader("Privacy")
    st.write("The network study checks which fields clients send and tests TLS on localhost. "
             "The server receives individual model updates. See the research report for the privacy assessment.")
