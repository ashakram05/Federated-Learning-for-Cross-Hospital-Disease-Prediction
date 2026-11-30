"""Generate clean, output-free teaching notebooks; run from repository root."""
import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(True)}


setup = [md("""## 1. Open the project
Local Jupyter: run from this repository's environment. Colab: upload a ZIP of
the project to `/content`, unzip it, and set PROJECT below to its extracted folder.
Include `federated/`, `scripts/`, `results/raw_data_audit.json`,
`results/revised_partition_summary.json`, both audited raw files at their original
paths, and the complete `data/processed/revised_v1/` directory (including JSON).
These ignored data files are absent from a Git clone. Use your team's private
storage for transfer. Never commit notebook outputs containing patient records.
Install dependencies in the next cell, then restart the runtime if requested.
"""), code("%pip install tensorflow==2.21.0 pandas numpy scikit-learn matplotlib flwr==1.28.0"),
code("""from pathlib import Path
import os, sys
PROJECT = Path('/content/Federated-Learning-for-Cross-Hospital-Disease-Prediction') if Path('/content').exists() else Path.cwd()
# If Jupyter starts inside notebooks/, find the repository above it.
if not (PROJECT / 'federated/model.py').exists():
    PROJECT = next((p for p in PROJECT.parents if (p / 'federated/model.py').exists()), PROJECT)
assert (PROJECT / 'federated/model.py').exists(), 'Set PROJECT to your extracted project folder'
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
from scripts.verify_revised_data import verify
verify()  # Checks raw hashes, saved splits, scaling and cross-split overlap.
print('Verified revised data')
""")]

central = [md("""# Centralized FNN — step by step
Train one disease task using the shared 64/32 network. Choose checkpoints by
validation loss; evaluate the held-out test only after selection. This notebook
reuses the verified runner, so notebook and script experiments follow one protocol.
Run cells in order. A fresh output folder is required for every experiment.
"""), *setup, md('## 2. Choose a task and inspect the network'), code("""from federated.model import build_model
from scripts.train_centralized_fnn import TASKS, load_split, train
TASK = 'cardiovascular'  # or diabetes_full / diabetes_reduced
EPOCHS, BATCH_SIZE = 20, 256
from datetime import datetime, timezone
OUTPUT = Path('results/revised_v1/notebook_fnn') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
disease, prefix, target = TASKS[TASK]
_, _, features = load_split(Path('data/processed/revised_v1') / disease / f'{prefix}train.csv', target)
build_model(len(features)).summary()
"""), md("""## 3. Train and save
The runner calls `build_model()`, fits training batches, saves the checkpoint with
the lowest validation loss, reloads it, then evaluates validation and test.
Outputs: `model.keras` and `result.json`. Existing experiments are preserved.
"""), code('train(TASK, OUTPUT, EPOCHS, BATCH_SIZE)'), md('## 4. Plot learning curves and read results'), code("""import json
import matplotlib.pyplot as plt
result = json.loads((OUTPUT / TASK / 'result.json').read_text())
plt.plot(result['history']['loss'], label='Training')
plt.plot(result['history']['val_loss'], label='Validation')
plt.xlabel('Epoch (zero-based plot index)'); plt.ylabel('Binary cross-entropy'); plt.legend(); plt.show()
print('Selected epoch:', result['selected_epoch'])
print('Held-out metrics:', result['metrics'])
print('Saved model:', OUTPUT / TASK / 'model.keras')
""")]

federated = [md("""# Three-hospital Flower FedAvg smoke experiment
Two rounds, one local epoch, all three hospitals per round. Each client starts
from the same global weights; Flower combines updates weighted by training
sample count. Clients execute sequentially in this runtime; this is not a
networked Flower server/client deployment or a privacy mechanism.
Uses complete revised training partitions (seed 42, alpha 0.5), without balancing
or subsampling. Validation is central and never enters local training. Test is
deliberately not evaluated in this smoke experiment. This is not a performance
comparison with the 20-epoch centralized run.
"""), *setup, md('## 2. Configure the experiment and check hospital ownership'), code("""import json, hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from datetime import datetime, timezone
from federated.model import build_model, dataset
from scripts.train_centralized_fnn import TASKS, load_split, evaluate, digest
from scripts.partition_data import partition
from flwr.server.strategy import FedAvg
from flwr.common import FitRes, Status, Code, ndarrays_to_parameters, parameters_to_ndarrays

TASK = 'cardiovascular'  # or diabetes_full / diabetes_reduced
ROUNDS, LOCAL_EPOCHS, BATCH_SIZE = 2, 1, 256
assert TASK in TASKS and ROUNDS > 0 and LOCAL_EPOCHS > 0
disease, prefix, target = TASKS[TASK]
root = Path('data/processed/revised_v1') / disease
train_path, val_path = root / f'{prefix}train.csv', root / f'{prefix}validation.csv'
x, y, features = load_split(train_path, target)
vx, vy, _ = load_split(val_path, target, features)
summary = json.loads(Path('results/revised_partition_summary.json').read_text())[disease]
assert digest(train_path) == summary['source_sha256'][train_path.as_posix()]
assert summary['seed'] == 42 and summary['alpha'] == 0.5
clients = partition([str(int(label)) for label in y], seed=42, alpha=0.5)
assert sorted(i for ids in clients for i in ids) == list(range(len(y)))
for ids, saved in zip(clients, summary['clients']):
    counts = {str(k): int(sum(y[ids] == k)) for k in (0, 1)}
    assert len(ids) == saved['sample_count'] and counts == saved['class_counts']
display(pd.DataFrame([{'hospital': name, 'samples': len(ids), 'positive': int(y[ids].sum())}
                      for name, ids in zip('ABC', clients)]))
"""), md("""## 3. Train clients and aggregate each round
For this smoke run, Adam optimizer state resets for every client every round.
Only model weights are aggregated. `payload_bytes` counts NumPy weight bytes
uploaded by clients; it excludes serialization, transport and download overhead.
"""), code("""OUTPUT = Path('results/revised_v1/notebook_fedavg_smoke') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') / TASK
OUTPUT.mkdir(parents=True, exist_ok=False)
global_model = build_model(len(features))
weights = global_model.get_weights()
strategy = FedAvg(min_fit_clients=3, min_available_clients=3, accept_failures=False)
history = []
for server_round in range(1, ROUNDS + 1):
    updates, participation = [], []
    for client_id, (name, ids) in enumerate(zip('ABC', clients)):
        tf.keras.backend.clear_session()
        local = build_model(len(features), seed=42 + server_round * 3 + client_id)
        local.set_weights(weights)
        fit = local.fit(dataset(x[ids], y[ids], BATCH_SIZE, training=True),
                        epochs=LOCAL_EPOCHS, verbose=2)
        updated = local.get_weights()
        assert all(np.isfinite(w).all() for w in updated)
        response = FitRes(status=Status(code=Code.OK, message=''),
                          parameters=ndarrays_to_parameters(updated),
                          num_examples=len(ids), metrics={})
        updates.append((None, response))  # proxy unused by built-in FedAvg aggregation
        participation.append({'hospital': name, 'samples': len(ids),
                              'loss': float(fit.history['loss'][-1]),
                              'payload_bytes': sum(w.nbytes for w in updated)})
    parameters, _ = strategy.aggregate_fit(server_round, updates, failures=[])
    assert parameters is not None
    weights = parameters_to_ndarrays(parameters)
    tf.keras.backend.clear_session()
    global_model = build_model(len(features))
    global_model.set_weights(weights)
    metrics = evaluate(global_model, vx, vy)
    assert all(np.isfinite(v) for k, v in metrics.items() if k != 'confusion_matrix_labels_0_1')
    record = {'round': server_round, 'clients': participation, 'validation_metrics': metrics}
    history.append(record)
    (OUTPUT / 'rounds.json').write_text(json.dumps(history, indent=2))
    print('Round', server_round, 'validation:', metrics)
global_model.save(OUTPUT / 'model.keras')
"""), md('## 4. Save experiment metadata and plot validation loss'), code("""import importlib.metadata
import matplotlib.pyplot as plt
result = {'status': 'Completed', 'experiment': 'sequential_flower_fedavg_smoke',
          'task': TASK, 'rounds': ROUNDS, 'local_epochs': LOCAL_EPOCHS,
          'batch_size': BATCH_SIZE, 'seed': 42, 'alpha': 0.5,
          'features': features, 'optimizer_state': 'reset every client/round',
          'test_evaluated': False, 'history': history,
          'data_sha256': {'train': digest(train_path), 'validation': digest(val_path)},
          'code_sha256': {'federated/model.py': digest('federated/model.py'),
                          'notebook': digest('notebooks/03_federated_fnn_smoke.ipynb')},
          'versions': {p: importlib.metadata.version(p) for p in ['tensorflow', 'flwr', 'numpy', 'pandas', 'scikit-learn']},
          'limitations': ['Sequential single-runtime simulation; no network transport.',
                         'No privacy guarantee; centrally fitted preprocessing.',
                         'Smoke run only; unequal budget to centralized experiment.']}
(OUTPUT / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
plt.plot([r['round'] for r in history], [r['validation_metrics']['binary_crossentropy'] for r in history], marker='o')
plt.xlabel('Round'); plt.ylabel('Validation binary cross-entropy'); plt.show()
print('Saved experiment:', OUTPUT)
""")]

if __name__ == '__main__':
    for name, cells in [('02_centralized_fnn.ipynb', central), ('03_federated_fnn_smoke.ipynb', federated)]:
        notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                               'language_info': {'name': 'python'}, 'colab': {'provenance': []}},
                    'nbformat': 4, 'nbformat_minor': 5}
        for i, cell in enumerate(cells):
            cell['id'] = f'cell-{i:02d}'
        (Path('notebooks') / name).write_text(json.dumps(notebook, indent=2) + '\n', encoding='utf-8')
