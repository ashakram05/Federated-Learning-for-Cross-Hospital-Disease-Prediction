# Team notebook workflow

1. Keep the existing disease-specific `01_preprocessing.ipynb` notebooks as
   historical preprocessing work. Current experiments use the separately verified
   `revised_v1` splits, not their legacy train/test outputs.
2. Open `02_centralized_fnn.ipynb` to understand the shared network, train a
   selected task and inspect loss curves and saved metrics.
3. Open `03_federated_fnn_smoke.ipynb` for two sequential rounds across all three
   simulated hospitals using Flower's sample-weighted FedAvg aggregation.

Local VS Code: select the project's `.venv` Python kernel. Colab: upload the
notebook and a private ZIP of the project, unzip it under `/content`, then set
`PROJECT` in the setup cell. Follow the notebook's install/restart instructions.
The smoke run is CPU-friendly; a GPU is optional. Colab runtime compatibility
still needs to be checked by running the setup cells there.

A Git clone omits the trained `.keras` files, raw data, revised CSVs and scaler/
source-index JSON. Transfer the complete revised data folder and the two audited
raw files at the paths recorded in `results/raw_data_audit.json`. Alternatively,
with the audited raw inputs present, run `scripts/prepare_revised_data.py` to
generate a new revised folder; it refuses to overwrite an existing one.

The smoke notebook regenerates hospital row indices deterministically and checks
counts, labels and training hashes against `results/revised_partition_summary.json`.
It never balances away the documented non-IID skew. Validation is shared centrally
for this experiment; test is not evaluated. Adam state resets per client/round.

Saved experiments use unique timestamp folders. Download the output folder before
ending a Colab session. Keep notebooks clear of patient records and avoid committing
executed outputs. The model definition stays in `federated/model.py` so all clients
and centralized runs use one architecture.

This smoke notebook directly invokes Flower's aggregation strategy. It does not
start a Flower network, measure network traffic or establish privacy guarantees.
Reference: [Flower strategy documentation](https://flower.ai/docs/framework/1.18/en/how-to-implement-strategies.html).

`scripts/create_training_notebooks.py` regenerates these notebooks from their
source cells; change that file too if maintaining generated notebook content.
`scripts/check_training_notebooks.py --execute-smoke` runs the smoke notebook code
locally without installation magic or writing execution outputs into the notebook.
