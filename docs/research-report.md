# Cross-Hospital Federated Learning Research Report

## Research question

Can three simulated hospitals train a shared disease classifier from model
updates, and how does its performance compare with training centrally or at
one hospital? The study uses public cardiovascular and diabetes data. The
diabetes full and reduced feature sets share records and split assignments.

## Data and methods

The revised pipeline removes exact duplicates in the raw data, groups equal
feature vectors before splitting, and fits scaling only on training data.
Independent verification found zero shared feature vectors across splits.
Cardiovascular has 43,915 training, 10,978 validation, and 13,723 test rows.
Each diabetes feature set has 146,864 training, 36,716 validation, and
45,894 test rows. The three simulated hospitals receive distinct training
rows from a class-wise Dirichlet assignment with alpha 0.5. The hospitals
have different label distributions, and their identities are simulated.
See [dataset sources](dataset-sources.md) and the
[experiment protocol](experiment-protocol.md).

The neural network uses 64 and 32 ReLU units, dropout 0.3, and a sigmoid
output. In the matched study, centralized and hospital-local models trained
for up to ten epochs. Sequential FedAvg used ten rounds with one local
epoch per round and an optimizer reset each round. Checkpoints were chosen
by validation loss. The diabetes decision thresholds maximized validation
F1. Cardiovascular used a fixed threshold of 0.5.

## Held-out model comparison

| Task | Centralized ROC-AUC | Centralized F1 | FedAvg ROC-AUC | FedAvg F1 | FedAvg precision | FedAvg recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Cardiovascular](../results/revised_v1/matched_fnn/cardiovascular/result.json) | 0.804 | 0.719 | 0.782 | 0.714 | 0.579 | 0.930 |
| [Diabetes, full](../results/revised_v1/matched_fnn/diabetes_full/result.json) | 0.806 | 0.463 | 0.804 | 0.463 | 0.370 | 0.618 |
| [Diabetes, reduced](../results/revised_v1/matched_fnn/diabetes_reduced/result.json) | 0.790 | 0.443 | 0.783 | 0.438 | 0.334 | 0.635 |

Cardiovascular FedAvg had higher recall and lower precision than the
centralized FNN. At the fixed threshold, two hospital-local models
predicted all test cases as negative and one predicted all as positive.
Full-feature diabetes FedAvg and the centralized FNN had similar F1.
Diabetes precision remained low after thresholds were chosen on validation.
The held-out results come from one seed, and the optimizer treatment differs
between training modes.

## Network and multi-seed results

Each run used one Flower server and three client processes over localhost.
We repeated two rounds for seeds 42, 43, and 44 for each task, keeping data
assignments fixed. The server scored each round on the same validation split.
A dedicated TCP relay counted actual bytes in both directions per hospital,
including gRPC and HTTP/2 framing. The counts cover setup through disconnect.
TCP/IP headers, acknowledgments, and retransmissions are outside the count.

| Task | Final validation ROC-AUC, mean ± sample SD | Mean average precision | TCP payload bytes per run |
| --- | ---: | ---: | ---: |
| Cardiovascular | 0.730 ± 0.020 | 0.711 | 151,110–151,286 |
| Diabetes, full | 0.797 ± 0.001 | 0.400 | 181,979–182,008 |
| Diabetes, reduced | 0.785 ± 0.001 | 0.384 | 172,740–172,792 |

All nine runs completed both rounds with all three clients. The full-feature
diabetes model had the highest mean validation ROC-AUC of the diabetes
representations in these two-round runs. The network study varies training
seeds while keeping the split and hospital assignments fixed. See the
[per-seed summary](../results/revised_v1/network_fedavg/summary.json).

## Privacy assessment

The assessment considers a passive observer of the transport and a
coordinating server that can inspect individual hospital updates. Each
client was given its own temporary training CSV. The server was given the
shared validation CSV. Across the nine unencrypted runs and the TLS check, the server checked all 60 replies for allowed metadata and
the model tensors' shapes, dtypes, and finite values before aggregation.
Update contents consisted of model weights, sample count, hospital ID, and
training loss. The TCP relays retained only directional counts. This checks
what the implementation directly transmits. Model weights and aggregate
statistics can still carry information about training records.

For the full-feature diabetes run at seed 42, three clients completed
both rounds using server-authenticated TLS. A separate handshake probe
negotiated TLS 1.3 with the supplied trust root and rejected the certificate
under default trust. The encrypted run carried **196,363 bytes**, compared
with **182,008 bytes** without TLS, an increase of **14,355 bytes (7.9%)**
for this run. The final validation metrics matched. See the
[TLS run](../results/revised_v1/network_fedavg_tls_verified/diabetes_full/seed_42/result.json)
and [unencrypted run](../results/revised_v1/network_fedavg/diabetes_full/seed_42/result.json).

TLS protects updates in transit and verifies server identity under the
configured trust root. The coordinating server can still read each update.
The prototype uses a common local user account, shared preprocessing, and
simulated hospitals. Client authentication, secure aggregation, formal
differential privacy, and inference-resistance experiments remain unverified.
See the [Flower deployment documentation](https://flower.ai/docs/framework/1.28/en/how-to-enable-tls-connections.html).

## Conclusion and limitations

Across the held-out comparisons, three simulated hospitals trained a shared
model that achieved F1 close to the centralized FNN for these splits.
The network experiments establish that the same training workflow exchanges
updates across separate processes and quantify the transport cost on
localhost. Results use one split per task, and the short multi-seed runs
measure validation variability. Real hospital generalization, wide-area
network performance, and clinical utility require separate evidence.

## Reproduction

Use the locked Python environment and revised training files and manifests
described in the [README](../README.md). Run both studies in new output
directories from the repository root.

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_fnn --output results/revised_v1/matched_fnn_rerun
.\.venv\Scripts\python.exe -m scripts.run_network_fedavg run --output results/revised_v1/network_rerun
.\.venv\Scripts\python.exe -m scripts.run_network_fedavg run --task diabetes_full --seeds 42 --tls --output results/revised_v1/network_tls_rerun
```
