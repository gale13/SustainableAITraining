# Section 5.1 field experiment: 180 TinyStories tasks per policy

Each policy trained 180 TinyStories-260K models on one RTX 5090. The five runs used the same seeds (1337–1516), initial weights and epoch-level data permutations. Each task started from scratch and completed four epochs. The GPU supplied the measured elapsed time, losses and energy demand. Each run advanced its own historical clock from 08:00 on March 14, 2026 (Asia/Shanghai), using the measured elapsed time. Electricity cost and market-based emissions are calculated from historical PV supply and the study tariffs.

| GPU | Policy | Hours | Electricity cost (CNY) | Emissions (kg CO₂) |
|---:|---|---:|---:|---:|
| 0 | Grid | 37.35 | 15.795 | 12.810 |
| 1 | Market | 37.66 | 14.962 | 9.042 |
| 2 | Market+DR (PV) | 40.52 | 15.559 | 11.239 |
| 3 | Market+DR (firm) | 39.50 | 16.443 | 9.635 |
| 4 | Co-location (LYA) | 106.42 | 10.861 | 8.121 |

Market had the lowest cost and emissions of the four baselines. Relative to Market, LYA reduced cost by 27.41% and emissions by 10.19%. Each policy ran once on its assigned card. The comparison includes variation between cards.

![Electricity cost and market-based emissions for the five policies](analysis/march180_field_bars.png)

[Paper figure (PDF)](analysis/march180_field_bars.pdf) · [Full-precision results](analysis/march180_field_totals.csv) · [Audit](analysis/march180_field_audit.json) · [Per-epoch records](metrics/march180) · [Deployed training, metering and policy code](deployments/march180/ServerResult/260k-section51-field-180) · [Release downloads](https://github.com/gale13/SustainableAITraining/releases/tag/section51_march180_field_2026_12_02)

## Inspect the data and reproduce the paper figure

The release includes one archive per GPU. Together they contain all 3,600 epoch records, power samples, task initialization and completion records, 900 final task checkpoints, and worker logs. Each GPU archive has a file-level checksum list. Original scientific measurements and checkpoints are byte-for-byte copies. Host-specific paths and GPU identifiers in deployment and run metadata are replaced by portable paths and GPU indices. The Git tree also includes the deployed PV window, model coefficients, and energy/price and controller configurations. The public TinyStories corpus can be prepared from the input recipe and manifest. The compiler caches are omitted.

From this experiment directory, with GitHub CLI, tar with zstd support, Python 3 and Matplotlib:

```sh
mkdir -p download raw
gh release download section51_march180_field_2026_12_02 --repo gale13/SustainableAITraining --dir download
(cd download && shasum -a 256 -c SHA256SUMS)
for archive in download/march180-gpu*.tar.zst; do tar -xf "$archive" -C raw; done
for gpu in raw/march180/results/gpu*; do (cd "$gpu" && shasum -a 256 -c SHA256SUMS); done
python3 analysis/audit_march180.py raw/march180/results > reproduced.json
cmp reproduced.json analysis/march180_field_audit.json
python3 analysis/plot_march180.py
```

The audit pairs every task and epoch across all five policies and reconciles the 1,938,769 metered intervals in the formal runs against the epoch and final ledgers. The power files preserve the original samples, including any beyond the formal end point. The plotting script writes the CSV, PDF and PNG alongside its input JSON.

## Reproduce training

The five policies use the original deployment snapshot under `deployments/march180`. Grid and Market use batch 128. Both Market+DR variants choose batch and green purchases under a CNY 3.692215479779034 budget. LYA chooses the batch each epoch using the mean predictors, phase weights (100, 10, 1), V = 0.1 and an error limit of 0.24. The deployment contains the aligned PV window and the settlement logic. Monthly procurement inputs and local PV costs use the same benchmark as the simulated policies. Training demand is GPU-board energy.

On a Linux CUDA host with five free GPUs, install the numerical and GPU dependencies listed in the [training recipe](provenance/260k-recipe.md). Prepare the dataset under the portable path used by the launcher (or adapt the host paths and refresh the bundle manifest). The launcher verifies the input digests and GPU availability before training.

```sh
experiment_dir=$(pwd)
profile_dir=/data/experiments/tinystories-profile-04
mkdir -p "$profile_dir"
export PYTHONPATH="$experiment_dir/deployments/march180/transformer_profiling"
python3 training_inputs/stories260k/prepare.py "$profile_dir"
cp training_inputs/expected_initializations.json "$profile_dir/"
python3 deployments/march180/ServerResult/260k-section51-field-180/launch.py
```

[Input recipe and digests](training_inputs) · [GPU-archive SHA-256 checksums](release-SHA256SUMS) · [Original server file digests](server-file-digests.json)
