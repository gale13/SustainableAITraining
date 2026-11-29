# Section 5.1 · Winter field comparison of LYA and Market

Four independent RTX 5090 training runs replay two OpenCEM winter days from 07:00 Asia/Shanghai. Each run trains TinyStories-260K from scratch for 30 tasks of four epochs, using the same task seeds (1337–1366), initial weights and epoch sample orders across policies. Market uses batch 128 with a 30% green PPA. LYA chooses its batch each epoch using its frozen mean models and the latest observed PV power. It uses PV100, V = 0.1, σₑ = 0.24 and weights (100, 10, 1).

| Historical date | Market GPU | LYA GPU | Market kg CO₂ | LYA kg CO₂ | Field reduction | Simulator reduction |
|---|---:|---:|---:|---:|---:|---:|
| 2026-01-01 | 0 | 5 | 1.493860 | 1.232899 | 17.47% | 6.56% |
| 2026-02-13 | 1 | 6 | 1.518038 | 1.078477 | 28.96% | 19.72% |

Field emissions use physical GPU energy, the elapsed training clock and the corresponding supply rules. The market-based factor on residual demand is 0.6096 kg CO₂/kWh. Each percentage is 100 × (Market − LYA) / Market for that date. Each date and policy has one complete hardware trajectory.

[Paper figure (PDF)](figure/winter_pair_colocation.pdf) · [PNG](figure/winter_pair_colocation.png) · [SVG](figure/winter_pair_colocation.svg) · [Per-task series](figure/winter_pair_task_emissions.csv) · [Full precision comparison](analysis/winter30_market_comparison.json) · [Release assets](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_field_2026_11_30)

## Files

- [deployments/lya](deployments/lya) and [deployments/market](deployments/market) contain the two deployed versions of the trainer, launcher, continuously sampled meter, settlement and controller code, model and calendar inputs, PV database extracts, compiled settlement libraries and launch logs. Each deployment has its own bundle manifest.
- [metrics](metrics) contains the four complete epoch logs, final status, job metadata and run configurations. Epochs include training, probe and validation losses, batch, start/end state, elapsed time, energy, cost and emissions. Both policies use the same external [training input manifest, tokenizer and preparation code](training_inputs).
- Each of the four [Release archives](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_field_2026_11_30) contains one complete worker directory, including power.csv, epochs.jsonl, worker.log, run/status metadata, and the 30 initializations, completion records and final model/optimizer/RNG checkpoints. Every original power, epoch, initialization, completion and checkpoint file matches the server SHA-256. Each task retained its final checkpoint. Compiled kernel caches and the public training corpus are omitted. Infrastructure locations and device UUIDs in the other files use portable labels. [Original file digests](server_file_digests.json) and [portable archive digests](release-SHA256SUMS) use separate manifests.
- [Analysis verification](analysis/verification.json) records the offline reconstruction. The OpenCEM data and interpolation code are attributed in [the upstream notice](provenance/opencem/UPSTREAM_NOTICE.md).

## Recompute results without a GPU

Run the following in this experiment directory after downloading the four tar.zst files into it. Linux tar with zstd or bsdtar can extract them.

```sh
sha256sum -c release-SHA256SUMS
mkdir -p raw
for archive in winter30-*.tar.zst; do tar -xf "$archive" -C raw; done
python3 analysis/compare_winter_market.py raw/market/results raw/lya/results --output comparison.json
cmp comparison.json analysis/winter30_market_comparison.json
python3 figure/winter_pair_figure.py
```

The audit pairs all 480 epoch entries, checks all 120 task completions, verifies Market’s contract share, and integrates the hardware counters through the final epoch. The plotting script uses NumPy, pandas and Matplotlib with the bundled PV database. It regenerates the three-panel figure and its data table. The two PV panels show historical generation and equivalent coverage at the reference load. Each curve in the emissions panel follows one field run.

## Reproduce training

Use a Linux CUDA host with NVIDIA driver/NVML, a C++17 compiler, PyTorch (the runs recorded 2.7.1+cu128), NumPy, pandas, sentencepiece and nvidia-ml-py. Select four idle cards using the documented physical mapping. The commands below use the portable data root referenced by the release sources. The corpus preparation downloads the public source and checks the archive, tokenizer and shard counts.

```sh
experiment_dir=$(pwd)
profile_dir=/data/experiments/tinystories-profile-04
mkdir -p "$profile_dir"
export PYTHONPATH="$experiment_dir/deployments/lya/transformer_profiling"
python3 training_inputs/stories260k/prepare.py "$profile_dir"
cp training_inputs/expected_initializations.json "$profile_dir/"
```

Compare the generated train.u16 and valid.u16 hashes to training_inputs/data/manifest.json. From the experiment directory, choose either deployment in its own shell. The two launchers use different GPU assignments and independent historical clocks.

```sh
policy=lya  # or market
export PYTHONPATH="$PWD/deployments/$policy/transformer_profiling"
python3 "deployments/$policy/ServerResult/260k-section51-field-180/launch.py" "--paired-$policy"
```

Each launcher checks the deployed source and data digests and verifies the historical window and pricing on CPU before launching. New measurements go under that deployment's results directory. Public input preparation follows the [260K upstream recipe](provenance/260k-recipe.md).
