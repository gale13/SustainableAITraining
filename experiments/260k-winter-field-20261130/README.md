# Section 5.1 · Winter field comparison of LYA and procurement baselines

Eight independent RTX 5090 training runs replay two OpenCEM winter days from 07:00 Asia/Shanghai. Each run trains TinyStories-260K from scratch for 30 tasks of four epochs, using the same task seeds (1337–1366), initial weights and epoch sample orders across policies. Market uses batch 128 with a 30% green PPA. LYA chooses its batch each epoch using its frozen mean models and the latest observed PV power. It uses PV100, V = 0.1, σₑ = 0.24 and weights (100, 10, 1).

Market+DR uses the online dual controller to select a batch and a procurement fraction at each epoch. Both variants have the same ex ante green-electricity budget of 0.6153932544 CNY per 30 tasks. Market+DR (PV) can purchase up to the historical PV100 supply. Market+DR (firm) has firm supply throughout the run. The green purchase price is the time-of-use grid price plus 0.04028 CNY/kWh.

## Paired field results

| Policy | Jan 1 emissions (kg CO₂) | Jan 1 cost (CNY) | Feb 13 emissions (kg CO₂) | Feb 13 cost (CNY) |
|---|---:|---:|---:|---:|
| Grid | 2.134086 | 2.647522 | 2.168626 | 2.687924 |
| Market | 1.493860 | 2.484006 | 1.518038 | 2.522496 |
| Market+DR (PV) | 1.775216 | 2.780021 | 1.841583 | 2.850857 |
| Market+DR (firm) | 1.525189 | 2.655406 | 1.616550 | 2.781134 |
| LYA | 1.232899 | 2.150294 | 1.078477 | 2.027042 |

Each column covers 30 completed tasks starting at 07:00 local time. Grid uses the physical load trace of the same-date Market run with grid-only settlement. Each of the four other policies has one hardware run per date. On January 1 / February 13, respectively, the GPU assignments were 0 / 1 for Market, 0 / 1 for Market+DR (PV), 2 / 3 for Market+DR (firm) and 5 / 6 for LYA. The two sets using GPU 0 / 1 ran separately. All four Market+DR runs met their green-electricity budgets, DWAE limit of 0.24 and 24-hour deadline.

Market had the lowest emissions and cost among the four baselines on both dates. Against this baseline, LYA reduced emissions by 17.47% on January 1 and 28.96% on February 13. The corresponding simulator reductions were 6.56% and 19.72%. Each percentage uses the same-date Market emissions as denominator. Physical GPU electricity and elapsed time were measured on hardware. Cost and market-based emissions were calculated from those measurements and the historical supply and settlement rules. The grid emissions factor is 0.6096 kg CO₂/kWh.

[Full-precision baseline table (CSV)](analysis/winter_baseline_comparison.csv) · [Market+DR budget and measurement audit](analysis/winter30_dr_comparison.json) · [Market and LYA totals](analysis/winter30_market_comparison.json) · [Paper figure (PDF)](figure/winter_pair_colocation.pdf) · [Per-task series](figure/winter_pair_task_emissions.csv) · [Release archives](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_field_2026_11_30)

## Files

- [LYA](deployments/lya), [Market](deployments/market) and [Market+DR](deployments/market-dr) have separate deployment snapshots, each containing the trainer, launcher, controller and settlement code, meter, frozen inputs and bundle manifest. [Training input preparation](training_inputs) is shared.
- [Epoch metrics and run configurations](metrics) cover all eight runs. The [Release](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_field_2026_11_30) holds one archive per GPU run. Each contains the original power trace, epoch records, worker log, initialization and completion records, and all 30 final model/optimizer/RNG checkpoints.
- The original power traces, epoch records, task initialization and completion records, and checkpoints match the server files byte for byte. Infrastructure paths and GPU identifiers use portable labels in the distributed metadata. The [original LYA and Market digests](server_file_digests.json) and [original Market+DR digests](market-dr-server-file-digests.json) are separate from the two portable archive checksum lists.
- Offline verification is recorded for [LYA and Market](analysis/verification.json) and [Market+DR](analysis/market_dr_verification.json). See the [OpenCEM attribution](provenance/opencem/UPSTREAM_NOTICE.md).

## Recompute results without a GPU

Download the eight tar.zst files from the Release into this experiment directory. Use GNU tar with zstd or bsdtar. The checksum lists below are included in this directory.

```sh
sha256sum -c release-SHA256SUMS
sha256sum -c release-SHA256SUMS-market-dr
mkdir -p raw
for archive in winter30-*.tar.zst; do tar -xf "$archive" -C raw; done
python3 analysis/compare_winter_market.py raw/market/results raw/lya/results --output market.json
python3 analysis/compare_winter_dr.py raw/market-dr/results raw/market/results --output dr.json
cmp market.json analysis/winter30_market_comparison.json
cmp dr.json analysis/winter30_dr_comparison.json
python3 analysis/winter_baseline_table.py dr.json market.json > table.csv
cmp table.csv analysis/winter_baseline_comparison.csv
python3 figure/winter_pair_figure.py
```

The audits compare the same-date task seeds, initial weights and epoch sample orders and reconcile the metered energy intervals with the epoch and run totals. The table contains eight measured trajectories and the two corresponding Grid settlements. The paper figure shows the LYA and Market trajectories.

## Reproduce training

Use a Linux CUDA host with NVIDIA driver/NVML, a C++17 compiler, PyTorch (the runs recorded 2.7.1+cu128), NumPy, pandas, sentencepiece and nvidia-ml-py. Use the physical GPU indices listed above for each deployment. The commands below use the portable data root referenced by the release sources. The corpus preparation downloads the public source and checks the archive, tokenizer and shard counts.

```sh
experiment_dir=$(pwd)
profile_dir=/data/experiments/tinystories-profile-04
mkdir -p "$profile_dir"
export PYTHONPATH="$experiment_dir/deployments/lya/transformer_profiling"
python3 training_inputs/stories260k/prepare.py "$profile_dir"
cp training_inputs/expected_initializations.json "$profile_dir/"
```

Compare the generated train.u16 and valid.u16 hashes to training_inputs/data/manifest.json. From the experiment directory, choose one of the three deployments. Market and Market+DR share two GPU indices and should be launched separately.

```sh
policy=market-dr  # alternatives: market, lya
export PYTHONPATH="$PWD/deployments/$policy/transformer_profiling"
python3 "deployments/$policy/ServerResult/260k-section51-field-180/launch.py" "--paired-$policy"
```

Each launcher checks the deployed source and data digests and verifies the historical window and pricing on CPU before launching. New measurements go under that deployment's results directory. Public input preparation follows the [260K upstream recipe](provenance/260k-recipe.md).
