# Winter Market+DR field runs with no duration constraint

Section 5.1, TinyStories-260K on RTX 5090. Both Market+DR variants retain the green-electricity spending budget (0.6153932544 CNY) and duration-weighted average error (DWAE ≤ 0.24). This controller has no elapsed-time multiplier, time budget or completion deadline. Elapsed time is measured and still weights DWAE and advances the electricity and PV clock.

Each hardware run starts at 07:00 Asia/Shanghai on the indicated replay date and completes 30 tasks of four epochs, using seeds 1337–1366. Each run chose batch 128 for 119 epochs and batch 32 for one epoch.

| Replay date | Policy | GPU | Tasks / epochs | Cost (CNY) | Market-based CO₂ (kg) | DWAE | Green spending (CNY) |
|---|---|---:|---:|---:|---:|---:|---:|
| 2026-01-01 | Market+DR (firm) | 2 | 30 / 120 | 2.645778 | 1.517852 | 0.237530 | 0.615393 |
| 2026-02-13 | Market+DR (firm) | 3 | 30 / 120 | 2.770573 | 1.608164 | 0.237558 | 0.615393 |
| 2026-01-01 | Market+DR (PV) | 4 | 30 / 120 | 2.746534 | 1.754500 | 0.237342 | 0.556851 |

The February 13 PV-supply variant has no run in this version. The [comparison CSV](winter30_comparison.csv) labels it as `not_run` and keeps its entries empty. It includes the original results for both dates with separate version labels. Each policy/date/version entry is a single training run or the explicitly marked matched-load Grid calculation.

## Data and reproduction

- [Previous experiment with the 24-hour deadline](../260k-winter-field-20261130/) and its [separate release](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_field_2026_11_30).
- [Completion and constraint checks](completion-audit.json) and [per-epoch measurements and configurations](metrics/). Each run contains 120 contiguous epoch records and 30 task completion markers. Summed epoch accounts and independently recomputed DWAE agree with the server totals.
- [New raw-data release](https://github.com/gale13/SustainableAITraining/releases/tag/section51_winter_dr_no_duration_2026_12_03). Each GPU archive contains original power samples, epoch records, worker log, run metadata, all initial and completion records, and 30 final model/optimizer checkpoints. Verify the downloads with `shasum -a 256 -c SHA256SUMS`. Paths and GPU UUIDs in infrastructure metadata use portable labels. Scientific records are verified byte for byte against the source.
- The five [controller and training files](code/) are the deployed overrides. Their shared code, data configuration, meter and training dependencies come from the [original deployment at its pinned commit](https://github.com/gale13/SustainableAITraining/tree/3bddd798ed82ae6687ff4fefd162d900f14b360e/experiments/260k-winter-field-20261130/deployments/market-dr). To reconstruct the new deployment, copy that directory to a fresh location, overlay the five files onto `ServerResult/260k-section51-field-180/`, and replace its `bundle_hashes.json` with [the updated deployment manifest](bundle_hashes.json). The historical `--winter` assignments in the new launcher cover only the three reported runs.
