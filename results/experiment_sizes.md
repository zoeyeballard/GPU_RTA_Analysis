# Phase 9 Experiment Sizes

This sizing record was generated from `config/phase9.conf` and `phase9_calibration.csv` by the Phase 9 experiment code. Detailed calibration measurements are in `results/phase9_calibration.csv`; experiment volumes and projections are in `results/phase9_plan.csv`.

## Configuration and volume

- Utilization cells: `21`; range and step are read from the configuration.
- RTA: `47620` sets per utilization cell, at least `1000020` per task-count/period/deadline combination; total configured RTA volume `16000320` sets.
- Simulation: `512` sampled sets per cell and `64` trials per sampled set for each configured execution model.
- Near-boundary sampling targets `0.5` of the simulation sample from RTA-unschedulable or near-boundary strata; RTA-unschedulable sets receive a target fraction of `0.25`.

Simulation estimates are weighted back to the full generated population across RTA categories and response-ratio bins. Wilson bounds use the corresponding weight-derived effective sample sizes; interpret them as approximate intervals for this stratified design. Empty population bins are reported as `NA`.

## Calibration and projected runtime

Calibration used the CPU OpenMP reference and both CUDA mappings on the configured calibration sample, at the configured task count. The slowest measured OpenMP, thread-per-trial, and warp-per-set rows were `4396.49`, `1083.85`, and `877.56` ms, respectively. The conservative per-cell projection uses the configured warp-per-set mapping and scales it by the simulation sample ratio and the largest/configured calibration task-count ratio; that yields `898.621` ms per simulation cell. The projected sweep for one execution model is `301937` ms, below the per-experiment ten-minute limit. These are projections, not measured experiment runtimes.

The empirical execution model uses the synthetic stand-in documented in `data/README.md`, not measured latency samples.
