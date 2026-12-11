# Outstanding items

What the proposal or the gap plan asked for that is **not done**, and why.
Each entry says what blocks it and how to unblock it. Everything that *was*
done is in `PROGRESS.md`; claims in `REPORT.md` cite CSVs in `results/`.

Last updated: after gap phase F (perf flame graphs, item 2 resolved).

## Blocked by host permissions (need an administrator)

No permission, driver or kernel setting was changed by the project scripts.

### 1. Nsight Compute hardware metrics (G1)

**Missing:** achieved occupancy, warp execution efficiency
(`smsp__thread_inst_executed_per_inst_executed.ratio`), branch efficiency,
DRAM/L2 throughput and local-memory traffic for the RTA and simulator kernel
variants. Without them, `ncu_value` stays empty in
`results/phase10_warp_efficiency_comparison.csv`, and the software
wasted-lane proxy cannot be checked against hardware.

**Why:** the NVIDIA driver restricts GPU performance counters to
administrators. `/proc/driver/nvidia/params` shows `RmProfilingAdminOnly: 1`,
and every `ncu` run fails with `ERR_NVGPUCTRPERM`
(`results/profiling/phase10_ncu_status.csv`). With this setting, even
launch-statistics metrics are refused.

**Already in place:**
- `scripts/profile_phase10_ncu.sh` profiles each variant separately. It
  selects the variant by its NVTX label, which was checked with Nsight
  Systems to enclose the intended kernel.
- The summary scripts then fill `results/profiling/phase10_ncu_metrics.csv`
  and the `ncu_value` column.
- The plot script switches to measured-vs-software bars once values exist.
- Theoretical occupancy, which needs no counters, is already recorded in
  `results/profiling/phase10_theoretical_occupancy.csv`.

**To unblock (pick one):**

- One-off, as root:
  ```bash
  sudo bash scripts/profile_phase10_ncu.sh
  sudo chown -R "$USER:$USER" results build
  ```
- Persistent (lets normal users read counters):
  ```bash
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
    | sudo tee /etc/modprobe.d/nvidia-profiling.conf
  sudo update-initramfs -u
  sudo reboot
  grep RmProfilingAdminOnly /proc/driver/nvidia/params   # expect 0
  bash scripts/profile_phase10_ncu.sh
  ```

Then regenerate the figure (needs item 4) and update `REPORT.md` with the
comparison.

### 2. `perf` CPU flame graph for the OpenMP path — resolved

Resolved after gap phase F, once `kernel.perf_event_paranoid` was lowered
to 1 by the user. `scripts/profile_phase10_openmp.sh` and
`scripts/profile_optional_flamegraphs.py` now run `perf record -F 99 -g` on a
frame-pointer build (`build-prof/`) and render with the FlameGraph scripts
(`FLAMEGRAPH_DIR`). See `results/profiling/phase10_perf_status.csv`,
`phase11_flamegraph_status.csv` and `perf_flamegraph_summary.csv`.

Remaining limitation: kernel-mode frames show as `[unknown]` because
`kernel.kptr_restrict` hides kernel symbols. This matters mainly on the
CUDA/OpenCL host paths. Optional, if the names are wanted:
```bash
sudo sysctl -w kernel.kptr_restrict=0            # until reboot
FLAMEGRAPH_DIR=/path/to/FlameGraph python3 scripts/profile_optional_flamegraphs.py
```

## Blocked by missing software (no permission change needed by the code)

### 3. Nsight Systems importer (worked around, not repaired)

Timelines **were** collected in gap phase C
(`results/profiling/phase10_nsys_overlap.csv`). The packaged `nsys`
2023.4.4 still cannot find its `QdstrmImporter`:
- `nsys` resolves itself to `/usr/lib/x86_64-linux-gnu/nsight-systems/target-linux-x64`.
- It looks for `../host-linux-x64` from there.
- The package installed that directory as `/usr/lib/nsight-systems/host-linux-x64`.

`scripts/profile_phase10_nsys.sh` therefore runs the importer directly.
Optional permanent repair (not tested here):
```bash
sudo ln -s /usr/lib/nsight-systems/host-linux-x64 \
  /usr/lib/x86_64-linux-gnu/nsight-systems/host-linux-x64
```

### 4. Figure regeneration (matplotlib unavailable)

**Missing:** PNGs in `results/figures/` that reflect data changed since
Phase 11:
- `throughput_bars.png` and `mapping_binning_ablation.png` (simulator table
  rerun in gap phase A).
- `warp_efficiency_vs_strategy.png` (measured mode, after item 1).
- A plot of the hybrid sweep.

The CSVs are current; only the images are stale.

**Why:** this Python 3.14 install has no pip, no `ensurepip`/`venv`
support and no matplotlib. Installing them needs a system package.

**To unblock:**
```bash
sudo apt install python3.14-venv
python3 -m venv .venv && .venv/bin/pip install -r requirements-plotting.txt
for s in scripts/plots/plot_*.py; do .venv/bin/python "$s"; done
```
(or `sudo apt install python3-matplotlib` and run the scripts with
`python3`).

## Not done by decision

### 5. Hybrid CPU+GPU simulator (optional part of gap phase B)

Not implemented. The phase marked it optional ("only if simple"). The hybrid
RTA sweep (`results/phase_hybrid_rta.csv`) showed no gain over GPU-only, for
measured reasons recorded in `PROGRESS.md`, so it gave no motivation.

### 6. Wider simulation coverage (G4, gap phase D)

**Missing:** a Phase 9 rerun with more than 512 simulated sets per cell.
The RTA covers all 16,000,320 sets; the simulation still covers a
stratified, weighted 512-set sample per cell, so the RTA-vs-simulation
comparison is not made on every set.

**Why:** skipped by the user on 2026-12-11 after the cost estimate. That
estimate scales the measured simulation kernel time in
`results/phase9_results.csv` linearly per cell. It is a lower bound,
because host overhead is excluded:
- 10x sample: about 27-28 min of GPU kernel time per model, roughly 1.5 h
  for all three models.
- Every RTA set: about 4.1-4.3 h per model.
- 32-task cells account for about 79% of simulation time.

**To do it later:** set `simulation_sets_per_cell` in `config/phase9.conf`
(e.g. 5120). First copy the current `results/phase9_results.csv` and
`results/phase9_miss_probability_bins.csv` to `*_512.csv`, then rerun
`build/phase9_experiment`.

### 7. Measured execution-time data for the empirical model (G5, gap phase E)

**Missing:** an empirical quantile table built from measured RTOS inference
latencies. `data/latency_samples.csv` is still the synthetic stand-in
(1,025 values evenly spaced from 0.35 to 1.00), and every "empirical" result
uses it.

**Why:** no per-job measurements exist anywhere accessible (checked
2026-12-11):
- The source project, EdgeReflex
  (https://github.com/zoeyeballard/EdgeReflex), timed each inference job on
  a TM4C123G with the DWT cycle counter. Its raw UART captures
  (`real_imu_run*.log`, `wcet_run*.log`) are excluded by its
  `.gitignore`.
- The computer holding them is no longer accessible, and the board is not
  available for a new capture.
- Even those captures would not be enough. With
  `INFERENCE_LOG_EACH_WINDOW 0`, the firmware logs only summary statistics
  plus a 64-bin histogram of 32,768-cycle bins, too coarse to recover the
  shape of a distribution that the EdgeReflex paper reports as spanning a
  few hundred cycles.
- A table interpolated from min/mean/max would look measured while being
  mostly invented, so it was not built.

External context, not produced or verified by this repository: the
EdgeReflex paper draft reports mean 2,030,467 and max 2,030,955 DWT cycles
for 1,862 inference jobs. If representative, measured execution times would
be nearly constant (mean/max of about 0.9998), so an empirical model built
from them would behave almost like the WCET model.

**To do it later:**
1. In EdgeReflex, set `INFERENCE_LOG_EACH_WINDOW 1` in
   `firmware/inference_task.c`.
2. Rebuild and flash, then capture about 30 minutes or more with
   `analysis/capture_uart.py` (about 1 job/s).
3. Extract the `cycles=` values of the `[INFER]` lines, one per line, into
   `data/latency_samples.csv`.
4. Rerun the sampler, I3 and I4 tests and the empirical rows of Phase 9,
   and update `data/README.md`.
