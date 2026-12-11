# Progress

## Phase 0

- Added the C++17/CUDA/OpenMP CMake scaffold and smoke-test targets.
- Environment: NVIDIA GeForce GTX 1650 SUPER, 4096 MiB total GPU memory,
  CUDA 12.4, CMake 4.2.3, AMD Ryzen 5 3600 (6 cores, 12 threads).
- `nsys` and `ncu` are installed. A smoke probe for `nsys` completed; `ncu`
  reported no profiled kernels because the probe application had no CUDA work,
  with no permission error.

Acceptance checks:
- CUDA smoke: PASS (41 + 1 = 42).
- OpenMP smoke: PASS with 4 configured threads.
- CTest: 2/2 tests passed.
- `nsys` completed a CUDA smoke profile without permission errors.
- `ncu` is blocked on GPU performance-counter permission:
  `ERR_NVGPUCTRPERM` for the GTX 1650 SUPER. Scripts will be written in later
  phases; detailed counter collection is deferred until permissions are available.

## Phase 1

- Added task/batch types, task-major and set-major SoA layouts with round-trip
  conversion, a splitmix64-derived counter-based RNG, and UUniFast generation.
- Implemented log-uniform and harmonic-ish periods, implicit and constrained
  deadlines, RM sorting, and actual utilization tracking.
- Added 100k-set checks at utilization targets 0.50, 0.80, and 0.95.

Acceptance checks:
- 5/5 CTest targets pass.
- RNG deterministic stream: PASS, mean 0.499646.
- Layout round trips: PASS.
- Mean actual utilization: 0.500006 at target 0.50; 0.800004 at 0.80;
  0.950002 at 0.95.
- Identical 20k-set batches across 1-thread and 4-thread runs: PASS.

## Phase 2

- Implemented the serial integer fixed-point RTA in `src/cpu/rta.cpp`.
- Added set-level schedulability, first-failing-task, total iterations, and
  per-task response-time/iteration results for `--full` output.
- Added hand-vector tests and a 1-million-set Liu-Layland cross-check.
- A hand-vector derivation was corrected by direct application of the formula:
  `(1,4),(2,6),(3,13)` is `[1,3,10]`; `(2,5),(4,7)` fails task 1 with
  response 8; `(1,2),(1,4),(2,8)` is `[1,2,8]`.

Acceptance checks:
- 6/6 CTest targets pass.
- The hand vectors, single-task case, harmonic exactly-utilized set, and
  slightly-above-one-utilization set pass.
- Liu-Layland cross-check: PASS on 1,000,000 generated implicit-deadline sets
  (250,000 each for 4, 8, 16, and 32 tasks at U=0.50).
- `rta_cpu --full` produced per-set and per-task results successfully.

## Phase 3

- Added OpenMP set-parallel RTA with static and dynamic schedules.
- Added a benchmark harness producing `results/rta_bench.csv` and separate
  generation timing in `results/rta_generation.csv`.
- Benchmark case: 100,000 sets, 16 tasks, target utilization 0.80.
- Static scheduling was faster overall at the best 12-thread result:
  2,086,792 sets/s; dynamic scheduling reached 2,032,956 sets/s at 12 threads.
- The median generation time was 36.062915 ms. Each timing result is the
  median of five runs after warm-up, and only RTA analysis is timed.

Acceptance checks:
- 7/7 CTest targets pass.
- OpenMP RTA matches serial exactly for 100,000 sets with static/dynamic
  schedules at 1 and 4 threads.
- Scaling rows were recorded for 1, 2, 4, 8, and 12 threads.

## Phase 4

- Implemented the CUDA thread-per-set RTA kernel over the task-major SoA.
- Added pinned host registration for transfer buffers, `cudaEvent` timing for
  H2D, kernel, and D2H, and `--full` per-task response/iteration output.
- Tuned block size 32, 64, 128, 256, and 512. Block 32 was fastest for kernel
  throughput on this GTX 1650 SUPER.
- Generated `results/rta_cuda_block_sweep.csv` and
  `results/rta_cuda_bench.csv`.
- GPU kernel-only throughput was 37.9 million sets/s in the benchmark;
  end-to-end full-output throughput was 13.1 million sets/s. H2D and especially
  the full per-task D2H transfer reduce end-to-end throughput.

Acceptance checks:
- CUDA RTA exactly matched CPU RTA for 1,200,000 sets across utilizations
  0.50, 0.60, 0.70, 0.80, 0.90, and 1.00 with 32 tasks.
- Full mode matched schedulability, first-failing task, iteration counts,
  per-task response times, and per-task iteration counts.
- `rta_cuda_test` passes.

## Phase 5

- Implemented a warp-per-set CUDA RTA kernel for set-major SoA layouts.
- Added proxy binning by task count/utilization bucket and CPU-oracle binning
  by true fixed-point iteration count.
- Added two-stream asynchronous transfer/kernel chunks and unpermuted set
  results back to original set IDs.
- Generated `results/rta_phase5_bench.csv` for thread-per-set and warp variants,
  at 4/8/16 tasks and utilizations 0.50/0.80/1.00, with and without streams.

Acceptance checks:
- 9/9 CTest targets pass.
- Phase 5 matched CPU exactly across 54 variant/cell combinations, including
  schedulability, first-failing task, total iterations, per-task response times,
  and per-task iteration counts.

## Phase 6 — paused unresolved

- Implemented the CPU event-driven simulator, quantile tables, WCET/stochastic
  modes, and hand/tie-breaking tests.
- Added a 1025-line synthetic empirical stand-in in `data/latency_samples.csv`
  and documented it in `data/README.md`.
- A concrete U=1.0 I2 discrepancy was found:
  set 11 task 13 misses under abort-at-deadline, while RTA-failing task 14
  completes at tick 63502 against deadline 69648 under the same WCET horizon.
- Task 14 RTA reports R=73301 and D=69648, but the simulator reports no miss
  in the 855970-tick horizon. This appears to expose a model inconsistency
  between non-aborting RTA busy-period analysis and abort-at-deadline
  scheduling, not an isolated tie-breaking case.
- Root-cause debugging is paused to avoid weakening or special-casing I2.

## Phase 6 — model inconsistency resolved

- Confirmed the discrepancy is a specification conflict with abort-at-deadline:
  RTA can remain pessimistic after a higher-priority job misses and is aborted.
- Revised I2 to the user-selected interpretation: passing tasks first jobs
  match RTA response times exactly; RTA-unschedulable sets must show at least
  one deadline miss in the WCET horizon.
- Kept abort-at-deadline behavior unchanged, as required.
- Added the empirical CSV path fix for CTest's build-directory working directory.
- Resolved I2 as selected: passing task first jobs match RTA response; RTA-
  unschedulable sets require at least one WCET deadline miss in the horizon.

Acceptance checks:
- Hand tie-breaking tests: PASS.
- Revised I2 across approximately 200,000 generated sets: PASS.
- I3 across 20,000 sets at each of 0.50/0.80/1.00 utilizations and uniform,
  lognormal, and empirical tables: PASS.
- Empirical CSV quantile and endpoint checks: PASS.
- 12-thread OpenMP acceptance run: PASS in 524.57 seconds.

## Phase 7

- Added OpenMP set-parallel simulation and CUDA thread-per-trial and
  warp-per-set mappings.
- CUDA records per-trial event counts and reduces jobs, misses, miss-trial
  counts, and maximum events on-device with a per-set reduction kernel.
- Added binning by the precomputed `sum_i ceil(H/T_i)` event estimate and
  unpermutes simulation output to original set IDs.
- Fixed warp-per-set lane striding so 64 trials are all simulated (each lane
  handles trial IDs `lane + k*32`).
- Generated `results/sim_phase7_bench.csv` and
  `results/sim_phase7_event_histogram.csv`.
- On 100,000 sets × 64 trials × 16 tasks at U=0.80, CUDA warp-per-set
  end-to-end throughput measured 2,457 sets/s without binning and 2,237
  sets/s with event-estimate binning. The proxy binning overhead outweighed
  any gain in this measured workload.
- The OpenMP 12-thread reference measured 235 sets/s. These timings include
  simulation of all trials and are specific to this machine/configuration.

Acceptance checks:
- Phase 7 matched CPU simulation and repeated-seed outputs for 100,000 sets,
  at U=0.50/0.80/1.00, across uniform/lognormal/empirical models and both CUDA
  mappings; all per-set outputs matched.
- GPU I3 assertion passed for all RTA-schedulable sets in those cases.
- A focused test verified 64-trial warp lane striding and the device reduction
  against CPU results on 1,000 sets.
- `ptxas` reports 43 registers (thread-per-trial) and 45 registers
  (warp-per-set), 512-byte stack frames, and zero spill stores/loads.
  (Superseded: the current build reports 51 registers for both kernels,
  still with zero spills. See gap phase A and
  `results/profiling/phase10_theoretical_occupancy.csv`.)
- The dedicated final 100k CUDA test passed after the reduction/lane-stride
  fix in 864.76 seconds. The 9 non-simulator CTest targets and the focused
  64-trial parity check also passed.

## Phase 8 — correctness gate

- Produced `results/correctness_report.md` and the test-generated
  `results/correctness_evidence.csv`.
- RTA CPU Liu–Layland and CUDA full-mode checks passed on 1,000,000 and
  1,200,000 set checks respectively; Phase 5 variants passed 1,080,000
  set/config checks.
- Revised I2 passed its WCET checks on 200,001 sets. CPU I3 passed 180,000
  set/model/config checks with 64 trials; GPU I3/I4 passed 1,800,000
  set/mapping/model/config checks with 4 trials.
- I5 passed for the exposed execution controls: 1/4 OpenMP thread counts;
  5 CUDA RTA block sizes; Phase 5 streams on/off across all tested variants;
  simulator CUDA mappings and 3 block sizes.
- The simulator exposes no configurable chunk size; this limitation is
  documented in the report. The approved revised I2 interpretation is
  explicitly recorded.
- Gate cleared by the user; Phase 9 is authorized.

## Phase 9 — large-scale experiments

- Added the configurable Phase 9 experiment runner and CMake target. The
  sweep configuration, output volume, calibration figures, and runtime
  projection are recorded in `config/phase9.conf`,
  `results/phase9_plan.csv`, and `results/experiment_sizes.md`.
- The full sweep completed with 1,008 result rows and 5,040 response-ratio-bin
  rows. It analyzed 16,000,320 task sets total: 1,000,020 per task-count /
  period-mode / deadline-mode combination across the utilization range.
- Each result cell sampled 512 sets for 64 trials each; 516,096 sampled
  set-model cases and 33,030,144 simulation trials were processed. All
  on-the-fly I3 assertions passed. Every populated ratio bin was sampled and
  has a valid reported interval. Fixed-seed reduced runs reproduced all
  non-timing estimates exactly.
- Average per-cell metrics (descriptive means over 336 cells per model):
  uniform had 0.948887 simulation miss-free fraction and 0.000507 pooled
  job-miss probability; lognormal had 0.998741 and 0.000000; the empirical
  stand-in had 0.960158 and 0.000308, respectively. These are averages over
  experiment cells, not pooled population estimates. The empirical model is
  synthetic, as documented in `data/README.md`.
- Confidence intervals for stratified simulation estimates use
  weight-derived effective sample sizes with Wilson bounds; this approximation
  is documented in `results/experiment_sizes.md`. The largest observed
  response-bin miss probability was 0.028657.
- Phase 9 is complete.

## Phase 10 — performance study and profiling

- Added reproducible throughput, mapping/binning ablation, divergence-analysis,
  and profiler scripts. Simulator CUDA binning now applies consistently to
  thread-per-trial and warp-per-set mappings; outputs retain original set order
  while exposing the launch order used to calculate lane-work divergence.
- RTA throughput covers 1,000 through 10,000,000 identical task sets for
  serial, OpenMP, and CUDA, with matching checksums. At 10M sets, compute-only
  rates were 355,788 serial, 1,745,943 OpenMP, and 26,558,931 CUDA sets/s.
  End-to-end rates were 327,388, 1,224,621, and 1,768,002 sets/s,
  respectively. CUDA's kernel advantage is substantially reduced by transfer
  and API overhead.
  - **Superseded:** the figures above came from a run that Optional A
    replaced when it reran the sweep with the OpenCL backend added. Final
    values in `results/phase10_rta_throughput.csv` (10M sets):
    - Compute-only: 355,655 serial, 1,357,208 OpenMP, 25,648,431 CUDA,
      18,452,205 OpenCL sets/s.
    - End-to-end: 320,697, 958,495, 1,173,770 and 1,586,993 sets/s.
    - Checksums matched across all four backends. REPORT.md uses these.
- The RTA mapping/stream/binning ablation contains 96 rows; all report exact
  parity. Simulator throughput uses 10,000 sets × 64 trials × 16 tasks and
  contains serial, OpenMP, both CUDA mappings, proxy/oracle binning on both
  mappings, and Philox. Counter-based results match CPU/OpenMP per set and
  across all CUDA variants. Serial took 344.37 s, OpenMP 42.90 s, and the
  unbinned CUDA mappings 8.29 s (thread-per-trial) and 8.22 s (warp-per-set).
  - **Superseded:** gap phase A reran this table with the CUB reduction.
    API wall times in `results/phase10_sim_throughput.csv`: serial
    342.15 s, OpenMP 42.37 s, CUDA thread-per-trial 8.34 s, warp-per-set
    8.27 s (unbinned, CUB).
    - The earlier table is kept at
      `results/superseded/phase10_sim_throughput_pre_phaseA.csv`.
    - Job/miss totals and the divergence and RNG-equivalence CSVs are
      unchanged.
  Proxy binning increased GPU compute time; oracle binning also adds CPU-side
  sorting/preparation to API wall time and is not a GPU-only result.
- Counter-based simulation recorded 120 misses in 1,700,299,584 jobs. The
  paired-set Philox comparison's 90% confidence interval for the mean
  miss-rate difference was [-3e-8, 1e-8], within the configured ±1e-7
  equivalence margin.
- The software event/iteration work proxy estimates about 0.094% wasted lanes
  for thread-per-trial simulation and 0.070% for warp-per-set on this workload.
  These estimates are not instruction-level warp efficiency. No direct
  comparison is possible because Nsight Compute counters are blocked.
- Nsight Compute workloads ran, but metric collection failed with
  `ERR_NVGPUCTRPERM`; statuses and unavailable metrics are recorded in
  `results/profiling/phase10_ncu_status.csv` and
  `results/profiling/phase10_ncu_metrics.csv`. Nsight Systems generated
  `.qdstrm` traces, but could not import them because its importer binary or
  dependencies are unavailable; no `.nsys-rep` or stats CSVs were produced.
  `perf record` was blocked by `perf_event_paranoid=4` (exit 255), so no CPU
  flame graph was generated. No system profiling permissions were changed.
- Retry commands after resolving the host blockers:
  `bash scripts/profile_phase10_ncu.sh`,
  `bash scripts/profile_phase10_nsys.sh`, and
  `bash scripts/profile_phase10_openmp.sh`. The Nsight Systems installation
  needs its importer/dependencies repaired; the NCU run needs GPU performance
  counter access; and the perf run needs authorized CPU performance-monitoring
  access (and the FlameGraph scripts to render an SVG).

Acceptance checks:
- Full CMake build: PASS; `bash -n scripts/*.sh`: PASS.
- CUDA simulator lane-stride and I5 tests: PASS.
- A reduced simulator smoke run and the full 10k-set run passed per-set
  counter-based parity for all six mapping/binning combinations.
- All Phase 10 output tables are present under `results/`. Profiling blockers
  are explicitly recorded; instruction-level profiling could not be completed.
- Phase 10 is complete.

## Phase 11 — figures and report

- Added three matplotlib scripts under `scripts/plots/` to generate the
  required Phase 9 outcome/gap/response-ratio plots, Phase 10 throughput and
  mapping/binning ablation plots, and GPU strategy/event-count plots. The
  scripts read their inputs only from `results/` and write PNGs to
  `results/figures/`. Added `requirements-plotting.txt`.
- Added `REPORT.md` with problem, method, I1-I5 correctness evidence, results,
  GPU-strategy analysis, limitations, unsupported conclusions, CSV citations,
  figure references, and a six-minute demo outline.
- Fixed the Phase 10 divergence summarizer's simulator application label so
  blocked Nsight Compute status is reported as blocked instead of not-run.
- Figures include explicit aggregation notes. Outcome curves show equal-cell
  means with cell min/max ranges; response-ratio estimates and hardware
  profiling limitations are called out rather than presented as population
  or instruction-level measurements.

Acceptance checks:
- All seven PNG figures generated and visually inspected.
- Plot scripts compile and run with matplotlib 3.11.2 in an isolated Python
  environment; CSV schemas and expected row counts were checked.
- Phase 11 is complete. Optional A (OpenCL RTA) and Optional B (static
  OpenGL heatmaps) have since been completed and validated.

## Optional A — OpenCL RTA

- Added a reusable OpenCL thread-per-set RTA session with the existing
  task-major SoA layout, checked arithmetic overflow, complete per-task
  outputs for parity tests, and H2D/kernel/D2H timing.
- Added I1 CPU parity on 12,000 generated sets across 4/8/16/32 tasks and
  utilization 0.5/0.8/1.0, plus empty-set and overflow cases. Recorded the
  result in `results/correctness_evidence.csv`.
- Added OpenCL rows to the same-input Phase 10 throughput sweep. The kernel
  program and device buffers are reused across chunks and initialized once
  per benchmark size. All four implementations have matching checksums at
  each of the five set counts through 10 million.
- Regenerated `results/phase10_rta_throughput.csv` and the throughput plot.

## Optional B — OpenGL heatmaps and CPU call-tree flame graphs

- Added a static GLX/OpenGL renderer for RTA schedulable fraction, simulation
  miss-free fraction, and pooled job-miss probability from Phase 9 CSV rows.
  It exports model-selectable 1800x900 PNGs for uniform, lognormal, and
  empirical execution-time models; each heatmap cell averages four
  period/deadline configurations.
- Added `scripts/profile_optional_flamegraphs.py` and
  `scripts/render_gprofng_flamegraph.py`. Clock-sampled CPU call-tree
  flame-graph SVGs and source reports are generated for serial, OpenMP,
  CUDA host-side, and OpenCL host-side RTA. The graphs explicitly disclaim
  GPU kernel visibility and raw stack-sample fidelity; gprofng warned that
  its interval timer changed, so the diagrams are illustrative only.
- Updated `REPORT.md`, `README.md`, and the Phase 10 throughput plot with
  the optional implementation and visualization results.

Acceptance checks:
- OpenCL exact CPU parity and arithmetic edge cases: PASS.
- Reduced four-backend throughput checksum smoke test: PASS.
- Full five-size, four-backend throughput sweep: PASS with matching checksums.
- All three static OpenGL heatmaps rendered and visually inspected.
- Four gprofng CPU call-tree SVGs and text reports generated; sampling
  limitations are documented.
- The full CTest run passed its first 11 tests, then was stopped while the
  existing `sim_cuda_test` remained GPU-bound for over eight minutes.
  `sim_cuda_lane_stride`, `sim_cuda_i5`, and `rta_opencl_test` all passed in
  a separate focused run.

## Gap phase A — CUB reductions (G3)

- Moved the per-set trial reduction into `src/cuda/trial_reduction.{hpp,cu}`.
  New default: one `cub::DeviceSegmentedReduce::Reduce` call over a
  transform iterator that loads each trial as a {jobs, misses, miss-trial,
  events} aggregate (sum/sum/sum/max). Each set's 64- (or 4-) trial segment
  is read once and scattered into the same four output arrays the old
  kernel writes. The original `reduce_trials_kernel` is kept unchanged
  behind `SimulatorCudaReduction::CustomKernel`. CUB temp storage is
  allocated outside the timed region; `SimulatorCudaOutput::reduce_ms`
  times the reduction alone.
- `phase10_sim_bench` now writes `reduction` and `reduce_ms` columns and
  adds one custom-kernel row per mapping (unbinned), each checked per set
  against OpenMP. Added `bench/phase10_sim_reduction_bench.cu`, which
  repeats each reduction 25 times on identical seeded device buffers and
  checks host-reference parity
  (`results/phase10_sim_reduction_bench.csv`).
- Measured (reduction only, median of 25):
  - 64 trials/set: CUB was faster. 10k sets 0.133 vs 0.222 ms; 100k
    1.30 vs 3.32 ms; 1M 12.94 vs 34.14 ms (CUB vs custom).
  - 4 trials/set: CUB was much slower. 10k 0.166 vs 0.006 ms; 100k
    1.62 vs 0.041 ms; 1M 12.67 vs 0.375 ms.
  - Inferred reason, not profiled (counters still blocked): CUB 2.5
    segmented reduce launches one thread block per segment, so its cost
    tracks the segment count and is nearly flat in segment length. The
    custom kernel uses one thread per set with strided, uncoalesced loads,
    so its cost grows with trials per set.
  - In the 10k x 64 full simulator run, the reduction was 0.132 ms (CUB)
    vs 0.222-0.223 ms (custom), within an ~8.3 s kernel time. End-to-end
    differences between those rows are dominated by simulation-run noise,
    not the reduction.
- CUB stays the default because Phase 9 and Phase 10 use 64 trials; the
  4-trial correctness tests pay a negligible absolute cost.
- Reran `phase10_sim_bench` (pre-Phase-A copies are in
  `results/superseded/*_pre_phaseA.csv`). New timings differ slightly from
  the earlier run, e.g. warp-per-set unbinned 8.27 s vs 8.22 s and serial
  342.1 s vs 344.4 s. Job/miss totals, `phase10_sim_warp_divergence.csv`,
  `phase10_rng_equivalence.csv` and `phase10_warp_efficiency_comparison.csv`
  are byte-identical to before. REPORT.md simulator numbers are reconciled
  in Phase F.
- `ptxas` now reports 51 registers for both simulation kernels, 512-byte
  stack, zero spills. The Phase 7 entry's 43/45 predates the Phase 10
  Philox path; Phase A did not modify the simulation kernels.

Acceptance checks:
- I4/I3 `sim_cuda_test`: PASS on 100,000 sets x U 0.50/0.80/1.00 x
  uniform/lognormal/empirical x both mappings, each with CUB (run twice for
  repeatability) and the custom kernel, 4 trials (19 min 11 s).
- Lane-stride (64 trials, warp/thread/binned): PASS with both reductions.
- I5 (CPU 1/4 threads; CUDA mappings x block 128/256/512 x both
  reductions): PASS.
- Microbenchmark parity vs host reference: PASS at all 12 size/reduction
  points. `phase10_sim_bench` per-set parity: PASS for all 8 counter-based
  CUDA rows.
- CTest except the long `sim_cuda_test`: 14/14 PASS.
- Not done: `throughput_bars.png` and `mapping_binning_ablation.png` were
  not regenerated. matplotlib is unavailable in this shell (no pip/venv;
  needs `python3-venv` or an existing matplotlib environment). The plot
  scripts now exclude custom-kernel rows, so they will reproduce the
  CUB-default bars when run.

## Gap phase B — hybrid CPU+GPU RTA (G2)

- `src/cuda/rta_gpu_session.{hpp,cu}`: reusable thread-per-set CUDA RTA
  pipeline.
  - Pinned `cudaMallocHost` staging and device buffers are allocated once.
  - Each range is split into sub-chunks (default 4) issued round-robin on
    non-blocking streams (default 2), so host packing of sub-chunk k+1
    overlaps H2D/kernel/D2H of sub-chunk k.
  - Only the used task rows are transferred.
  - It launches the unchanged Phase 4 kernel through a new
    `launch_rta_thread_per_set` (`src/cuda/rta_cuda_launch.hpp`).
- `src/hybrid/rta_hybrid.{hpp,cpp}`: `HybridRtaSession::run(batch,
  cpu_fraction, out)`.
  - The first `N - round(f*N)` sets go to the CUDA session on a driver
    `std::thread`; the rest go to an OpenMP static loop at the same time.
  - Both write to the same flat result arrays at the original indices, so
    the merge is in original order by construction.
  - The CPU share mirrors `rta_set` via `rta_task`, without per-set heap
    objects.
- `bench/phase_hybrid_rta_bench.cpp` (`--cpu-fractions`, `--cpu-threads`,
  `--streams`, `--subchunks`, `--repeats`, `--append`) uses Phase 10's
  generation, 50k chunking and checksum chain. Each chunk is generated once
  and every fraction/repeat runs on it, with fraction order rotated per
  chunk.
  - Reported rows are the median-wall repeat (5 repeats).
  - CUDA context creation is excluded from `setup_ms`.
  - `wall_ms`/`sets_per_sec` exclude generation;
    `end_to_end_sets_per_sec` includes generation and setup, as in
    Phase 10.
- Sweep in `results/phase_hybrid_rta.csv`: 88 rows.
  - f = 0.0..1.0 step 0.1; 100k and 10M sets; 16 tasks, U=0.8.
  - CPU threads 12 and 11.
  - `OMP_WAIT_POLICY` default (libgomp spin) and `passive`.
- Results at 10M sets (wall excludes generation):
  - **Best fraction was 0.0 (GPU-only) in all four thread/policy
    configurations.** Hybrid did not beat GPU-only.
  - GPU-only walls: 962 ms (default policy, 12 thr), 828 ms (default,
    11 thr), 642 ms (passive, 12 or 11 thr; 15.6M sets/s).
  - f=0.1 walls: 1206, 859, 801 and 763 ms respectively.
  - CPU-only (f=1): 4586-4960 ms.
  - At 100k, f=0.1 beat f=0 only in the default-policy 12-thread case
    (10.4 vs 11.8 ms). That is a millisecond-scale, 2-chunk run affected
    by the spin-wait effect below. Every other 100k configuration was
    best at f=0.
- Measured reasons:
  - The GPU path is host-bound. At f=0 (passive, 12 thr) the driver thread
    took 626 ms. The device event sum (h2d+kernel+d2h) was 509 ms, and the
    streams overlap, so device time is not the limit.
  - Running OpenMP threads at the same time slows that host work. GPU-path
    cost rose from 62.6 ns/set at f=0 to 86.7 ns/set at f=0.1, and
    75-160 ns/set at higher f. The CPU share's cost per set also rose
    (606 ns at f=0.1 vs 458 ns at f=1).
  - The per-50k-chunk join makes each chunk wait for the slower side.
  - Arithmetic from the f=0 and f=1 rates gives at most ~14% gain at
    f≈0.12 with zero interference. The measured interference exceeded
    that.
  - Default-policy libgomp workers spin after a parallel region and slow
    the driver thread even at f=0. That explains the 962 ms vs 642 ms gap,
    verified with `OMP_WAIT_POLICY=passive`.
- Versus Phase 10 at 10M (end-to-end incl. generation): the new GPU-only
  session reached 3.40-3.85M sets/s, against 1.17M for the Phase 10 CUDA
  path and 0.96M for Phase 10 OpenMP. The gain comes from allocation reuse,
  pinned staging, streams and compact output, not from hybrid splitting.
  Generation (about 2.05 s for 10M) is now the largest end-to-end
  component.
- Optional simulator hybrid: not done. The phase made it optional and the
  RTA result does not motivate it.

Acceptance checks:
- I1 (`rta_hybrid_test`): full-mode exact parity with serial CPU
  (schedulable, first failing task, total iterations, per-task R and
  iterations).
  - Fractions 0.0..1.0 step 0.1 plus 0.37.
  - 50k sets x tasks 16/32 x U 0.5/0.8/1.0: 3.6M set checks.
  - Also 1-, 2- and 3-set batches.
- I5 (`rta_hybrid_i5`): identical full outputs for OpenMP 1 vs 12 threads
  x stream/sub-chunk shapes 1/1, 2/4, 3/7 x 12 fractions (20k sets,
  U=0.9), all equal to the CPU reference.
- Checksums: every row equals the Phase 10 checksum for the same size
  (10M: 3576491365359572684; 100k: 2100820051859349802).
- CTest: 15/15 passed, excluding `sim_test`/`sim_cuda_test` (simulator
  not touched in this phase).

## Gap phase C — profiling (G1)

Counter access check (2026-12-11): still blocked.
- `/proc/driver/nvidia/params` shows `RmProfilingAdminOnly: 1`.
- `ncu` fails with `ERR_NVGPUCTRPERM`, even for launch-statistics metrics.
- `perf_event_paranoid` is 4.
- No driver, permission or sysctl setting was changed. The exact unblock
  steps are in `OUTSTANDING.md`.

Done without counters:
- **Nsight Systems repaired by workaround.**
  - Cause: the packaged `nsys` resolves to
    `/usr/lib/x86_64-linux-gnu/nsight-systems/target-linux-x64` and looks
    for `../host-linux-x64` there, but the importer is installed under
    `/usr/lib/nsight-systems/host-linux-x64`. Confirmed with strace.
  - `scripts/profile_phase10_nsys.sh` now runs `QdstrmImporter` directly
    when `nsys` leaves only a `.qdstrm`. All three traces imported (status
    `imported-direct-importer`).
- **Hybrid NVTX ranges.** Added `hybrid_run f=…`, `cpu_share`,
  `gpu_share`, `pack_subchunk` and `sync_unpack`.
- **New overlap summary.** `scripts/summarize_nsys_overlap.py` writes
  `results/profiling/phase10_nsys_overlap.csv` (interval unions, no double
  counting). 1M-set hybrid trace, passive wait policy, 12 threads:
  - Streamed GPU-only (f=0): window 84.9 ms; GPU busy 49.4 ms (58%);
    kernel 32.7 ms; H2D 15.6 ms.
    - Copy/kernel overlap on the device was only 0.6% of copy time. This
      GPU has 3 async copy engines, so that is not a hardware limit.
    - Host packing took 51.8 ms; 32.6 ms of it overlapped device work.
    - The device waits on host packing. This confirms the Phase B finding
      that the streamed path is host-bound.
  - Hybrid f=0.1: the CPU share ran 78.8 ms, of which 75.6 ms overlapped
    the GPU share (true concurrency). Packing time rose to 62.1 ms for 10%
    fewer GPU sets, and GPU busy fell to 46%. This is the measured
    contention behind the Phase B result.
  - Phase 10 traces: mapping bench GPU busy 6.5% of the window, zero
    copy/kernel overlap at 2,000 sets per cell; simulator bench GPU busy
    31.7% (its window includes the CPU reference runs).
- **Theoretical occupancy (no counters needed).**
  `bench/phase10_kernel_occupancy.cpp` writes
  `results/profiling/phase10_theoretical_occupancy.csv` from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and
  `cudaFuncGetAttributes`, for every kernel at its launch block size plus a
  32-1024 sweep.
  - All five kernels reach 100% theoretical occupancy at their launch block
    size: RTA thread-per-set (48 regs, block 128), RTA warp-per-set
    (42 regs, 256), both simulator kernels (51 regs, 256), custom
    reduction (35 regs, 256).
  - Both simulator kernels use 512 bytes of local memory per thread.
    Achieved occupancy and local traffic still need ncu.

Ready for when counters are available:
- `scripts/profile_phase10_ncu.sh` runs one ncu pass per variant: 7 RTA
  (thread-per-set; warp-per-set x none/proxy/oracle x streams off/on) and
  6 simulator (thread/warp x none/event-estimate/oracle).
  - The benches push NVTX labels around each variant; ncu selects them with
    `--nvtx-include "<label>]"`.
  - An `nsys` `nvtx_kern_sum` check confirmed each label encloses the
    intended kernel (12 RTA launches per variant, 24 with streams on; 1 per
    simulator variant).
  - Metric names now use valid suffixes (`.ratio`, `.pct`, `.sum`).
  - The RTA ncu runs use the published 100k-set size. Simulator runs use
    1,000 x 64 trials x 16 tasks, an exact prefix of the 10k population
    (per-set seeding).
- `summarize_phase10_ncu.py` emits per-variant, per-kernel, per-launch
  rows, or blocked rows when unavailable.
- `summarize_phase10_divergence.py` matches ncu values by variant (RTA by
  cell via launch order). It adds `ncu_run_software_active_lanes_avg`: the
  software proxy recomputed on the exact data ncu profiled.
- `plot_gpu_strategy.py` plots measured vs software active lanes once
  `ncu_value` is filled.

Not done (see `OUTSTANDING.md`):
- ncu metrics (occupancy achieved, warp/branch efficiency, DRAM/L2, local
  traffic), the measured warp-efficiency figure, and the software-vs-measured
  comparison text.
- `perf` flame graph.
- Old ncu outputs from the previous script layout were moved to
  `results/superseded/profiling_pre_phaseC/`.

Acceptance checks:
- The ncu script ran end to end, recording `ERR_NVGPUCTRPERM` for all 13
  variants, 130 blocked metric rows, and a regenerated comparison CSV.
- The nsys script imported all three traces; the overlap CSV was written.
- The hybrid profiled run's checksums matched Phase 10 at 1M sets.
- `rta_hybrid_i5` passed after adding NVTX.
- CTest except the long simulator tests: 15/15 passed.

## Gap phase D — wider simulation coverage (G4): skipped

- Cost estimate: measured per-cell simulation kernel time in
  `results/phase9_results.csv`, scaled linearly per cell; a lower bound.
  - At 512 sets/cell the measured kernel totals were 166.5 s (uniform),
    159.3 s (lognormal) and 166.6 s (empirical).
  - 10x sample: about 26.5-27.8 min per model.
  - Every RTA set: about 4.1-4.3 h per model.
  - 32-task cells account for about 79% of simulation time.
- The user chose to skip the rerun. Phase 9 results are unchanged (512
  sets/cell). Recorded in `OUTSTANDING.md` with the steps to run it later.

## Gap phase E — measured latency data (G5): skipped

- `data/` contains only the synthetic stand-in; no measured file was
  supplied.
- The user pointed to the source project, EdgeReflex. It was cloned into
  a scratch directory and read only, nothing built or run.
  - Its per-job timing captures were never committed (`.gitignore`), and
    the machine holding them is no longer accessible.
  - Its firmware logs only summary statistics and a histogram too coarse
    for a quantile table (per-job printing disabled).
  - No board is available for a new capture.
- The synthetic stand-in and its disclaimer remain. `data/README.md` now
  points to `OUTSTANDING.md` item 7, which documents the reason and the
  exact capture steps.
- No tests or results changed in this phase.

## Gap phase F — documentation

- **REPORT.md** additions:
  - Method note on the gap phases.
  - I1/I4/I5 rows now include the hybrid and reduction evidence.
  - Phase 10 simulator numbers updated to the gap-phase-A rerun; earlier
    values marked superseded.
  - Stale-figure notes on `throughput_bars.png` and
    `mapping_binning_ablation.png`. Measured difference from the current
    CSV: at most 1.23% (OpenMP), CUDA rows within 0.81%.
  - New subsections for CUB, the hybrid sweep and Nsight Systems/occupancy.
  - Limitations revised: Nsight Systems is now available; ncu and perf are
    still blocked; D and E were skipped; the hybrid simulator was not built.
  - A proposal-requirement status table.
- **PROGRESS.md:** Phase 10 RTA rates (26.5M CUDA etc.), Phase 10 simulator
  timings and Phase 7 register counts are labelled superseded, with the
  final CSV values.
- **README.md:** new components, benchmark/profiling commands, link to
  `OUTSTANDING.md`.
- **OUTSTANDING.md:** created during gap phases C-E; lists 7 items with
  reasons and unblock steps.
- **Figures:** none regenerated (matplotlib unavailable; `OUTSTANDING.md`
  item 4).
- CSVs created or changed during gap phases A-F:
  - Changed: `results/phase10_sim_throughput.csv`,
    `results/correctness_evidence.csv` (6 rows added).
  - Changed schema: `results/phase10_warp_efficiency_comparison.csv` (new
    columns and metric suffix; software values unchanged),
    `results/profiling/phase10_ncu_metrics.csv`,
    `results/profiling/phase10_ncu_status.csv` (now per variant).
  - Rewritten, unchanged content: `results/phase10_sim_warp_divergence.csv`,
    `results/phase10_rng_equivalence.csv`.
  - New: `results/phase10_sim_reduction_bench.csv`,
    `results/phase_hybrid_rta.csv`,
    `results/profiling/phase10_nsys_overlap.csv`,
    `results/profiling/phase10_theoretical_occupancy.csv`,
    `results/profiling/phase_hybrid_nsys_bench.csv`.
  - Rewritten: `results/profiling/phase10_nsys_status.csv`,
    `results/profiling/phase10_perf_status.csv`.
  - New nsys stats CSVs: `results/profiling/phase10_{rta,sim,hybrid}_nsys_*.csv`.
  - Regenerated by the profiling scripts:
    `results/profiling/phase10_{rta,sim}_profile*.csv`.
  - New: `results/profiling/ncu/`.
  - Superseded copies: `results/superseded/`.

Acceptance checks:
- Every relative link in REPORT.md, README.md, OUTSTANDING.md and
  data/README.md resolves.
- All Python scripts compile.
- CTest except the long simulator tests: 15/15 passed. No code changed in
  this phase. The full `sim_cuda_test` last passed in gap phase A.

## After gap phase F — perf CPU flame graphs (OUTSTANDING item 2)

The user lowered `kernel.perf_event_paranoid` to 1 and pointed to the
FlameGraph scripts (`/home/zballard/par-raytrace/FlameGraph`). No system
setting was changed by the project.

- `perf record -g` on the `-O3` build gave mostly `[unknown]` stacks, so the
  profiling scripts now build a separate frame-pointer tree, `build-prof/`
  (`-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer`). The benchmark
  build in `build/` is unchanged.
- `scripts/profile_optional_flamegraphs.py` was rewritten from gprofng to
  `perf record -F 99 -g` → `perf script` → `stackcollapse-perf.pl` →
  `flamegraph.pl` for serial, OpenMP, CUDA-host and OpenCL-host RTA.
- `scripts/profile_phase10_openmp.sh` uses the same pipeline. It previously
  used `--call-graph dwarf` and had no tool discovery.
- Both scripts find the FlameGraph tools via `FLAMEGRAPH_DIR` or `PATH`.
- New `scripts/summarize_perf_folded.py` writes
  `results/profiling/perf_flamegraph_summary.csv` (unwound-to-main share,
  `[unknown]` share, top leaf frames, nearest named callers of `[unknown]`
  leaves).
- Old gprofng SVGs, call-tree text files and `render_gprofng_flamegraph.py`
  moved to `results/superseded/profiling_gprofng/`. The blocked
  `phase10_perf_status.csv` and its log moved to
  `results/superseded/profiling_perf_blocked/`.
- REPORT.md flame-graph section, limitations, talk outline and requirement
  table updated ("CPU flame graph (perf)" → Done). README.md and
  OUTSTANDING.md (item 2 resolved) updated.

Results:
- New: `results/profiling/phase1{0,1}_*_perf.folded`,
  `phase10_openmp_flamegraph.svg`, `perf_flamegraph_summary.csv`.
- Regenerated: the four `phase11_*_flamegraph.svg`,
  `phase11_flamegraph_status.csv`, `phase10_perf_status.csv`,
  `phase10_openmp_profile.csv` (from the frame-pointer build under perf, so
  it is not a benchmark number).

Acceptance checks:
- All five perf runs exit 0. Sample counts: serial 610, OpenMP 6967,
  CUDA 400, OpenCL 496, Phase 10 OpenMP 2960.
- All five SVGs parse as XML and carry their titles.
- Stack quality: serial 100% of samples unwind to `main`, 3.4% `[unknown]`;
  OpenMP 0.5% `[unknown]` (worker stacks start at `start_thread`); CUDA and
  OpenCL host 71.2% / 64.4% `[unknown]`.
- Those `[unknown]` frames are mostly kernel addresses (`ffff…` in a
  `perf script` spot check). They are hidden by `kptr_restrict`, which was
  left unchanged.
- CTest except the two long simulator tests (`sim_test`, `sim_cuda_test`):
  15/15 passed. No library or test source changed.
