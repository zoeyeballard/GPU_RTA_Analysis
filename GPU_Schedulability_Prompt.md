# GPU-Accelerated Schedulability & Deadline-Miss Analysis — Build Plan

You are implementing a graduate GPU-parallel-algorithms class project. Read this whole file before writing any code.

## How to work

1. Execute **one phase at a time, in order**. After each phase: build, run that phase's acceptance checks, print the results, append a short entry to `PROGRESS.md` (what was done, what passed, any decision you made), then **STOP** and wait for me to say "continue".
2. If a check fails, fix the root cause. Never weaken, skip, or special-case a test to make it pass. If something in this file is ambiguous or seems wrong, stop and tell me instead of guessing.
3. Do not git commit or push. Leave changes in the working tree.
4. Every number that appears in a report, plot, or summary must come from a file in `results/` produced by code in this repo. Never invent, estimate, or "round into shape" a benchmark number.
5. Keep code readable: small files, comments only where the *why* isn't obvious, no premature abstraction.
6. If Nsight tools (`nsys`, `ncu`) or a GPU are unavailable or lack permission, do not fake output. Write the exact command scripts, then stop and tell me to run them.

## What we are building

A CPU + GPU engine that analyzes millions of synthetic real-time task sets on a single core under preemptive fixed-priority scheduling:

- **Analysis A — exact response-time analysis (RTA):** deterministic, integer fixed-point iteration per task.
- **Analysis B — Monte Carlo simulation:** sample actual execution times from a latency distribution, simulate preemptive scheduling, estimate deadline-miss probability.

Both run on the *same* task sets. The study question is **not** "can schedulability analysis run on a GPU" (already shown in prior work); it is **how GPU execution strategies affect scalability and efficiency** for two irregular workloads: variable-iteration fixed-point RTA, and divergent preemptive simulation. The simulator is also an independent check on the analytical results.

Implementations to compare: serial C++ (reference) vs OpenMP vs CUDA. Optional: OpenCL port of the RTA kernel; OpenGL visualization.

## Fixed design decisions (do not re-decide these)

**Language/build:** C++17, CUDA via `nvcc`, CMake ≥ 3.18, OpenMP. Targets build with `-O3 -march=native` for host code in Release. Detect GPU architecture automatically (`CMAKE_CUDA_ARCHITECTURES native` if available).

**Time:** integer ticks (`uint32_t`; think 1 tick = 1 µs). No floating point inside RTA or the simulator's scheduling logic. Floating point is allowed only in task-set generation (before rounding) and in building quantile tables.

**Task model:** periodic, constrained deadlines (D ≤ T), synchronous release at t = 0, WCET `C ≥ 1`, no jitter, no overheads, no self-suspension. Tasks within a set are stored **sorted by priority, index 0 = highest**. Priorities are rate-monotonic (shorter period = higher priority; ties broken by original index). Limits: `MAX_TASKS = 32`; periods in `[1000, 100000]` ticks by default (configurable, but assert that all intermediate sums fit in `uint32_t`).

**RTA:** for task *i* (0-indexed, higher priority = lower index):

```
R0 = C_i
R_{k+1} = C_i + sum_{j<i} ceil(R_k / T_j) * C_j
stop when R_{k+1} == R_k  -> schedulable, R_i = R_k
stop when R_{k+1} > D_i   -> task misses, mark unschedulable
```

Each task is analyzed independently. A set is schedulable iff every task passes. Record per set: schedulable flag, index of first failing task (or 0xFF), total fixed-point iterations. A `--full` mode also writes per-task `R_i` and per-task iteration counts (used for validation only, not benchmarking).

**Data layouts:** SoA batches. Support both `[task][set]` (set index fastest — coalesced for thread-per-set) and `[set][task]` (task index fastest — for warp-per-set). Sets with fewer than `MAX_TASKS` tasks are padded with a sentinel and carry an `n` array. Host buffers used for transfers are pinned.

**Randomness:** a header-only counter-based generator (Philox4x32-10 or a splitmix64-based hash; your choice, document it) in `rng.hpp`, marked `__host__ __device__`. Every random value is a pure function of `(seed, set_id, trial_id, task_id, job_id, purpose)`. **No shared or stateful per-thread RNG state.** This makes CPU and GPU results bit-identical and every test reproducible. cuRAND is used only in one separate experiment (Phase 10) comparing statistical agreement and speed against the counter-based generator.

**Execution-time model (simulator):** every model is a **quantile table** of 1025 entries mapping u ∈ [0,1] to a normalized execution fraction in `(0, 1]`; actual job time = `clamp(round(fraction * C_i), 1, C_i)`. Sampling = draw u, linear-interpolate the table (inverse-CDF sampling). Models:
- `uniform`: fraction uniform in `[beta, 1]`, beta default 0.5
- `lognormal`: truncated lognormal with mean fraction ≈ 0.6 (document the parameters), capped at 1
- `empirical`: loaded from a CSV of measured latencies (`data/latency_samples.csv`, one value per line); normalize by the max sample. If that file is absent, generate a clearly-labelled synthetic stand-in and tell me.

Because `fraction ≤ 1`, actual time never exceeds WCET. This property is what makes invariant I3 below valid.

**Simulator semantics (exact, including tie-breaking):**
- Single core, preemptive fixed priority, zero overhead.
- Task *i* releases a job at `k * T_i`, `k = 0,1,2,...`. Absolute deadline = release + `D_i`.
- **Abort-at-deadline policy:** if a job is unfinished at its deadline, record one miss and discard its remaining work. Hence at most one pending job per task; per-task state is just `remaining[i]` (0 = no pending job) plus a `next_release[i]`.
- At any single tick, process in this order: (1) completion of the running job, (2) deadline check — a job that completes exactly at its deadline is **not** a miss, (3) new releases, (4) dispatch the highest-priority ready job.
- Event-driven: advance time to `min(next release of any task, completion time of running job, earliest deadline among pending jobs)`. With n ≤ 32 use linear scans.
- Horizon `H = HORIZON_FACTOR * max_i T_i` ticks (default factor 10), `TRIALS` Monte Carlo trials per set (default 64). Both configurable.
- Modes: `wcet` (every job takes exactly `C_i`, 1 trial — used for validation) and `stochastic`.
- Per-set outputs: total jobs, total job misses, number of trials with ≥ 1 miss, max event count across trials (for the divergence study).

## Correctness invariants (the project's backbone — test all of them)

- **I1:** GPU RTA == CPU RTA exactly (schedulable flag, first-failing-task, iteration counts, and per-task `R_i` in `--full` mode) on every set.
- **I2:** In `wcet` mode, for each task *i* whose RTA passes, the response time of its **first job** equals `R_i` exactly; for each task whose RTA fails, its first job misses its deadline. (Both directions must hold.)
- **I3:** In `stochastic` mode, any set that RTA declares schedulable has **zero** misses in every trial of every model. A violation is a bug in the RTA, the simulator, or the sampler — never a "statistical fluke".
- **I4:** GPU simulation == CPU simulation bit-for-bit (all per-set outputs) for the same seed.
- **I5:** The same `(seed, config)` always reproduces identical task sets and results, independent of thread count, block size, or chunking.

## Phases

### Phase 0 — Environment and scaffold
- Report: `nvidia-smi`, `nvcc --version`, CMake version, CPU model and core count, whether `nsys`/`ncu` exist and run without permission errors, available GPU memory.
- **If no usable NVIDIA GPU is present, stop and tell me.** Do not write CPU-only stand-ins for GPU phases.
- Create the repo layout: `src/` (`common/`, `cpu/`, `cuda/`, `sim/`), `tests/`, `bench/`, `scripts/`, `results/`, `data/`, `PROGRESS.md`, `README.md`. Wire CMake with targets per phase as they appear. Add a tiny CUDA smoke test and an OpenMP smoke test.
- **Check:** both smoke tests run.

### Phase 1 — Types, RNG, generator
- Task/batch types and both layouts, with conversion helpers and tests that round-trip.
- `rng.hpp` as specified, with a CPU test showing the stream is deterministic and roughly uniform.
- Task-set generator: **UUniFast** (Bini & Buttazzo 2005) for utilizations at a target total U; periods log-uniform over the configured range (and an alternate "harmonic-ish" mode drawing from `{1,2,4,8,...} × base`); `C_i = max(1, round(u_i * T_i))`; deadline mode `implicit` (D = T) or `constrained` (D uniform in `[0.5 T, T]`, at least `C_i`). Sort by period for RM. Record the **actual** utilization after rounding in the batch (target and actual can differ; report both).
- Provide the generator as a host function (OpenMP-parallel across sets, deterministic per I5).
- **Checks:** 100k generated sets have mean actual utilization within 0.5% of target for U ∈ {0.5, 0.8, 0.95}; no set violates D ≤ T, C ≥ 1, or the uint32 overflow assertion; two runs with different thread counts produce identical batches.

### Phase 2 — CPU reference RTA
- Serial exact RTA, as specified, plus the `--full` per-task mode.
- Unit tests with these hand-verified vectors (tasks listed as `(C, T)` in priority order, `D = T`):
  - `(1,4), (2,6), (3,13)` → schedulable, `R = [1, 3, 10]`
  - `(2,5), (4,7)` → task 1 (0-indexed) fails (`R` exceeds 7); set unschedulable
  - A single task `(C, T)` with `C ≤ T` → `R = C`
  - A set with total utilization exactly 1.0 and harmonic periods, e.g. `(1,2), (1,4), (2,8)` → schedulable (work out and assert the `R` values yourself and show your derivation in the test comment)
  - A set with `U` slightly above 1 → unschedulable
- Cross-check: Liu & Layland bound — every generated set with `U ≤ n(2^{1/n} − 1)` must be RTA-schedulable (D = T mode). A counterexample is a bug.
- **Checks:** all tests pass; Liu–Layland cross-check passes on 1M generated sets.

### Phase 3 — OpenMP RTA and benchmark harness
- OpenMP version over a batch (static or dynamic scheduling; test both and keep the faster, document why).
- Benchmark harness writing `results/rta_bench.csv` with columns: `impl, layout, n_tasks, utilization, num_sets, threads, time_ms, sets_per_sec, avg_iters_per_set`. Time only the analysis, and separately record generation time. Warm up, then take median of ≥ 5 runs.
- **Checks:** OpenMP output identical to serial (I1-style comparison); scaling table for 1, 2, 4, … max threads written to CSV.

### Phase 4 — CUDA RTA, thread-per-set
- One thread per set, `[task][set]` layout, integer math, early exit per task on failure.
- Host driver: allocate, copy, launch, copy back, with `cudaEvent` timing split into H2D, kernel, D2H.
- Validate against CPU (I1), including `--full` mode on ≥ 1M sets across several utilizations (0.5 → 1.0).
- Tune block size once with a small sweep and record the sweep in `results/`.
- **Checks:** I1 passes exactly; record kernel-only vs end-to-end throughput. If end-to-end is dominated by transfer, **note it in PROGRESS.md as a finding** — do not hide it.

### Phase 5 — CUDA RTA: warp-per-set, binning, streams
- **Warp-per-set kernel:** lane *i* analyzes task *i* of the set (each lane's fixed-point is independent given higher-priority `C_j, T_j`, which are read via shared memory or `__shfl_sync`). Set-level result via `__ballot_sync`/`__all_sync`. `[set][task]` layout.
- **Binning:** `thrust::sort_by_key` on a cheap proxy key (try `n` and utilization bucket) so threads in a warp have similar iteration counts; process in sorted order and un-permute the results. Also implement an **oracle binning** that sorts by the true iteration count from the CPU pass — this is an upper bound on what binning can achieve, used only in the study.
- **Streams:** chunk the batch, pinned host buffers, double-buffered `cudaMemcpyAsync` + kernel per stream; make chunk size and stream count flags.
- **Optional ablation flag:** generate task sets on the GPU using the counter-based RNG (no H2D), to isolate transfer cost. Keep it clearly separate from the core path.
- **Checks:** all variants satisfy I1 and I5 exactly; one table in `results/` comparing thread-per-set, warp-per-set, ±binning (proxy and oracle), ±streams, at 3 utilizations and 3 task counts.

### Phase 6 — CPU reference simulator
- Implement the simulator exactly as specified, serial, both modes.
- Unit tests for the tie-breaking rules, each hand-constructed and commented: job completing exactly at deadline (no miss); deadline and next release of the same task on the same tick; a release exactly when another job completes; preemption by a higher-priority release mid-execution; a deadline miss with abort (remaining work discarded, lower-priority tasks then get the CPU).
- **Checks:** I2 over ≥ 200k generated sets across utilizations (every task, both directions); I3 on ≥ 20k sets × 3 models; sampler tests (empirical mean/quantiles of sampled times match the table within tolerance).

### Phase 7 — OpenMP and CUDA simulators
- OpenMP simulator (parallel over sets; inner trials serial).
- CUDA simulator, mapping A: one thread per (set, trial), per-thread state in registers/local memory (`remaining[]`, `next_release[]` sized `MAX_TASKS`; check local-memory spilling in the compile output and report it). Mapping B: one warp per set, lanes split the trials. Per-set miss counts reduced with CUB (`DeviceSegmentedReduce` or equivalent) — no atomics unless you show they are faster.
- Record per-thread event counts to a device buffer so divergence can be studied (histogram of events per thread, per mapping).
- Add binning by a-priori event-count estimate `sum_i ceil(H / T_i)` (computable before simulating) and compare.
- **Checks:** I4 (GPU == CPU bit-exact) on ≥ 100k sets for both mappings and all three models; I3 holds on GPU; I5 holds.

### Phase 8 — GATE: correctness report (stop here for my review)
Produce `results/correctness_report.md` with the status of I1–I5 (what was tested, on how many sets, at what utilizations and sizes, pass/fail). If anything fails or is unexplained, say so first. **Do not begin Phase 9 or any further optimization until I confirm.** This is the project's week-4 gate.

### Phase 9 — Large-scale experiments
- **Sweep configuration** (all in a config file, nothing hard-coded): utilization 0.50 → 1.00 step 0.025; `n ∈ {4, 8, 16, 32}`; period mode ∈ {log-uniform, harmonic-ish}; deadline mode ∈ {implicit, constrained}; execution model ∈ {uniform, lognormal, empirical}.
- **RTA:** target ≥ 1M sets total per (n, period mode, deadline mode) across the utilization range; more is fine if time permits.
- **Simulation:** simulation is far heavier. First run a calibration (small sample, GPU and CPU timings), then choose sizes so each GPU experiment finishes in ≲ 10 minutes. Report the chosen numbers and the calibration in `results/experiment_sizes.md`. Oversample the **near-boundary region**: sets where `max_i(R_i / D_i) ≥ 0.9` or where RTA just fails.
- Outputs (CSV, one row per cell): RTA schedulable fraction, simulation miss-free fraction, mean/median deadline-miss probability per job, fraction of RTA-unschedulable sets that show zero misses in simulation (**the analytical-pessimism gap**), and miss probability vs `max R_i/D_i` in bins. Wilson 95% confidence intervals for every proportion.
- **Check:** I3 re-verified inside the experiment run itself (assert on the fly); results reproducible from seed.

### Phase 10 — Performance study and profiling
- **Throughput study:** serial C++ vs OpenMP (all cores) vs CUDA, in task sets analyzed/sec and simulations/sec, at 1e3 → 1e7 sets (RTA) and the largest feasible (simulation). Fair comparison rules: same task sets, serial baseline built with `-O3 -march=native`, OpenMP at its best thread count, report end-to-end *and* compute-only numbers.
- **Mapping ablations:** thread-per-set vs warp-per-set (RTA); thread-per-trial vs warp-per-set (sim); ±binning (proxy and oracle); ±streams.
- **RNG experiment:** counter-based vs cuRAND Philox in the simulator — throughput, and a statistical-equivalence check of deadline-miss rates (they won't be bit-identical; that's expected).
- **Profiling scripts** in `scripts/`: Nsight Systems timeline (CPU/GPU overlap, transfer vs kernel) and Nsight Compute capturing at least occupancy, achieved occupancy, warp execution efficiency (`smsp__thread_inst_executed_per_inst_executed`), branch efficiency, DRAM/L2 throughput, and local-memory traffic for each kernel variant. Also a CPU flame graph for the OpenMP path if `perf` is available. Write the scripts, run what you can, and for anything blocked tell me the exact command to run.
- **Divergence analysis:** from the per-thread event-count buffers and iteration counts, compute warp-level wasted-lane fraction directly (max in warp vs mean in warp) and compare it to the Nsight warp-efficiency numbers. Explain agreement or disagreement honestly.
- **Check:** every table/figure input exists as a CSV in `results/`.

### Phase 11 — Figures and report skeleton
- Python (matplotlib) scripts in `scripts/plots/` reading only from `results/`: schedulable-fraction vs utilization (RTA vs simulation); the pessimism-gap plot; miss-probability vs `max R_i/D_i`; throughput bars (serial/OpenMP/CUDA); mapping/binning ablation bars; warp-efficiency vs strategy; event-count histograms before/after binning.
- Write `REPORT.md` with sections: problem, method, correctness evidence (I1–I5), results, GPU-strategy analysis, limitations, and what the data does **not** show. Every claim cites the CSV it comes from. Do not write conclusions the data doesn't support; if binning or warp-per-set didn't help, say so and give the measured reason.
- Include a short "demo script" outline (5–7 minute video): what to show on screen at each step.

### Optional A — OpenCL RTA kernel (only after Phase 11 is done)
Port the thread-per-set RTA kernel to OpenCL, validate against CPU (I1), and add a throughput row to the comparison. Do not port the simulator.

### Optional B — OpenGL visualization (only after Optional A or if I say skip A)
A heatmap of schedulability / miss probability over (utilization × task count) from the results CSVs. Static data only; no live compute coupling.

## Out of scope unless I ask
Multicore/global scheduling, EDF or other policies, release jitter, self-suspension, GPU-as-resource models, kernel fusion tricks beyond what is listed, a GUI, any machine-learning component.

## Start now
Begin with **Phase 0** only.