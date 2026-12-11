# GPU Schedulability and Deadline-Miss Analysis

## Problem

This study compares fixed-priority response-time analysis (RTA) with
event-driven deadline-miss simulation on generated periodic task sets. The
Phase 9 results cover 21 utilization points, four task counts, two period
modes, two deadline modes, and three execution-time models
([`phase9_results.csv`](results/phase9_results.csv)). The empirical model is a
synthetic stand-in, not measured hardware latency
([`correctness_evidence.csv`](results/correctness_evidence.csv),
[`data/README.md`](data/README.md)).

## Method

Phase 9 produced 1,008 model/configuration rows and 5,040 response-ratio-bin
rows. The same RTA task sets are represented once per execution model, so
counting unique task-count/period/deadline/utilization configurations gives
16,000,320 RTA sets; the repeated model rows must not be summed as unique
sets. Simulation sampled 516,096 sets for 64 trials each
([`phase9_results.csv`](results/phase9_results.csv),
[`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv),
[`phase9_plan.csv`](results/phase9_plan.csv)).

Phase 9 simulation uses stratified sampling and population weights. Its
Wilson intervals use weight-derived effective sample sizes and are
approximate for this design
([`phase9_results.csv`](results/phase9_results.csv),
[`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv),
[`experiment_sizes.md`](results/experiment_sizes.md)). The outcome and
response-ratio figures show equally weighted means across available
configuration cells, not population-weighted totals; their shaded bands show
cell min/max ranges, not confidence intervals.

Phase 10 throughput rows compare serial, OpenMP, CUDA, and (Optional A) OpenCL
on the same generated RTA batches. The ablation rows record mapping, binning,
stream, and RNG variants
([`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv),
[`phase10_rta_mapping_ablations.csv`](results/phase10_rta_mapping_ablations.csv),
[`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv)).

Three later additions closed parts of the proposal audit:
- **Gap phase A:** the simulator's per-set reduction now uses
  `cub::DeviceSegmentedReduce` by default; the original custom kernel
  remains selectable for comparison.
- **Gap phase B:** a hybrid driver splits each RTA batch between OpenMP
  threads and a streamed CUDA pipeline running at the same time.
- **Gap phase C:** Nsight Systems timelines and runtime-derived theoretical
  occupancy were collected.

Items that remain blocked or were skipped are listed in
[`OUTSTANDING.md`](OUTSTANDING.md).

## Correctness evidence (I1-I5)

The statuses below summarize the passing records in
[`correctness_evidence.csv`](results/correctness_evidence.csv). I2 uses the
user-approved revised interpretation documented in
[`correctness_report.md`](results/correctness_report.md); the original
per-failing-task first-job claim is not asserted.

| Invariant | Recorded result |
|---|---|
| I1 - CPU/GPU RTA agreement | PASS: CPU Liu-Layland check on 1,000,000 generated sets; CUDA full-mode comparison on 1,200,000 sets; OpenCL full-mode comparison on 12,000 generated sets plus edge cases; Phase 5 variants on 1,080,000 set/config checks; hybrid CPU+GPU full-mode comparison on 3,600,000 set checks (12 CPU fractions; 16/32 tasks; U 0.5/0.8/1.0) plus 1-3-set batches. |
| I2 - WCET/RTA check | PASS under revised interpretation: 200,001 set checks; passing tasks' first-job response matches RTA, and each RTA-unschedulable set must have at least one WCET miss in the simulated horizon. |
| I3 - no stochastic misses in RTA-schedulable sets | PASS: 180,000 CPU set/model/config checks at 64 trials and 1,800,000 GPU checks at 4 trials. |
| I4 - GPU simulation equals CPU simulation | PASS for recorded conditions: 1,800,000 per-set comparisons plus a 3,000-check 64-trial lane-stride/binning test, repeated with both the CUB and the custom-kernel reduction (1,800,000 and 6,000 checks). |
| I5 - execution-configuration reproducibility | PASS for exposed controls: generator thread counts, CUDA RTA block sizes, simulator mappings/block sizes and reduction choice, Phase 5 stream variants, repeated seeded simulator runs, and hybrid RTA with 1 vs 12 OpenMP threads across three stream/sub-chunk shapes and 12 CPU fractions (1,440,000 set checks). |

These are the tested configurations and sample counts in the evidence CSV;
they do not imply exhaustive correctness for every possible input size or
trial count ([`correctness_evidence.csv`](results/correctness_evidence.csv)).

## Results

### Phase 9 outcome estimates

Across 336 cells per execution model, the equal-cell mean simulation
miss-free fractions were 0.948887 for uniform, 0.998741 for lognormal, and
0.960158 for the synthetic empirical model. Corresponding equal-cell means
of pooled job-miss probability were 0.000507, 0.000000131, and 0.000308.
These are descriptive cell means, not estimates pooled over the full
generated population
([`phase9_results.csv`](results/phase9_results.csv)).

Among the 177 cells per model with an unschedulable population, mean
analytical-pessimism gaps were 0.770711 (uniform), 0.995601 (lognormal), and
0.819609 (synthetic empirical). The gap is specifically the fraction of
RTA-unschedulable sets with zero misses in the sampled simulation, averaged
over eligible cells; it is not a per-task RTA error rate
([`phase9_results.csv`](results/phase9_results.csv)).

For the maximum-response-ratio bin at or above 1.0, the equal-cell mean
miss-probability estimates were 0.001922, 0.000000418, and 0.001158 for
uniform, lognormal, and synthetic empirical execution times. The maximum
single-cell estimates in that bin were 0.028657, 0.000013, and 0.018853,
respectively. The other response-ratio bins have zero recorded cell
estimates in these results; these observations are limited to this sweep and
its sampling design ([`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv)).

![Schedulability and miss-free fractions by utilization](results/figures/schedulability_vs_utilization.png)

Figure input: [`phase9_results.csv`](results/phase9_results.csv). Each panel
shows equal-weight cell means by model, with the cell min/max range shaded.

![Analytical-pessimism gap](results/figures/pessimism_gap.png)

Figure input: [`phase9_results.csv`](results/phase9_results.csv). Only cells
with an unschedulable population contribute.

![Miss probability by response-ratio bin](results/figures/miss_probability_vs_response_ratio.png)

Figure input: [`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv). Points are equal-weight cell means; shaded ranges
are cell min/max, not confidence intervals.

### Phase 10 throughput and ablations

At 10 million RTA sets, compute-only throughput was 355,655 sets/s serial,
1,357,208 OpenMP, 25,648,431 CUDA, and 18,452,205 OpenCL. End-to-end
throughput was 320,697, 958,495, 1,173,770, and 1,586,993 sets/s,
respectively; checksums matched across all four implementations at every
tested size. Compute-only kernel rates overstate end-to-end throughput for
both GPU paths on this workload. OpenCL kernel compilation and buffer setup
are included once per benchmark size; transfer and kernel event times are
reported separately
([`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv)).

For the 10,000-set, 64-trial, 16-task simulation run, serial took 342.15 s,
OpenMP 42.37 s, unbinned CUDA thread-per-trial 8.34 s, and unbinned CUDA
warp-per-set 8.27 s (API wall time, CUB reduction). All eight counter-based
CUDA rows passed per-set comparison against the OpenMP reference: six
mapping/binning variants plus two custom-reduction rows. CPU and OpenMP
aggregate job/miss totals agreed. These timings describe this one
configuration
([`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv)). They
come from the gap-phase-A rerun; the earlier table, quoted in previous
drafts (344.37 s, 42.90 s, 8.29 s, 8.22 s), is kept at
[`phase10_sim_throughput_pre_phaseA.csv`](results/superseded/phase10_sim_throughput_pre_phaseA.csv).

The RNG comparison recorded 120 misses in 1,700,299,584 jobs for the
counter-based run and 116 for Philox. The paired-set 90% confidence interval
for the mean miss-rate difference was approximately [-3e-8, 1e-8], within
the configured +/-1e-7 equivalence margin; this is a statistical comparison,
not bitwise equality ([`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv),
[`phase10_rng_equivalence.csv`](results/phase10_rng_equivalence.csv)).

![RTA and simulator throughput](results/figures/throughput_bars.png)

Figure inputs: [`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv)
and [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv).
Simulation rates count trial-set simulations per second. **Stale image:**
this PNG was rendered before gap phase A, from what is now
[`phase10_sim_throughput_pre_phaseA.csv`](results/superseded/phase10_sim_throughput_pre_phaseA.csv).
matplotlib was unavailable to regenerate it (see
[`OUTSTANDING.md`](OUTSTANDING.md)). The simulator timings behind its bars
differ from the current CSV by at most 1.23% (OpenMP; all CUDA rows within
0.81%); the RTA bars are current.

### Gap phase A - CUB segmented reduction

The per-set reduction of per-trial jobs, misses, miss-trials and maximum
events now uses one `cub::DeviceSegmentedReduce::Reduce` call by default.
It reads each set's trial segment once, as a fused aggregate. The original
one-thread-per-set kernel remains selectable
([`trial_reduction.cu`](src/cuda/trial_reduction.cu)). Both reductions
passed I4 on 100,000 sets for all three models and both mappings
([`correctness_evidence.csv`](results/correctness_evidence.csv)).

**Which reduction is faster depends on segment length.** Timing the
reduction alone (median of 25 runs on identical buffers):
- **64 trials per set:** CUB took 0.133, 1.30 and 12.94 ms for 10k, 100k
  and 1M sets; the custom kernel took 0.222, 3.32 and 34.14 ms.
- **4 trials per set:** CUB took 0.166, 1.62 and 12.67 ms; the custom
  kernel took 0.006, 0.041 and 0.375 ms
  ([`phase10_sim_reduction_bench.csv`](results/phase10_sim_reduction_bench.csv)).

CUB's time is nearly flat in segment length, while the custom kernel's
strided per-thread loop grows with it. This is consistent with CUB 2.5
launching one block per segment, but that mechanism is inferred, not
profiled. CUB is the default because Phases 9 and 10 use 64 trials.

**Effect on a full run:** in the 10,000-set, 64-trial simulation the
reduction took 0.132 ms with CUB versus 0.222-0.223 ms with the custom
kernel, within roughly 8.3 s of kernel time, so it does not affect
end-to-end throughput
([`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv)).

### Gap phase B - hybrid CPU+GPU RTA

The hybrid driver works in two parts
([`rta_hybrid.cpp`](src/hybrid/rta_hybrid.cpp),
[`rta_gpu_session.cu`](src/cuda/rta_gpu_session.cu)):
- The first `1-f` of each 50,000-set batch goes to a reusable CUDA session
  on a driver thread: pinned staging buffers, two streams, four sub-chunks.
- The remaining fraction `f` goes to OpenMP threads at the same time.
- Results are written in original set order.

At every fraction tested, checksums equal the Phase 10 checksums for the
same generated sets
([`phase_hybrid_rta.csv`](results/phase_hybrid_rta.csv)).

**At 10 million sets (16 tasks, U=0.8), the best CPU fraction was 0.0
(GPU-only) in all four configurations tested.** Analysis wall time,
excluding generation:

| OpenMP configuration | f=0.0 | f=0.1 | f=1.0 |
|---|---|---|---|
| Default (spinning) wait policy, 12 threads | 962.3 ms | 1206.2 ms | 4588.4 ms |
| Default wait policy, 11 threads | 828.2 ms | 859.1 ms | 4960.0 ms |
| `OMP_WAIT_POLICY=passive`, 12 threads | 642.5 ms (15.56M sets/s) | 801.3 ms | 4586.0 ms |
| `OMP_WAIT_POLICY=passive`, 11 threads | 642.3 ms | 763.0 ms | 4936.0 ms |

Hybrid execution therefore did not beat GPU-only. The measured reason is
that the streamed GPU path is limited by host work: the driver thread packs
task sets into the transfer layout.
- Running OpenMP threads at the same time slows that host work.
- Idle OpenMP threads under the default wait policy also spin and slow the
  driver thread, even when the CPU share is zero.
- Gap-phase-C timelines (below) show this directly.

Including generation, the new GPU-only path reached 3.40-3.85 million sets/s
end to end. The Phase 10 CUDA path reached 1.17 million and Phase 10 OpenMP
0.96 million. That gain comes from allocation reuse, pinned staging, streams
and compact outputs, not from CPU/GPU splitting
([`phase_hybrid_rta.csv`](results/phase_hybrid_rta.csv),
[`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv)).

### Gap phase C - Nsight Systems timelines and theoretical occupancy

Timelines were collected for the streamed GPU-only and hybrid RTA paths on
1 million sets, with the passive wait policy and 12 threads
([`phase10_nsys_overlap.csv`](results/profiling/phase10_nsys_overlap.csv)).

- **GPU-only:** the GPU was busy 49.4 of 84.9 ms (58%).
  - Device copies overlapped kernels for only 0.6% of copy time, although
    this GPU exposes three asynchronous copy engines.
  - Host packing took 51.8 ms, of which 32.6 ms overlapped device work.
  - The device was waiting for packed data.
- **Hybrid, f=0.1:** the OpenMP share ran for 78.8 ms, 75.6 ms of it at the
  same time as the GPU share.
  - Packing time rose to 62.1 ms despite 10% fewer GPU sets.
  - GPU busy time fell to 46% of the window.

Theoretical occupancy, computed by the CUDA runtime from registers, shared
memory and block size, is 100% for all five kernels at their launch block
sizes:
- RTA thread-per-set: 48 registers, block 128.
- RTA warp-per-set: 42 registers, block 256.
- Both simulator mappings: 51 registers, block 256, with 512 bytes of local
  memory per thread.
- Custom reduction: 35 registers, block 256
  ([`phase10_theoretical_occupancy.csv`](results/profiling/phase10_theoretical_occupancy.csv)).

Achieved occupancy and the other hardware counters still need Nsight
Compute; see the limitations.

### Optional A - OpenCL RTA

The thread-per-set OpenCL kernel uses the same task-major layout and fixed-point
iteration semantics as the CPU reference. A reusable session compiles the
kernel and creates device buffers once per benchmark size, then reuses them
across chunks. The I1 test compared schedulability, first failing task, total
iterations, and every per-task response/iteration pair on 12,000 generated
sets; empty-task-set and uint32 overflow cases are also checked
([`rta_opencl_test.cpp`](tests/rta_opencl_test.cpp),
[`correctness_evidence.csv`](results/correctness_evidence.csv)).

At 10 million sets, OpenCL measured 18.45 million sets/s for kernel-only work
and 1.59 million sets/s end-to-end. The corresponding CUDA rates were 25.65
million and 1.17 million sets/s. These are measurements from this GPU and
host, not a general OpenCL-versus-CUDA ranking
([`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv)).

### Optional B - static OpenGL heatmaps

The GLX renderer reads only [`phase9_results.csv`](results/phase9_results.csv)
and exports three panels for RTA schedulable fraction, simulation miss-free
fraction, and pooled job-miss probability over utilization and task count.
Each matrix cell averages the four period/deadline configurations for the
selected execution model. The default generated output is the uniform model;
the other two model-specific outputs are also generated:

![Uniform-model static OpenGL heatmaps](results/figures/phase11_heatmaps_uniform.png)

[`phase11_heatmaps_uniform.png`](results/figures/phase11_heatmaps_uniform.png) ·
[`phase11_heatmaps_lognormal.png`](results/figures/phase11_heatmaps_lognormal.png) ·
[`phase11_heatmaps_empirical.png`](results/figures/phase11_heatmaps_empirical.png)

The renderer is static: it has no live compute or application-window coupling
([`phase11_opengl_heatmap.cpp`](src/visualization/phase11_opengl_heatmap.cpp)).

![Mapping, binning, and stream ablations](results/figures/mapping_binning_ablation.png)

Figure inputs: [`phase10_rta_mapping_ablations.csv`](results/phase10_rta_mapping_ablations.csv)
and [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv).
RTA values are medians over the 12 task-count/utilization cells. Oracle
simulator end-to-end timing includes CPU-side preparation. **Stale image:**
the simulator panel was rendered from the pre-gap-phase-A table (see the
note under the throughput figure).

## GPU-strategy analysis

In the RTA ablation, median kernel throughput for thread-per-set was
94.89 million sets/s, versus 27.33 million for unbinned warp-per-set.
Median end-to-end throughput reversed that ordering: 1.72 million versus
2.46 million sets/s. The stream-on/off medians for unbinned warp-per-set were
similar (2.46 million sets/s in both cases). Proxy binning did not improve
the measured end-to-end median, and oracle binning's CPU sorting/preparation
reduced it to about 0.65 million sets/s
([`phase10_rta_mapping_ablations.csv`](results/phase10_rta_mapping_ablations.csv)).
These medians aggregate the tested 4/8/16/32-task, 0.5/0.8/1.0-utilization
cells and should not be generalized beyond them.

For the selected simulator workload, the software event-work proxy estimated
0.094% wasted-lane work for thread-per-trial and 0.070% for warp-per-set.
The proxy values were unchanged by binning in this 64-trial workload. These
are event-count work estimates, not measured instruction-level warp
efficiency ([`phase10_sim_warp_divergence.csv`](results/phase10_sim_warp_divergence.csv),
[`phase10_warp_efficiency_comparison.csv`](results/phase10_warp_efficiency_comparison.csv)).

The per-thread event-count histograms before and after event-estimate binning
have identical marginals for each mapping: binning reorders the same work
rather than changing the per-thread event-count distribution. Marginal
histograms alone therefore do not demonstrate improved lane grouping
([`sim_phase7_event_histogram.csv`](results/sim_phase7_event_histogram.csv)).

![Software divergence estimates by strategy](results/figures/warp_efficiency_vs_strategy.png)

Figure inputs: [`phase10_warp_efficiency_comparison.csv`](results/phase10_warp_efficiency_comparison.csv)
and [`phase10_ncu_status.csv`](results/profiling/phase10_ncu_status.csv).
Nsight Compute values are unavailable, so the plotted comparison is limited
to the software work proxy. The comparison CSV is ready for measured values:
- It carries the hardware metric name
  `smsp__thread_inst_executed_per_inst_executed.ratio`.
- It holds a per-variant `ncu_status` for all 13 profiled variants.
- It adds the software proxy recomputed on the exact data the Nsight
  Compute run profiles.

The plot script switches to measured-versus-software bars once values
exist.

![Event-count histograms before and after binning](results/figures/event_count_histograms.png)

Figure input: [`sim_phase7_event_histogram.csv`](results/sim_phase7_event_histogram.csv).
The plotted log2 buckets are weighted by thread counts and sum to the source
histogram totals.

## CPU flame graphs (perf)

`perf record -F 99 -g` samples were folded with `stackcollapse-perf.pl` and
rendered with `flamegraph.pl` (Brendan Gregg's FlameGraph scripts). The
profiled binaries are a separate `build-prof/` build with frame pointers,
because the `-O3` benchmark build omits them and `perf -g` cannot unwind it.
Shares below are of sampled CPU cycles. They describe CPU time only: GPU
kernel execution never appears in these graphs
([`perf_flamegraph_summary.csv`](results/profiling/perf_flamegraph_summary.csv),
[`phase11_flamegraph_status.csv`](results/profiling/phase11_flamegraph_status.csv),
[`phase10_perf_status.csv`](results/profiling/phase10_perf_status.csv)).

- **Serial:** `rta_task` is the leaf in 89.2% of samples; `generate_batch`
  takes 2.2%. Every sample unwinds to `main`.
- **OpenMP (Phase 11 driver):** `rta_task` is the leaf in 89.5% of samples,
  and unsymbolized libgomp runtime code in 7.8%. Only 8.5% of
  samples pass through `main`; the rest are on worker threads, whose stacks
  start at `start_thread`. Only 0.5% contain an unresolved frame.
- **OpenMP (Phase 10 driver, 1M sets):** `rta_task` is the leaf in 85.2% of
  samples and libgomp in 2.6%.
- **CUDA and OpenCL host side:** 71.2% (CUDA) and 64.4% (OpenCL) of samples
  end in an `[unknown]` frame. Their nearest named callers are mostly
  `memset` (28.3% / 27.1%), `malloc`/`brk` and `ioctl` (CUDA 15.4%). Most
  are kernel-mode frames (page faults while host buffers are first touched,
  and driver ioctls), which perf cannot name because `kernel.kptr_restrict`
  hides kernel symbols. The rest are inside the closed NVIDIA driver
  libraries. The named RTA host functions (`rta_batch_cuda`,
  `OpenClRtaSession::Impl::run`) are leaves in 9.1% and 7.7% of samples.
  The largest identifiable host-side cost on these paths is therefore
  buffer allocation and first touch, ahead of the driver calls.

[`phase11_serial_flamegraph.svg`](results/profiling/phase11_serial_flamegraph.svg) ·
[`phase11_openmp_flamegraph.svg`](results/profiling/phase11_openmp_flamegraph.svg) ·
[`phase10_openmp_flamegraph.svg`](results/profiling/phase10_openmp_flamegraph.svg) ·
[`phase11_cuda_flamegraph.svg`](results/profiling/phase11_cuda_flamegraph.svg) ·
[`phase11_opencl_flamegraph.svg`](results/profiling/phase11_opencl_flamegraph.svg)

The earlier gprofng call-tree renderings, which were illustrative only, are
kept in [`results/superseded/profiling_gprofng/`](results/superseded/profiling_gprofng/).

## Limitations

- The empirical execution model is synthetic, and Phase 9 simulation uses
  512 sampled sets per cell and 64 trials per set. Population estimates use
  stratification weights and approximate Wilson intervals
  ([`phase9_results.csv`](results/phase9_results.csv),
  [`phase9_plan.csv`](results/phase9_plan.csv)).
- The original I2 requirement that every RTA-failing task's first job must
  miss is not claimed. I2 passed only under the revised, user-approved
  interpretation ([`correctness_evidence.csv`](results/correctness_evidence.csv)).
- Nsight Compute counter collection is still blocked by `ERR_NVGPUCTRPERM`
  (`RmProfilingAdminOnly: 1`). No achieved occupancy, warp or branch efficiency,
  DRAM/L2 throughput or local-memory traffic is reported.
  - Nsight Systems timelines are now available through a direct-importer
    workaround.
  - Theoretical occupancy comes from the CUDA runtime.
  - perf CPU flame graphs are available. Kernel-mode frames stay
    unnamed because `kptr_restrict` hides kernel symbols
    ([`phase10_ncu_status.csv`](results/profiling/phase10_ncu_status.csv),
    [`phase10_nsys_status.csv`](results/profiling/phase10_nsys_status.csv),
    [`perf_flamegraph_summary.csv`](results/profiling/perf_flamegraph_summary.csv)).
- Two kinds of work were skipped and remain open
  ([`OUTSTANDING.md`](OUTSTANDING.md)):
  - The wider Phase 9 simulation sample (gap phase D) was skipped after its
    cost estimate, so simulation still covers a stratified 512-set sample
    per cell rather than all 16,000,320 RTA sets.
  - Measured RTOS latencies (gap phase E) were unavailable, so the
    empirical model remains synthetic.
- The hybrid driver covers RTA only; a hybrid simulator was not built.
  Hybrid results come from one GPU and CPU pair, one task count (16) and
  one utilization (0.8).
- `throughput_bars.png` and `mapping_binning_ablation.png` predate the
  gap-phase-A simulator rerun, and the hybrid sweep has no figure, because
  matplotlib could not be installed without a system package. All numbers
  in this report come from the current CSVs.

## What the data does not show

- The experiment does not establish performance or miss rates for real
  production workloads, other GPUs, or other host systems
  ([`phase9_results.csv`](results/phase9_results.csv),
  [`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv),
  [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv)).
- Software event-count divergence cannot substitute for measured warp
  execution efficiency, achieved occupancy, memory throughput, or branch
  efficiency; those hardware counters were unavailable, and 100%
  theoretical occupancy says nothing about achieved occupancy
  ([`phase10_warp_efficiency_comparison.csv`](results/phase10_warp_efficiency_comparison.csv),
  [`phase10_ncu_status.csv`](results/profiling/phase10_ncu_status.csv)).
- The hybrid sweep does not show that CPU+GPU splitting can never help.
  It shows that it did not help for this host-bound pipeline on this
  machine ([`phase_hybrid_rta.csv`](results/phase_hybrid_rta.csv)).
- The single simulator throughput configuration does not prove that one CUDA
  mapping or binning policy is universally faster
  ([`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv)).
- CPU flame graphs do not show GPU kernel execution or per-thread scheduling
  timelines, and the OpenGL heatmaps summarize static CSV data rather than
  runtime behavior
  ([`phase11_openmp_flamegraph.svg`](results/profiling/phase11_openmp_flamegraph.svg),
  [`phase11_heatmaps_uniform.png`](results/figures/phase11_heatmaps_uniform.png)).
- The results do not cover global/multicore scheduling, EDF, release jitter,
  self-suspension, or a GPU-as-resource scheduling model
  ([`GPU_Schedulability_Prompt.md`](GPU_Schedulability_Prompt.md),
  [`correctness_evidence.csv`](results/correctness_evidence.csv)).

## Demo script outline (about 6 minutes)

1. **0:00-0:45 - Problem and model.** Show the generated task-set dimensions
   and execution models in [`phase9_results.csv`](results/phase9_results.csv),
   clarifying that empirical execution data is synthetic.
2. **0:45-1:35 - Correctness gate.** Show I1-I5 evidence and explain the
   revised I2 condition in [`correctness_evidence.csv`](results/correctness_evidence.csv)
   and [`correctness_report.md`](results/correctness_report.md).
3. **1:35-2:35 - Schedulability outcomes.** Show
   [`schedulability_vs_utilization.png`](results/figures/schedulability_vs_utilization.png)
   and explain the equal-cell means and min/max shading from
   [`phase9_results.csv`](results/phase9_results.csv).
4. **2:35-3:25 - Pessimism and response ratios.** Show
   [`pessimism_gap.png`](results/figures/pessimism_gap.png) and
   [`miss_probability_vs_response_ratio.png`](results/figures/miss_probability_vs_response_ratio.png),
   distinguishing per-cell descriptive ranges from confidence intervals
   ([`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv)).
5. **3:25-4:25 - Throughput.** Compare compute-only and end-to-end bars in
   [`throughput_bars.png`](results/figures/throughput_bars.png), then show
   the hybrid sweep rows in [`phase_hybrid_rta.csv`](results/phase_hybrid_rta.csv):
   GPU-only wins at every configuration, and the Nsight Systems overlap
   numbers explain why.
6. **4:25-5:20 - GPU strategies.** Show
   [`mapping_binning_ablation.png`](results/figures/mapping_binning_ablation.png),
   [`warp_efficiency_vs_strategy.png`](results/figures/warp_efficiency_vs_strategy.png),
   and [`event_count_histograms.png`](results/figures/event_count_histograms.png);
   emphasize that binning reorders work and that hardware efficiency
   counters were blocked ([`phase10_ncu_status.csv`](results/profiling/phase10_ncu_status.csv)).
7. **5:20-6:00 - Visuals and limitations.** Show one static OpenGL heatmap
   and the OpenMP perf flame graph, then distinguish CPU call paths
   from unobserved GPU execution; point out the synthetic execution model,
   stratified estimates, and profiling blockers
   ([`phase9_plan.csv`](results/phase9_plan.csv),
   [`phase11_heatmaps_uniform.png`](results/figures/phase11_heatmaps_uniform.png),
   [`phase11_openmp_flamegraph.svg`](results/profiling/phase11_openmp_flamegraph.svg),
   [`phase10_nsys_status.csv`](results/profiling/phase10_nsys_status.csv),
   [`perf_flamegraph_summary.csv`](results/profiling/perf_flamegraph_summary.csv)).

## Proposal requirement status

Status as of gap phase F. "Partial" means some of the requirement is
evidenced and the rest is blocked or skipped; the reason is in
[`OUTSTANDING.md`](OUTSTANDING.md).

| Requirement | Status | Evidence |
|---|---|---|
| Synthetic task-set generator (UUniFast, period/deadline modes) | Done | [`generator.cpp`](src/common/generator.cpp), [`correctness_evidence.csv`](results/correctness_evidence.csv) (I5 generator) |
| Serial exact RTA reference | Done | [`rta.cpp`](src/cpu/rta.cpp), [`correctness_evidence.csv`](results/correctness_evidence.csv) (I1 rta_test) |
| OpenMP RTA | Done | [`rta_openmp.cpp`](src/cpu/rta_openmp.cpp), [`rta_bench.csv`](results/rta_bench.csv) |
| CUDA RTA, thread-per-set and warp-per-set | Done | [`rta_cuda.cu`](src/cuda/rta_cuda.cu), [`rta_phase5.cu`](src/cuda/rta_phase5.cu), [`phase10_rta_mapping_ablations.csv`](results/phase10_rta_mapping_ablations.csv) |
| Binning (proxy and oracle) and streams | Done | [`phase10_rta_mapping_ablations.csv`](results/phase10_rta_mapping_ablations.csv), [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv) |
| Hybrid CPU+GPU execution (plan item 1) | Done for RTA; simulator not done | [`rta_hybrid.cpp`](src/hybrid/rta_hybrid.cpp), [`phase_hybrid_rta.csv`](results/phase_hybrid_rta.csv) |
| Monte Carlo deadline-miss simulator (serial, OpenMP, CUDA) | Done | [`simulator.cpp`](src/sim/simulator.cpp), [`simulator_cuda.cu`](src/cuda/simulator_cuda.cu), [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv) |
| CUB reductions | Done | [`trial_reduction.cu`](src/cuda/trial_reduction.cu), [`phase10_sim_reduction_bench.csv`](results/phase10_sim_reduction_bench.csv) |
| cuRAND comparison | Done | [`phase10_rng_equivalence.csv`](results/phase10_rng_equivalence.csv) |
| Correctness invariants I1-I5 | Done (I2 under the approved revised interpretation) | [`correctness_evidence.csv`](results/correctness_evidence.csv), [`correctness_report.md`](results/correctness_report.md) |
| Large-scale experiment (16M RTA sets, stratified simulation) | Done | [`phase9_results.csv`](results/phase9_results.csv), [`phase9_miss_probability_bins.csv`](results/phase9_miss_probability_bins.csv) |
| RTA vs simulation on every set / wider simulation sample | Not done (skipped after cost estimate) | [`OUTSTANDING.md`](OUTSTANDING.md) item 6, [`phase9_results.csv`](results/phase9_results.csv) |
| Empirical execution-time model from measured RTOS latency | Partial: model implemented; data synthetic | [`data/README.md`](data/README.md), [`OUTSTANDING.md`](OUTSTANDING.md) item 7 |
| Throughput study: serial vs OpenMP vs CUDA (vs OpenCL) | Done | [`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv), [`phase10_sim_throughput.csv`](results/phase10_sim_throughput.csv) |
| Occupancy | Partial: theoretical only; achieved blocked | [`phase10_theoretical_occupancy.csv`](results/profiling/phase10_theoretical_occupancy.csv), [`phase10_ncu_status.csv`](results/profiling/phase10_ncu_status.csv) |
| Warp execution efficiency (measured) vs software estimate | Partial: software estimate done; hardware value blocked | [`phase10_warp_efficiency_comparison.csv`](results/phase10_warp_efficiency_comparison.csv), [`phase10_ncu_metrics.csv`](results/profiling/phase10_ncu_metrics.csv) |
| Branch efficiency, DRAM/L2 throughput, local-memory traffic | Not done (counter access blocked); scripts ready | [`profile_phase10_ncu.sh`](scripts/profile_phase10_ncu.sh), [`OUTSTANDING.md`](OUTSTANDING.md) item 1 |
| CPU/GPU overlap and transfer timeline | Done | [`phase10_nsys_overlap.csv`](results/profiling/phase10_nsys_overlap.csv), [`phase10_nsys_status.csv`](results/profiling/phase10_nsys_status.csv) |
| CPU flame graph (perf) | Done | [`phase10_openmp_flamegraph.svg`](results/profiling/phase10_openmp_flamegraph.svg), [`phase11_openmp_flamegraph.svg`](results/profiling/phase11_openmp_flamegraph.svg), [`perf_flamegraph_summary.csv`](results/profiling/perf_flamegraph_summary.csv) |
| Figures | Partial: all generated, two predate gap phase A; no hybrid plot | [`results/figures/`](results/figures/), [`OUTSTANDING.md`](OUTSTANDING.md) item 4 |
| OpenCL RTA port (optional) | Done | [`rta_opencl.cpp`](src/opencl/rta_opencl.cpp), [`phase10_rta_throughput.csv`](results/phase10_rta_throughput.csv) |
| OpenGL visualization (optional) | Done (static) | [`phase11_opengl_heatmap.cpp`](src/visualization/phase11_opengl_heatmap.cpp), [`phase11_heatmaps_uniform.png`](results/figures/phase11_heatmaps_uniform.png) |
