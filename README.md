# GPU_RTA_Analysis
# GPU-Accelerated Schedulability & Deadline-Miss Analysis

This repository implements CPU, CUDA, and OpenCL studies of exact response-time
analysis and preemptive deadline-miss simulation for synthetic real-time task
sets. OpenGL optionally renders static Phase 9 results as heatmaps.

Implementation progresses in phases. The repository contains:
- the task generator;
- serial/OpenMP/CUDA/OpenCL response-time analysis, plus a hybrid CPU+GPU
  RTA driver;
- CPU/OpenMP/CUDA discrete-event simulation, with CUB segmented reductions.

Where things are:
- Phase 8 correctness evidence and Phase 9 large-scale experiment results
  are in `results/`.
- Phase 10 adds throughput, mapping/binning, reduction and hybrid studies,
  plus profiling scripts.
- Phase 11 figures are in `results/figures/`.
- The analysis report is `REPORT.md`; the phase log is `PROGRESS.md`.
- **`OUTSTANDING.md` lists what is not done and why**: blocked GPU and CPU
  performance counters, skipped wider simulation, unavailable measured
  latency data, and figures awaiting matplotlib. It includes the commands
  to unblock each item.

Phase 11 plot scripts read CSVs from `results/` and write figures to
`results/figures/`. Install the plotting dependency from
`requirements-plotting.txt` in a Python environment with pip, then run:

```bash
python3 scripts/plots/plot_outcomes.py
python3 scripts/plots/plot_throughput.py
python3 scripts/plots/plot_gpu_strategy.py
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The OpenCL RTA target requires an OpenCL 1.2-capable GPU and runtime. The
static GLX heatmap renderer requires an X11 display, OpenGL/GLX, and libpng:

```bash
build/phase11_opengl_heatmap --model uniform
build/phase11_opengl_heatmap --model lognormal \
  --output results/figures/phase11_heatmaps_lognormal.png
build/phase11_opengl_heatmap --model empirical \
  --output results/figures/phase11_heatmaps_empirical.png
```

perf CPU flame graphs for serial, OpenMP, CUDA host-side, and OpenCL
host-side RTA can be regenerated with
`FLAMEGRAPH_DIR=/path/to/FlameGraph python3 scripts/profile_optional_flamegraphs.py`.
The script builds a frame-pointer copy of the profile driver in `build-prof/`.
It runs `perf record -F 99 -g`, then `stackcollapse-perf.pl` and
`flamegraph.pl`, and summarizes frame shares in
`results/profiling/perf_flamegraph_summary.csv`. It needs
`kernel.perf_event_paranoid <= 1` and the
[FlameGraph](https://github.com/brendangregg/FlameGraph) scripts, found via
`FLAMEGRAPH_DIR` or `PATH`. The graphs show CPU time only, not GPU kernel
execution.

## Benchmarks and profiling

```bash
bash scripts/run_phase10_benchmarks.sh      # RTA/sim throughput, CUB-vs-custom
                                            # reduction, mapping ablation, hybrid sweep
build/phase_hybrid_rta_bench --cpu-fractions 0,0.1,0.5,1 --cpu-threads 12
build/phase10_kernel_occupancy             # theoretical occupancy (no counters needed)
bash scripts/profile_phase10_nsys.sh        # Nsight Systems timelines + overlap summary
bash scripts/profile_phase10_ncu.sh         # Nsight Compute (needs counter access)
FLAMEGRAPH_DIR=/path/to/FlameGraph \
  bash scripts/profile_phase10_openmp.sh    # perf flame graph (needs perf access)
```

The hybrid RTA driver (`src/hybrid/rta_hybrid.cpp`) sends the CPU fraction
of each batch to OpenMP and the rest to a streamed CUDA session at the same
time. `phase_hybrid_rta_bench` records the sweep in
`results/phase_hybrid_rta.csv`. The simulator's per-set reduction defaults
to `cub::DeviceSegmentedReduce`; the original kernel is available through
`SimulatorCudaReduction::CustomKernel`.
