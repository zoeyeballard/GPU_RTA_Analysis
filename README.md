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

## Code walkthrough

Start here if you are new to the repository:

1. **What a task and task set look like:** [src/common/task_types.hpp](src/common/task_types.hpp)
   defines `Task`, `TaskSet`, and `Batch`. The `to_task_major` and
   `to_set_major` helpers flatten arrays of task sets for GPU kernels.
2. **The serial algorithm:** [src/cpu/rta.cpp](src/cpu/rta.cpp) is the clearest
   implementation of fixed-point response-time analysis. Read `rta_task`
   first, then `rta_set`, then `rta_batch`.
3. **The CPU parallel version:** [src/cpu/rta_openmp.cpp](src/cpu/rta_openmp.cpp)
   and [src/sim/simulator_openmp.cpp](src/sim/simulator_openmp.cpp) show
   OpenMP's `parallel for`. One set or one simulation is assigned to each
   OpenMP iteration.
4. **The first CUDA RTA mapping:** [src/cuda/rta_cuda.cu](src/cuda/rta_cuda.cu)
   shows the thread-per-set approach. A CUDA thread calculates one complete
   task set; `blockIdx.x`, `blockDim.x`, and `threadIdx.x` turn a thread
   number into a set number.
5. **The warp mapping:** [src/cuda/rta_phase5.cu](src/cuda/rta_phase5.cu) puts
   one task on each lane of a warp (32 threads) for each task set. Ballot
   masks record failures and shuffles add the task iteration counts.
6. **Overlapping CUDA work:** [src/cuda/rta_gpu_session.cu](src/cuda/rta_gpu_session.cu)
   uses pinned host memory, CUDA streams, asynchronous copies, sub-chunks,
   and events. It is the most explicit example of hiding data-transfer cost.
7. **Overlapping CPU and GPU work:** [src/hybrid/rta_hybrid.cpp](src/hybrid/rta_hybrid.cpp)
   divides a batch, runs OpenMP on a CPU share, and starts the CUDA session
   on another C++ thread.
8. **The simulator:** [src/sim/simulator.cpp](src/sim/simulator.cpp) is the
   serial event simulation. [src/cuda/simulator_cuda.cu](src/cuda/simulator_cuda.cu)
   has thread-per-trial and warp-per-set GPU variants.
9. **The reduction:** [src/cuda/trial_reduction.cu](src/cuda/trial_reduction.cu)
   compares a hand-written CUDA reduction with CUB segmented reduction.

### CUDA vocabulary used here

- **Host**: the CPU and normal C++ memory.
- **Device**: the GPU and GPU memory.
- **Block**: a group of threads that execute together.
- **Warp**: 32 threads within a block that execute in lockstep.
- **Grid**: all blocks launched for a kernel.
- **`blockIdx.x`, `blockDim.x`, `threadIdx.x`**: map a CUDA thread to an array
  index. The usual formula is
  `index = blockIdx.x * blockDim.x + threadIdx.x`.
- **Stream**: an ordered queue of copies and kernel work on the GPU.
  Operations in different streams may overlap.
- **Pinned host memory**: page-locked CPU memory that allows faster and
  asynchronous host/device copies.
- **CUB**: NVIDIA's CUDA primitives library; here it performs segmented
  reductions over the trial results.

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
