Task: add explanatory comments to this repo so a student who is new to CUDA
can read the code top to bottom and understand what is happening and why.
This is a comments-only change. Do not change behavior.

Hard rules
- Change comments only. No renamed variables, no reformatting, no moved
  code, no new functions, no changed includes or build flags.
- Prove it. Before editing, save a comment-stripped copy of each file you
  will touch (for example: cpp -fpreprocessed -P file > /tmp/before/file).
  After editing, strip again and diff. The diffs must be empty. Then run the
  existing build and the fast tests (rng, layout, generator, rta, sim, and
  the CUDA RTA/simulator tests if a GPU is available). Report anything you
  could not run.
- Do not commit, push, or change permissions.
- Never state a number in a comment unless it comes from a file in
  results/, data/ or REPORT.md, and say which one. If a claim about why
  something is fast or slow was not profiled, write "likely" or "inferred,
  not profiled". Nsight Compute counters are blocked, so achieved occupancy
  and warp efficiency are not measured.

Voice and style
- Write like a patient TA who has read the code, not like documentation.
  Plain sentences, first person plural is fine ("here we..."). No emoji, no
  headings inside comments, no filler like "this function is responsible
  for", "robust", "leverage", "seamless".
- Explain WHY and the parallel mapping, not WHAT. Do not narrate lines that
  are obvious (++i, a null check). Skip those.
- Where a loop or index is tricky, add a tiny worked example with small
  numbers, e.g. "set 5 of 100: at = i*100 + 5, so thread 6 reads the very
  next address and the warp's 32 loads merge into one transaction".
- Every kernel gets a short block comment before it answering four
  questions: what does one thread (or one warp) own, what does it read and
  write, where could threads in a warp wait on each other (divergence), and
  what is the memory access pattern (coalesced or not, and why).
- Keep each comment to 1-4 lines unless it is a kernel header. Put a
  one-line "Why:" on non-obvious design choices (counter-based RNG, pinned
  memory, two streams, Thrust sort for binning, MAX_TASKS = 32).

Read and comment in this order, so each file builds on the last:
1. src/common/rng.hpp - why the RNG has no state, what each argument of
   rng_key is for, and how that makes CPU and GPU results bit-identical.
2. src/common/task_types.hpp - task-major vs set-major layout, with the
   index formulas and which kernel uses which and why.
3. src/common/generator.cpp - UUniFast in plain words, period and deadline
   choice, why sorting by period gives rate-monotonic priority, and why the
   OpenMP loop is safe.
4. src/cpu/rta.cpp - the response-time recurrence R = C + sum(ceil(R/Tj)*Cj),
   when it stops, and what the iteration count is used for later.
5. src/cuda/rta_cuda.cu - thread-per-set mapping, why adjacent threads read
   adjacent addresses, the host-side flow (pin, copy in, launch, copy out,
   events), and what the `full` flag is for.
6. src/cuda/rta_phase5.cu - warp-per-set mapping (lane = task), why lane 31
   works harder than lane 0, __ballot_sync for failures, __shfl_down_sync
   for summing iterations, the Thrust sort for binning, proxy vs oracle
   binning, and the two streams.
7. src/sim/simulator.cpp and src/cuda/simulator_cuda.cu - the event loop in
   steps (advance time, retire finished job, abort jobs past deadline,
   release jobs and sample actual run time, pick highest priority, jump to
   next event), the quantile-table sampling, thread-per-trial vs
   warp-per-set mapping (lane l runs trials l, l+32, ...), and why warp
   divergence happens here.
8. The trial reduction code: the custom reduce_trials_kernel in
   simulator_cuda.cu and src/cuda/trial_reduction.cu (the cub::
   DeviceSegmentedReduce call). Explain what a segment is here (one set's
   trials, offsets at set*trials), the two-call temp-storage pattern, why
   the custom thread-per-set loop is uncoalesced at large trial counts
   (mark this as inferred, not profiled), and the measured crossover from
   data/phase10_sim_reduction_bench.csv: CUB wins at 64 trials, the custom
   kernel wins at 4.
9. src/cpu/rta_openmp.cpp, src/sim/simulator_openmp.cpp and the hybrid driver
   (src/hybrid/rta_hybrid.cpp, src/cuda/rta_gpu_session.cu) - what runs on
   which device, what the fraction f means, and why GPU-only still won.

Skip src/opencl/, src/visualization/, bench/ and tests/ unless a test is
the only place a concept is demonstrated.

When done, reply with: files touched, the empty-diff check result, which
tests ran and passed, and any place where you were unsure what the code
intends (list file and line, do not guess in the comment).