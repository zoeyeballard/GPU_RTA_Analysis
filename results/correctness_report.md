# Correctness Gate Report

## Gate outcome

**Cleared under the I2 interpretation explicitly approved by the user.** I1,
I3, I4, and I5 pass for the recorded test conditions. I2 passes under the
revised interpretation described below; the incompatible original per-task
first-job claim is not asserted.

The coverage figures in this report are recorded by passing tests in
[`correctness_evidence.csv`](./correctness_evidence.csv). `total_set_checks`
counts a set once for every tested configuration cell; it is not the number
of unique generated sets across all cells.

## Invariant results

| Invariant | Status | Evidence |
|---|---|---|
| I1 — exact CPU/GPU RTA agreement | **PASS** | CPU Liu–Layland check: `250000 × 4 = 1000000` generated sets, with task counts `4;8;16;32` at utilization `0.50`. CUDA thread-per-set `--full`: `200000 × 6 = 1200000` sets, `32` tasks, utilizations `0.50;0.60;0.70;0.80;0.90;1.00`. Phase 5 variants: `20000 × 54 = 1080000` set/config checks across task counts `4;16;32`, utilizations `0.50;0.80;1.00`, mappings, binning, and streams. |
| I2 — WCET/RTA check | **PASS WITH REVISED INTERPRETATION** | `66667 × 3 = 200001` sets; `16` tasks; utilizations `0.50;0.80;1.00`. For passing tasks, the first-job response matched RTA. For RTA-unschedulable sets, the WCET horizon contained a deadline miss. |
| I3 — no stochastic misses in RTA-schedulable sets | **PASS** | CPU: `20000 × 9 = 180000` set/model/config checks, `64` trials each, `16` tasks, three utilization values, and uniform/lognormal/empirical models. GPU: `100000 × 18 = 1800000` set/mapping/model/config checks, `4` trials each, `16` tasks, and both CUDA mappings. |
| I4 — GPU simulation equals CPU simulation | **PASS FOR RECORDED CONDITIONS** | `100000 × 18 = 1800000` set/mapping/model/config comparisons, `4` trials each, `16` tasks, utilizations `0.50;0.80;1.00`, all three execution models, and both CUDA mappings. A separate `1000 × 3 = 3000` check verified `64` trials for warp-per-set, thread-per-trial, and event-estimate binning. |
| I5 — reproducibility across execution configurations | **PASS FOR EXPOSED CONFIGURATIONS** | Generator output matched across `1` and `4` OpenMP threads (`20000 × 1 = 20000` sets). CUDA RTA matched across `5` block sizes (`1000 × 5 = 5000` sets); Phase 5 variants matched with streams on/off (`20000 × 54 = 1080000` set/config checks); simulator outputs matched across `7` CPU-thread/CUDA-mapping/block-size comparisons (`1000 × 7 = 7000` sets). The simulator exposes no chunk-size parameter; stream toggling is tested for Phase 5 RTA. |

## I2 interpretation change

The initial specification requires each RTA-failing task's first WCET job to
miss, while also requiring abort-at-deadline behavior. Those conditions can
conflict: a higher-priority job may miss and be discarded, allowing a lower
priority task to complete before its deadline even though non-aborting RTA
reports that task as failing.

Following the user's explicit direction, I2 was revised: passing tasks must
match RTA response times on their first WCET job, and an RTA-unschedulable set
must produce at least one deadline miss during the WCET horizon. The simulator
keeps abort-at-deadline semantics. Therefore, the original per-failing-task
first-job requirement is **not claimed as satisfied**.

## Remaining gaps and limitations

- These I5 checks cover the currently exposed execution options. The simulator
  has no configurable chunk size; Phase 5 stream on/off is the available
  transfer/chunking comparison.
- I4 has been checked with the recorded trial counts in the evidence CSV; it
  does not establish parity for every possible trial count or configuration.
- The empirical latency input is a synthetic stand-in, not measured latency
  data; see [`data/README.md`](../data/README.md).
- The CUDA resource report showed zero spill loads/stores, but recorded
  nonzero stack frames for the simulator kernels; this is not evidence that
  their local state has zero local-memory cost.

## Gate decision

Phase 8 is **cleared** under the user's approved revised I2 interpretation.
The original specification's per-failing-task first-job claim remains
incompatible with abort-at-deadline behavior and is documented above.
