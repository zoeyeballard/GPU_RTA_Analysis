#!/usr/bin/env bash
# Nsight Compute metrics per kernel variant. Requires GPU performance-counter
# access (see OUTSTANDING.md). Each variant is profiled in its own ncu run,
# selected by the NVTX label the benchmarks push around it
# (--nvtx-include "<label>]" = kernels whose innermost push/pop range is the
# label, so CUB/Thrust helper kernels in nested CCCL ranges are excluded).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p results/profiling/ncu
cmake --build build --target phase10_rta_mapping_bench phase10_sim_bench \
    phase10_kernel_occupancy

ncu_bin="${NCU:-ncu}"
metrics="sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__sass_average_branch_targets_threads_uniform.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__block_size"
status_file="results/profiling/phase10_ncu_status.csv"
printf 'application,variant,exit_status,status,output_csv,stderr_log\n' \
    > "$status_file"

run_variant() {
    local app="$1" variant="$2"
    shift 2
    local base="results/profiling/ncu/${variant}"
    local csv="${base}.csv" error_log="${base}.stderr.log"
    local status=0
    if "$ncu_bin" --force-overwrite --csv --kernel-name-base function \
        --nvtx --nvtx-include "${variant}]" \
        --metrics "$metrics" "$@" >"$csv" 2>"$error_log"; then
        status=0
    else
        status=$?
    fi
    local state
    if grep -q 'ERR_NVGPUCTRPERM' "$csv" "$error_log"; then
        state=ERR_NVGPUCTRPERM
    elif grep -q 'No kernels were profiled' "$csv" "$error_log"; then
        state=no-kernels-profiled
    elif [[ "$status" -eq 0 ]]; then
        state=completed
    else
        state=failed
    fi
    printf '%s,%s,%s,%s,%s,%s\n' "$app" "$variant" "$status" "$state" \
        "$csv" "$error_log" >> "$status_file"
}

rta_cmd=(./build/phase10_rta_mapping_bench --sets 100000
    --output results/profiling/ncu/rta_bench_out.csv
    --divergence-output results/profiling/ncu/rta_divergence_out.csv)
run_variant rta ncu_rta_thread-per-set_none_streams-off "${rta_cmd[@]}"
for binning in none proxy oracle; do
    for streams in off on; do
        run_variant rta "ncu_rta_warp-per-set_${binning}_streams-${streams}" \
            "${rta_cmd[@]}"
    done
done

sim_cmd=(./build/phase10_sim_bench --sets 1000 --trials 64 --tasks 16
    --output results/profiling/ncu/sim_bench_out.csv
    --divergence-output results/profiling/ncu/sim_divergence_out.csv
    --rng-output results/profiling/ncu/sim_rng_out.csv)
for mapping in thread-per-trial warp-per-set; do
    for binning in none event-estimate oracle-event-count; do
        run_variant simulator \
            "ncu_sim_${mapping}_${binning}_counter-based_cub-segmented" \
            "${sim_cmd[@]}"
    done
done

./build/phase10_kernel_occupancy
python3 scripts/summarize_phase10_ncu.py
python3 scripts/summarize_phase10_divergence.py
