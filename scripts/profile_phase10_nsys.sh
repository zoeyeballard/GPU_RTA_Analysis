#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p results/profiling
cmake --build build --target phase10_rta_mapping_bench phase10_sim_bench \
    phase_hybrid_rta_bench

# The packaged nsys (2023.4.4, Ubuntu nsight-systems) cannot locate its
# QdstrmImporter, so `nsys profile` leaves only a .qdstrm. The importer is
# installed under host-linux-x64; when nsys does not produce a .nsys-rep,
# run the importer directly. Override with NSYS_QDSTRM_IMPORTER=/path.
find_importer() {
    if [[ -n "${NSYS_QDSTRM_IMPORTER:-}" ]]; then
        printf '%s\n' "$NSYS_QDSTRM_IMPORTER"
        return
    fi
    local nsys_dir
    nsys_dir="$(dirname "$(readlink -f "$(command -v nsys)")")"
    local candidate
    for candidate in \
        "$nsys_dir/../host-linux-x64/QdstrmImporter" \
        /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
}
importer="$(find_importer)"

status_file="results/profiling/phase10_nsys_status.csv"
printf 'application,profile_exit_status,report_status,trace_file,report_file,log\n' \
    > "$status_file"

profile_one() {
    local name="$1"
    shift
    local prefix="results/profiling/phase10_${name}_nsys"
    local log="results/profiling/phase10_${name}_nsys.log"
    local report="${prefix}.nsys-rep"
    local trace="${prefix}.qdstrm"
    local profile_status=0
    rm -f "$report" "${prefix}.sqlite" "$trace"
    if nsys profile --force-overwrite=true --sample=none \
        --trace=cuda,nvtx,osrt --stats=false --output "$prefix" \
        "$@" >"$log" 2>&1; then
        profile_status=0
    else
        profile_status=$?
    fi

    local import_note=""
    if [[ ! -f "$report" && -f "$trace" && -n "$importer" ]]; then
        "$importer" -i "$trace" >>"$log" 2>&1 || true
        import_note="-direct-importer"
    fi

    if [[ -f "$report" ]]; then
        if nsys stats --force-export=true \
            --report cuda_gpu_trace,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_pushpop_trace \
            --format csv --output "$prefix" "$report" >>"$log" 2>&1; then
            printf '%s,%s,imported%s,%s,%s,%s\n' \
                "$name" "$profile_status" "$import_note" "$trace" "$report" \
                "$log" >> "$status_file"
        else
            printf '%s,%s,stats-failed,%s,%s,%s\n' \
                "$name" "$profile_status" "$trace" "$report" "$log" \
                >> "$status_file"
        fi
    elif grep -qi 'importer binary and its dependencies were not found' "$log"; then
        printf '%s,%s,importer-unavailable,%s,,%s\n' \
            "$name" "$profile_status" "$trace" "$log" >> "$status_file"
    else
        printf '%s,%s,report-not-produced,%s,,%s\n' \
            "$name" "$profile_status" "$trace" "$log" >> "$status_file"
    fi
}

profile_one rta \
    ./build/phase10_rta_mapping_bench --sets 2000 \
    --output results/profiling/phase10_rta_profile.csv \
    --divergence-output results/profiling/phase10_rta_profile_divergence.csv

profile_one sim \
    ./build/phase10_sim_bench --sets 512 --trials 8 --tasks 8 \
    --output results/profiling/phase10_sim_profile.csv \
    --divergence-output results/profiling/phase10_sim_profile_divergence.csv \
    --rng-output results/profiling/phase10_sim_profile_rng.csv

# Streamed GPU-only (f=0) and hybrid (f=0.1) RTA on 1M sets (20 chunks).
OMP_WAIT_POLICY=passive profile_one hybrid \
    ./build/phase_hybrid_rta_bench --sizes 1000000 --cpu-fractions 0,0.1 \
    --cpu-threads 12 --repeats 1 \
    --output results/profiling/phase_hybrid_nsys_bench.csv

python3 scripts/summarize_nsys_overlap.py
