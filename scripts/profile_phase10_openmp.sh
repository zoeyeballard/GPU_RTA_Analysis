#!/usr/bin/env bash
# CPU flame graph of the Phase 10 OpenMP RTA profile driver.
#
# Pipeline (Brendan Gregg's FlameGraph scripts):
#   perf record -F 99 -g -- <program>
#   perf script > out.perf
#   stackcollapse-perf.pl out.perf > out.folded
#   flamegraph.pl out.folded > out.svg
#
# The program is built in build-prof/ with frame pointers so that perf -g can
# walk complete user-space stacks (the -O3 build in build/ omits them and gives
# mostly [unknown] frames). Set FLAMEGRAPH_DIR to the FlameGraph checkout if
# stackcollapse-perf.pl and flamegraph.pl are not on PATH.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p results/profiling

prof_build="build-prof"
fp_flags="-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer"
cmake -S . -B "$prof_build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="$fp_flags" -DCMAKE_C_FLAGS="$fp_flags" \
    -DCMAKE_CUDA_FLAGS="-Xcompiler=-fno-omit-frame-pointer,-mno-omit-leaf-frame-pointer" \
    >/dev/null
cmake --build "$prof_build" --target phase10_openmp_profile

find_tool() {
    if [[ -n "${FLAMEGRAPH_DIR:-}" && -x "$FLAMEGRAPH_DIR/$1" ]]; then
        echo "$FLAMEGRAPH_DIR/$1"
    else
        command -v "$1" || true
    fi
}
stackcollapse="$(find_tool stackcollapse-perf.pl)"
flamegraph="$(find_tool flamegraph.pl)"

profile_data="results/profiling/phase10_openmp.perf.data"
profile_log="results/profiling/phase10_openmp_perf.log"
folded="results/profiling/phase10_openmp_perf.folded"
svg="results/profiling/phase10_openmp_flamegraph.svg"
status_file="results/profiling/phase10_perf_status.csv"

if perf record -F 99 -g -o "$profile_data" -- \
    "./$prof_build/phase10_openmp_profile" --sets 1000000 --tasks 16 \
    --repeats 5 --output results/profiling/phase10_openmp_profile.csv \
    2>"$profile_log"; then
    if [[ -n "$stackcollapse" && -n "$flamegraph" ]]; then
        perf script -i "$profile_data" 2>>"$profile_log" |
            "$stackcollapse" > "$folded"
        "$flamegraph" \
            --title "Phase 10 OpenMP RTA CPU flame graph" \
            --subtitle "perf record -F 99 -g, frame-pointer build; 1M sets x 16 tasks x 5 repeats" \
            "$folded" > "$svg"
        printf 'collector,exit_status,status,folded,output\nperf,0,completed,%s,%s\n' \
            "$folded" "$svg" > "$status_file"
        rm -f "$profile_data"
        python3 scripts/summarize_perf_folded.py \
            results/profiling/perf_flamegraph_summary.csv \
            "phase10_openmp=$folded"
        echo "Wrote $svg"
    else
        printf 'collector,exit_status,status,output\nperf,0,missing-FlameGraph-tools,%s\n' \
            "$profile_data" > "$status_file"
        echo "Set FLAMEGRAPH_DIR or put stackcollapse-perf.pl and flamegraph.pl on PATH."
    fi
else
    status=$?
    restriction="$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo unknown)"
    printf 'collector,exit_status,status,perf_event_paranoid,log\nperf,%s,blocked,%s,%s\n' \
        "$status" "$restriction" "$profile_log" > "$status_file"
    echo "perf sampling is blocked (perf_event_paranoid=$restriction); see $profile_log."
fi
