#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p results

cmake --build build --target \
    phase10_rta_throughput \
    phase10_sim_bench \
    phase10_sim_reduction_bench \
    phase10_rta_mapping_bench \
    phase_hybrid_rta_bench

./build/phase10_rta_throughput
./build/phase10_sim_bench --sets 10000 --trials 64 --tasks 16 \
    --equivalence-margin 0.0000001
./build/phase10_sim_reduction_bench --repeats 25
./build/phase10_rta_mapping_bench --sets 100000

# Hybrid CPU+GPU RTA sweep (gap phase B): default and passive OpenMP waiting.
./build/phase_hybrid_rta_bench --sizes 100000,10000000 --cpu-threads 12,11 \
    --repeats 5
OMP_WAIT_POLICY=passive ./build/phase_hybrid_rta_bench \
    --sizes 100000,10000000 --cpu-threads 12,11 --repeats 5 --append
