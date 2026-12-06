#!/bin/bash
# ----------------------------------------------------------------------------
# Phase 2 OpenMP benchmark (strong scaling: fixed N, more threads).
#
# Usage (from the project root):
#   ./benchmarks/benchmark_omp.sh
#   SIZES="512 1024" THREADS="1 2 4" RUNS=2 ./benchmarks/benchmark_omp.sh
#
# Settings (environment variables, defaults in brackets):
#   SIZES     grid sizes                 [512 1024 2048]
#   THREADS   thread counts              [1 2 4 6 8 10 12]
#   VARIANTS  OpenMP variants            [v1 v2]
#   RUNS      repetitions per setting    [3]
#   OMP_PROC_BIND / OMP_PLACES  thread pinning  [close / cores]
#
# Output:
#   results/omp_results.csv        one CSV row per run
#   results/system_info_omp.txt    hardware / compiler / OpenMP settings
#
# Needs the sequential baseline in results/baseline_results.csv
# (./benchmarks/benchmark.sh) before running compare_omp.py.
# ----------------------------------------------------------------------------

set -u

SIZES="${SIZES:-512 1024 2048}"
THREADS="${THREADS:-1 2 4 6 8 10 12}"
VARIANTS="${VARIANTS:-v1 v2}"
RUNS="${RUNS:-3}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

BIN="./cg_omp"
OUT="results/omp_results.csv"

mkdir -p results

echo "Compiling OpenMP solver..."
g++ -O2 -std=c++17 -fopenmp -Wall -Wextra -pedantic src/openmp/main.cpp -o "$BIN" || exit 1

{
    echo "Date:          $(date)"
    echo "Host:          $(hostname)"
    echo "OS:            $(grep PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '\"')"
    echo "CPU:           $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"
    echo "Logical CPUs:  $(nproc)"
    echo "Memory:        $(free -h | awk '/Mem:/ {print $2}')"
    echo "Compiler:      $(g++ --version | head -n1)"
    echo "Flags:         -O2 -std=c++17 -fopenmp"
    echo "OMP_PROC_BIND: $OMP_PROC_BIND"
    echo "OMP_PLACES:    $OMP_PLACES"
    echo "Sizes:         $SIZES"
    echo "Threads:       $THREADS"
    echo "Variants:      $VARIANTS"
    echo "Runs:          $RUNS per setting (median used)"
    echo "Order:         runs interleaved (run -> size -> variant -> threads)"
} > results/system_info_omp.txt

"$BIN" --csv-header > "$OUT"

# Runs are the OUTER loop: every setting is measured once, then again, ...
# so slow drift (heat, turbo, background load) is spread over all settings
# instead of hitting one setting only.
for run in $(seq 1 "$RUNS"); do
    for N in $SIZES; do
        for V in $VARIANTS; do
            for T in $THREADS; do
                echo "run ${run}/${RUNS}  N=${N}  ${V}  threads=${T}"
                if ! "$BIN" --csv --variant "$V" --threads "$T" "$N" >> "$OUT"; then
                    echo "  WARNING: run did not converge (row still recorded)"
                fi
            done
        done
    done
done

echo
echo "Benchmark completed -> $OUT"
echo "Now run:  python3 benchmarks/compare_omp.py"
