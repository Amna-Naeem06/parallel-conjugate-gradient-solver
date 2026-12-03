#!/bin/bash
# ----------------------------------------------------------------------------
# Sequential baseline benchmark.
#
# Usage (from the project root):
#   ./benchmarks/benchmark.sh                 # sizes 512 1024 2048, 5 runs each
#   SIZES="512 1024" RUNS=3 ./benchmarks/benchmark.sh
#
# Output:
#   results/baseline_results.csv   one CSV row per run
#   results/system_info.txt        hardware / compiler details (for the report)
# ----------------------------------------------------------------------------

set -u

SIZES="${SIZES:-512 1024 2048}"
RUNS="${RUNS:-5}"
BIN="./cg_solver"
OUT="results/baseline_results.csv"

mkdir -p results

# Always rebuild so the timings match the current source code.
echo "Compiling sequential solver..."
g++ -O2 -std=c++17 -Wall -Wextra -pedantic src/sequential/main.cpp -o "$BIN" || exit 1

# Record the environment (needed for reproducibility in the report).
{
    echo "Date:      $(date)"
    echo "Host:      $(hostname)"
    echo "OS:        $(grep PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '\"')"
    echo "CPU:       $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"
    echo "Cores:     $(nproc) logical"
    echo "Memory:    $(free -h | awk '/Mem:/ {print $2}')"
    echo "Compiler:  $(g++ --version | head -n1)"
    echo "Flags:     -O2 -std=c++17"
    echo "Sizes:     $SIZES"
    echo "Runs:      $RUNS per size (median used as T_seq)"
} > results/system_info.txt

"$BIN" --csv-header > "$OUT"

for N in $SIZES; do
    for run in $(seq 1 "$RUNS"); do
        echo "Grid ${N} x ${N}  run ${run}/${RUNS}"
        if ! "$BIN" --csv "$N" >> "$OUT"; then
            echo "  WARNING: run did not converge (row still recorded)"
        fi
    done
done

echo
echo "Benchmark completed -> $OUT"
echo "Now run:  python3 benchmarks/analyze.py"
