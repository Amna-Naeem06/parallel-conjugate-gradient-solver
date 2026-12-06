#!/bin/bash
# ----------------------------------------------------------------------------
# Quick correctness check (a few seconds): sequential vs OpenMP v1 / v2
# on small grids, several thread counts. Run from the project root:
#   ./tests/quick_check.sh
# ----------------------------------------------------------------------------

set -u

g++ -O2 -std=c++17 -Wall -Wextra -pedantic src/sequential/main.cpp -o cg_solver || exit 1
g++ -O2 -std=c++17 -fopenmp -Wall -Wextra -pedantic src/openmp/main.cpp -o cg_omp || exit 1

SIZES="${SIZES:-64 128 256}"
THREADS="${THREADS:-1 2 4 8}"

fail=0
printf "%-10s %5s %4s %7s %14s %14s  %s\n" "version" "N" "thr" "iter" "true_res" "rel_error" "check"

for N in $SIZES; do
    ref=$(./cg_solver --csv "$N")
    ref_iter=$(echo "$ref" | cut -d, -f5)
    ref_err=$(echo "$ref" | cut -d, -f9)
    printf "%-10s %5s %4s %7s %14s %14s  %s\n" "sequential" "$N" 1 "$ref_iter" \
        "$(echo "$ref" | cut -d, -f8)" "$ref_err" "reference"

    for V in v1 v2; do
        for T in $THREADS; do
            row=$(./cg_omp --csv --variant "$V" --threads "$T" "$N")
            it=$(echo "$row" | cut -d, -f5)
            tr=$(echo "$row" | cut -d, -f8)
            er=$(echo "$row" | cut -d, -f9)
            conv=$(echo "$row" | cut -d, -f10)
            # PASS: converged, iterations within +-2, |error difference| < 1e-6
            ok=$(awk -v a="$it" -v b="$ref_iter" -v e="$er" -v f="$ref_err" -v c="$conv" \
                'BEGIN { d = a - b; if (d < 0) d = -d; x = e - f; if (x < 0) x = -x;
                         print (c == "Yes" && d <= 2 && x < 1e-6) ? "PASS" : "FAIL" }')
            [ "$ok" = "FAIL" ] && fail=1
            printf "%-10s %5s %4s %7s %14s %14s  %s\n" "omp_$V" "$N" "$T" "$it" "$tr" "$er" "$ok"
        done
    done
done

echo
if [ "$fail" -eq 0 ]; then
    echo "ALL CHECKS PASSED"
else
    echo "SOME CHECKS FAILED"
    exit 1
fi
