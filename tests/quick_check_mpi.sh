#!/bin/bash
# ----------------------------------------------------------------------------
# Quick correctness check (under a minute): sequential vs MPI (std, sr) and
# hybrid MPI+OpenMP on small grids. Run from the project root:
#   ./tests/quick_check_mpi.sh
# N = 257 is included on purpose: it does not divide evenly by 2, 3 or 4,
# so the uneven row split is tested too.
# ----------------------------------------------------------------------------

set -u

MPIRUN="${MPIRUN:-mpirun}"
MPI_FLAGS="${MPI_FLAGS:---oversubscribe}"

g++ -O2 -std=c++17 src/sequential/main.cpp -o cg_solver || exit 1
mpicxx -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas src/mpi/main.cpp -o cg_mpi || exit 1
mpicxx -O2 -std=c++17 -fopenmp -Wall -Wextra src/mpi/main.cpp -o cg_hybrid || exit 1

SIZES="${SIZES:-64 128 257}"
fail=0

check() {   # $1 = CSV row from MPI build, $2 = ref iterations, $3 = ref error
    local it er conv
    it=$(echo "$1" | cut -d, -f7)
    er=$(echo "$1" | cut -d, -f12)
    conv=$(echo "$1" | cut -d, -f13)
    awk -v a="$it" -v b="$2" -v e="$er" -v f="$3" -v c="$conv" \
        'BEGIN { d = a - b; if (d < 0) d = -d; x = e - f; if (x < 0) x = -x;
                 print (c == "Yes" && d <= 2 && x < 1e-6) ? "PASS" : "FAIL" }'
}

printf "%-12s %5s %6s %8s %6s %14s  %s\n" "version" "N" "procs" "threads" "iter" "rel_error" "check"
for N in $SIZES; do
    ref=$(./cg_solver --csv "$N")
    ref_it=$(echo "$ref" | cut -d, -f5)
    ref_er=$(echo "$ref" | cut -d, -f9)
    printf "%-12s %5s %6s %8s %6s %14s  %s\n" "sequential" "$N" 1 1 "$ref_it" "$ref_er" "reference"

    for V in std sr; do
        for P in 1 2 3 4; do
            row=$($MPIRUN $MPI_FLAGS -np "$P" ./cg_mpi --csv --variant "$V" "$N")
            ok=$(check "$row" "$ref_it" "$ref_er"); [ "$ok" = "FAIL" ] && fail=1
            printf "%-12s %5s %6s %8s %6s %14s  %s\n" "mpi_$V" "$N" "$P" 1 \
                "$(echo "$row" | cut -d, -f7)" "$(echo "$row" | cut -d, -f12)" "$ok"
        done
        row=$(OMP_NUM_THREADS=2 $MPIRUN $MPI_FLAGS -np 2 ./cg_hybrid --csv --variant "$V" --threads 2 "$N")
        ok=$(check "$row" "$ref_it" "$ref_er"); [ "$ok" = "FAIL" ] && fail=1
        printf "%-12s %5s %6s %8s %6s %14s  %s\n" "hybrid_$V" "$N" 2 2 \
            "$(echo "$row" | cut -d, -f7)" "$(echo "$row" | cut -d, -f12)" "$ok"
    done
done

echo
if [ "$fail" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; exit 1; fi
