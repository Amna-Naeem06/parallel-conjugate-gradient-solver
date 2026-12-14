#!/bin/bash
# ----------------------------------------------------------------------------
# LIVE DEMONSTRATION: sequential baseline vs every parallel version,
# same grid, same hardware, same session. Prints time, correctness and
# measured speedup in one table.
#
# Usage (from the project root):
#   ./demo.sh            # N = 1024  (about 30 s in total)
#   ./demo.sh 2048       # N = 2048  (about 2.5 min)
#   ./demo.sh 512        # cache-sized case where hybrid 2 x 5 shines
#
# Settings (environment variables):
#   THREADS=4  PROCS=4  HYBRID=2x2   parallel configurations
#   PIN=1      pin the sequential run to core 0 (taskset), like MPI's --bind-to core
#   MPI_FLAGS="--oversubscribe"      extra mpirun flags if needed
# ----------------------------------------------------------------------------

set -u
N="${1:-1024}"
THREADS="${THREADS:-4}"
PROCS="${PROCS:-4}"
HYBRID="${HYBRID:-2x2}"
PIN="${PIN:-0}"
MPI_FLAGS="${MPI_FLAGS:-}"
HP=${HYBRID%x*}; HT=${HYBRID#*x}
export OMP_PROC_BIND=close OMP_PLACES=cores

echo "Building all versions..."
g++ -O2 -std=c++17 src/sequential/main.cpp -o cg_solver || exit 1
g++ -O2 -std=c++17 -fopenmp src/openmp/main.cpp -o cg_omp || exit 1
mpicxx -O2 -std=c++17 -Wno-unknown-pragmas src/mpi/main.cpp -o cg_mpi || exit 1
mpicxx -O2 -std=c++17 -fopenmp src/mpi/main.cpp -o cg_hybrid || exit 1

echo
echo "Machine : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"
echo "Grid    : ${N} x ${N}  ($((N * N)) unknowns), random field seed 42, tolerance 1e-8"
echo "Date    : $(date)"
echo

SEQ_CMD="./cg_solver"
[ "$PIN" = "1" ] && SEQ_CMD="taskset -c 0 ./cg_solver"

echo "[1/4] Sequential baseline ..."
seq=$($SEQ_CMD --csv "$N")
echo "[2/4] OpenMP v2, ${THREADS} threads ..."
omp=$(./cg_omp --csv --variant v2 --threads "$THREADS" "$N")
echo "[3/4] MPI std, ${PROCS} processes ..."
mpi=$(mpirun $MPI_FLAGS --bind-to core --map-by core -np "$PROCS" ./cg_mpi --csv --variant std "$N")
echo "[4/4] Hybrid MPI+OpenMP, ${HP} processes x ${HT} threads ..."
hyb=$(OMP_NUM_THREADS="$HT" mpirun $MPI_FLAGS --map-by "slot:PE=${HT}" --bind-to core \
      -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -np "$HP" ./cg_hybrid --csv --threads "$HT" "$N")

# CSV columns: sequential/OpenMP -> iter=5 time=6 error=9 ; MPI/hybrid -> iter=7 time=8 error=12
t_seq=$(echo "$seq" | cut -d, -f6); i_seq=$(echo "$seq" | cut -d, -f5); e_seq=$(echo "$seq" | cut -d, -f9)

line() {   # name config time iter error
    awk -v n="$1" -v c="$2" -v t="$3" -v i="$4" -v e="$5" -v ts="$t_seq" -v is="$i_seq" -v es="$e_seq" 'BEGIN {
        d = e - es; if (d < 0) d = -d; di = i - is; if (di < 0) di = -di;
        ok = (di <= 2 && d < 1e-6) ? "PASS" : "FAIL";
        printf "%-22s %-14s %10.3f %8d %14.6e %9.2fx   %s\n", n, c, t, i, e, ts / t, ok }'
}

echo
echo "=============================================================================================="
printf "%-22s %-14s %10s %8s %14s %10s   %s\n" "Version" "Config" "Time (s)" "Iter" "Rel. error" "Speedup" "vs seq"
echo "----------------------------------------------------------------------------------------------"
line "Sequential baseline" "$([ "$PIN" = "1" ] && echo "1 core pinned" || echo "1 core")" "$t_seq" "$i_seq" "$e_seq"
line "OpenMP v2 (fused)" "${THREADS} threads" "$(echo "$omp" | cut -d, -f6)" "$(echo "$omp" | cut -d, -f5)" "$(echo "$omp" | cut -d, -f9)"
line "MPI std" "${PROCS} procs" "$(echo "$mpi" | cut -d, -f8)" "$(echo "$mpi" | cut -d, -f7)" "$(echo "$mpi" | cut -d, -f12)"
line "Hybrid MPI+OpenMP" "${HP}x${HT}" "$(echo "$hyb" | cut -d, -f8)" "$(echo "$hyb" | cut -d, -f7)" "$(echo "$hyb" | cut -d, -f12)"
echo "=============================================================================================="
echo "Speedup = T_sequential / T_version, measured now on this machine."
echo "vs seq  = PASS when iterations match within 2 and |error difference| < 1e-6."
