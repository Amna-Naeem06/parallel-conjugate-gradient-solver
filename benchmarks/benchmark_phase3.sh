#!/bin/bash
# ----------------------------------------------------------------------------
# Phase 3 experimental campaign. Run from the project root:
#   ./benchmarks/benchmark_phase3.sh                 # all three parts (~45-60 min)
#   PARTS="strong" RUNS=1 ./benchmarks/benchmark_phase3.sh   # quick try
#
# Parts (PARTS, default "strong hybrid weak"):
#   strong  pure MPI, fixed N, P = 1..10 processes, variants std and sr
#           -> results/mpi_strong.csv
#   hybrid  MPI + OpenMP, fixed N, P x T configurations
#           -> results/hybrid_strong.csv
#   weak    work per worker kept constant: N = 512 * sqrt(P)
#           (1:512, 2:724, 4:1024, 8:1448), MPI std/sr and OpenMP v2
#           -> results/weak_mpi.csv, results/weak_omp.csv
#
# Settings (environment variables):
#   SIZES       strong/hybrid grid sizes       [512 1024 2048]
#   PROCS       MPI process counts             [1 2 4 6 8 10]
#   CONFIGS     hybrid PxT configurations      [2x2 2x4 2x5 4x2 5x2]
#   WEAK        weak-scaling P:N pairs         [1:512 2:724 4:1024 8:1448]
#   RUNS        repetitions per setting        [3]
#   MPIRUN      MPI launcher                   [mpirun]
#   MPI_FLAGS   extra launcher flags           [empty]
# ----------------------------------------------------------------------------

set -u

PARTS="${PARTS:-strong hybrid weak}"
SIZES="${SIZES:-512 1024 2048}"
PROCS="${PROCS:-1 2 4 6 8 10}"
CONFIGS="${CONFIGS:-2x2 2x4 2x5 4x2 5x2}"
WEAK="${WEAK:-1:512 2:724 4:1024 8:1448}"
RUNS="${RUNS:-3}"
MPIRUN="${MPIRUN:-mpirun}"
MPI_FLAGS="${MPI_FLAGS:-}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

mkdir -p results

echo "Compiling..."
mpicxx -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas src/mpi/main.cpp -o cg_mpi || exit 1
mpicxx -O2 -std=c++17 -fopenmp -Wall -Wextra src/mpi/main.cpp -o cg_hybrid || exit 1
g++ -O2 -std=c++17 -fopenmp -Wall -Wextra src/openmp/main.cpp -o cg_omp || exit 1

{
    echo "Date:          $(date)"
    echo "Host:          $(hostname)"
    echo "OS:            $(grep PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '\"')"
    echo "CPU:           $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"
    echo "Logical CPUs:  $(nproc)"
    echo "Memory:        $(free -h | awk '/Mem:/ {print $2}')"
    echo "Compiler:      $(mpicxx --version | head -n1)"
    echo "MPI:           $($MPIRUN --version 2>/dev/null | head -n1)"
    echo "Flags:         -O2 -std=c++17 (hybrid: + -fopenmp)"
    echo "MPI binding:   pure MPI: --bind-to core --map-by core ; hybrid: --map-by slot:PE=T --bind-to core"
    echo "OpenMP:        OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    echo "Parts:         $PARTS"
    echo "Sizes:         $SIZES"
    echo "Procs:         $PROCS"
    echo "Hybrid PxT:    $CONFIGS"
    echo "Weak P:N:      $WEAK"
    echo "Runs:          $RUNS per setting, interleaved (median used)"
} > results/system_info_phase3.txt

HEADER=$(./cg_mpi --csv-header)
case " $PARTS " in *" strong "*) echo "$HEADER" > results/mpi_strong.csv ;; esac
case " $PARTS " in *" hybrid "*) echo "$HEADER" > results/hybrid_strong.csv ;; esac
case " $PARTS " in *" weak "*)   echo "$HEADER" > results/weak_mpi.csv
                                 ./cg_omp --csv-header > results/weak_omp.csv ;; esac

run_mpi() {   # $1 = out file, $2 = procs, rest = solver arguments
    local out=$1 P=$2; shift 2
    if ! $MPIRUN $MPI_FLAGS --bind-to core --map-by core -np "$P" ./cg_mpi --csv "$@" >> "$out"; then
        echo "  WARNING: run failed or did not converge"
    fi
}

for run in $(seq 1 "$RUNS"); do

    case " $PARTS " in *" strong "*)
        for N in $SIZES; do
            for V in std sr; do
                for P in $PROCS; do
                    echo "run ${run}/${RUNS}  strong  N=${N}  mpi_${V}  P=${P}"
                    run_mpi results/mpi_strong.csv "$P" --variant "$V" "$N"
                done
            done
        done ;;
    esac

    case " $PARTS " in *" hybrid "*)
        for N in $SIZES; do
            for C in $CONFIGS; do
                P=${C%x*}; T=${C#*x}
                echo "run ${run}/${RUNS}  hybrid  N=${N}  ${P} procs x ${T} threads"
                if ! OMP_NUM_THREADS="$T" $MPIRUN $MPI_FLAGS --map-by "slot:PE=${T}" --bind-to core \
                        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
                        -np "$P" ./cg_hybrid --csv --variant std --threads "$T" "$N" >> results/hybrid_strong.csv; then
                    echo "  WARNING: run failed or did not converge"
                fi
            done
        done ;;
    esac

    case " $PARTS " in *" weak "*)
        for pair in $WEAK; do
            P=${pair%:*}; N=${pair#*:}
            for V in std sr; do
                echo "run ${run}/${RUNS}  weak  P=${P}  N=${N}  mpi_${V}"
                run_mpi results/weak_mpi.csv "$P" --variant "$V" "$N"
            done
            echo "run ${run}/${RUNS}  weak  T=${P}  N=${N}  omp_v2"
            ./cg_omp --csv --variant v2 --threads "$P" "$N" >> results/weak_omp.csv \
                || echo "  WARNING: run failed or did not converge"
        done ;;
    esac
done

echo
echo "Campaign completed. Now run:  python3 benchmarks/compare_phase3.py"
