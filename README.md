# Parallel Conjugate Gradient Solver

A matrix-free Conjugate Gradient (CG) solver for the steady-state temperature
distribution on a square metal plate (2D Poisson equation, zero Dirichlet
boundaries, five-point finite-difference stencil).

Course: CS426 – Parallel and Distributed Computing

## Quick start (final submission)

```
sudo apt install build-essential openmpi-bin libopenmpi-dev python3-matplotlib
git clone https://github.com/Amna-Naeem06/parallel-conjugate-gradient-solver
cd parallel-conjugate-gradient-solver
git checkout v4.0-final
./demo.sh 1024        # live demo: sequential vs OpenMP vs MPI vs hybrid, measured speedup (~30 s)
```

`./demo.sh` builds all four versions, runs them on the same grid in one session
and prints time, iterations, error, a PASS/FAIL check against the sequential
answer and the measured speedup. Options: `./demo.sh 2048`, `PIN=1` (pin the
sequential run to one core), `THREADS=4 PROCS=4 HYBRID=2x2` (configurations).

Final report: `docs/PDC_Final_Report.pdf`. Releases: `v1.0-phase1`, `v2.0-phase2`,
`v3.0-phase3`, `v4.0-final` (see `docs/phase-0-scope.md`).

Reproduce all experiments (about 1.5 hours in total):

```
./benchmarks/benchmark.sh      && python3 benchmarks/analyze.py         # sequential baseline
./benchmarks/benchmark_omp.sh  && python3 benchmarks/compare_omp.py     # OpenMP strong scaling
./benchmarks/benchmark_phase3.sh && python3 benchmarks/compare_phase3.py  # MPI, hybrid, weak scaling
```

## Repository layout

```
src/sequential/main.cpp      sequential baseline (reference for correctness and timing)
src/openmp/main.cpp          Phase 2: OpenMP solver, variants v1 (basic) and v2 (fused)
benchmarks/benchmark.sh      runs the baseline benchmark, writes results/baseline_results.csv
benchmarks/analyze.py        median times (T_seq), summary CSV and plot
benchmarks/benchmark_omp.sh  OpenMP strong-scaling benchmark, writes results/omp_results.csv
benchmarks/compare_omp.py    correctness vs sequential, speedup, efficiency, plots
tests/quick_check.sh         fast sequential vs OpenMP correctness check
src/mpi/main.cpp             Phase 3: MPI and hybrid MPI+OpenMP solver (one source, two builds)
tests/quick_check_mpi.sh     fast sequential vs MPI / hybrid correctness check
benchmarks/benchmark_phase3.sh  strong scaling (MPI, hybrid) and weak scaling campaign
benchmarks/compare_phase3.py    correctness, scaling tables, paradigm comparison, plots
results/                     current benchmark results
results/phase1_sine/         original Phase 1 results (sine test, kept for the record)
tests/correctness.md         test problem and acceptance criteria
docs/                        scope, parallelisation plan, ethics, contributions
```

## Requirements

- Ubuntu / Linux
- g++ with C++17
- Python 3 with Matplotlib (for the plots)

```
sudo apt update
sudo apt install git build-essential python3 python3-matplotlib -y
```

## Build

From the project root:

```
g++ -O2 -std=c++17 -Wall -Wextra -pedantic src/sequential/main.cpp -o cg_solver
```

## Run

```
./cg_solver 1024                 # formatted report, random test field
./cg_solver --csv 1024           # one CSV row (used by the benchmark)
./cg_solver --csv-header         # print the CSV column names
./cg_solver --sine 512           # old single-mode sine test (CG needs ~1 iteration)
./cg_solver --seed 7 1024        # different random field
./cg_solver --max-iter 500 1024  # custom iteration limit (default 10 * N)
```

Exit code: `0` = converged and validated, `2` = not converged, `1` = bad arguments.

CSV columns:

```
version,problem,N,threads,iterations,time_s,rel_residual,true_residual,rel_error,converged
```

## Test problem

A manufactured discrete problem: a known field `u_exact` is chosen and
`b = A * u_exact`, so the exact discrete solution is known and the error of
the computed `x` can be measured.

- **Default (random):** `u_exact` is a reproducible pseudo-random field in
  [-1, 1] (SplitMix64 hash of seed and grid index). It contains all
  frequencies, so CG needs many iterations (roughly 1–3 × N).
- **`--sine`:** `sin(pi x) sin(pi y)`. This is a single eigenvector of A, so
  CG converges in one iteration. Kept only as a quick sanity check.

Only the CG loop is timed (`std::chrono::steady_clock`); setup and validation
are excluded.

## Benchmark

```
./benchmarks/benchmark.sh                     # 512, 1024, 2048 x 5 runs
SIZES="512 1024" RUNS=3 ./benchmarks/benchmark.sh
python3 benchmarks/analyze.py
```

Outputs: `results/baseline_results.csv`, `results/baseline_summary.csv`,
`results/system_info.txt`, `results/sequential_performance.png`.

The median time of each size is the baseline `T_seq` used for speedup
`S(p) = T_seq / T_p` and efficiency `E(p) = S(p) / p`.

## Phase 2: OpenMP

Build:

```
g++ -O2 -std=c++17 -fopenmp -Wall -Wextra -pedantic src/openmp/main.cpp -o cg_omp
```

Run:

```
./cg_omp --variant v1 --threads 4 1024        # basic: one parallel for per kernel
./cg_omp --variant v2 --threads 4 1024        # fused: one parallel region per solve
./cg_omp --csv --variant v2 --threads 8 2048  # one CSV row
```

| Variant | Design |
|---------|--------|
| v1 basic | `#pragma omp parallel for schedule(static)` on every kernel, `reduction(+)` for dot products. 5 parallel regions per CG iteration. |
| v2 fused | One parallel region around the whole CG loop. Stencil fused with p.q, x/r update fused with r.r. Per-thread partial sums padded to 64 bytes (no false sharing), summed in fixed order (deterministic). 3 barriers per iteration. |

Test and benchmark (from the project root, sequential baseline must exist):

```
./tests/quick_check.sh                 # ~10 s, PASS/FAIL vs sequential
./benchmarks/benchmark_omp.sh          # full run: 3 sizes x 2 variants x 7 thread counts x 3 runs
python3 benchmarks/compare_omp.py      # correctness table, speedup, efficiency, plots
```

Thread pinning defaults to `OMP_PROC_BIND=close`, `OMP_PLACES=cores`.
Settings can be changed with environment variables, e.g.
`SIZES="1024" THREADS="1 2 4" RUNS=5 ./benchmarks/benchmark_omp.sh`.

## Phase 3: MPI and Hybrid MPI + OpenMP

Install MPI (Ubuntu): `sudo apt install openmpi-bin libopenmpi-dev`

Build (one source file, two binaries):

```
mpicxx -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas src/mpi/main.cpp -o cg_mpi
mpicxx -O2 -std=c++17 -fopenmp -Wall -Wextra src/mpi/main.cpp -o cg_hybrid
```

Run:

```
mpirun -np 4 ./cg_mpi --variant std 1024                        # standard CG, 2 Allreduce / iteration
mpirun -np 4 ./cg_mpi --variant sr 1024                         # single-reduction CG, 1 Allreduce / iteration
mpirun -np 2 --map-by slot:PE=4 ./cg_hybrid --threads 4 2048    # 2 processes x 4 threads
```

Design: 1D row-strip decomposition (first N mod P ranks get one extra row); one
ghost row above and below each strip filled by non-blocking halo exchange that is
overlapped with the interior rows of the stencil; `MPI_Allreduce` for the dot
products; each rank generates its own rows of the test field from the global index.
The CSV adds `procs`, `threads_per_proc`, `workers` and `comm_s` (time the slowest
rank waited in halo exchange and Allreduce).

Test and benchmark:

```
./tests/quick_check_mpi.sh               # < 1 min, PASS/FAIL vs sequential (P = 1..4, uneven split)
./benchmarks/benchmark_phase3.sh         # strong (MPI, hybrid) + weak scaling, ~45-60 min
python3 benchmarks/compare_phase3.py     # tables (results/phase3_tables.md) and plots
```

## Planned parallel versions

| Phase | Version |
|-------|---------|
| 2 | OpenMP (basic + fused-region variant) — done |
| 3 | MPI 1D row decomposition (standard and single-reduction CG) + hybrid MPI+OpenMP — done |
| Optional | CUDA (Google Colab), MPI 2D decomposition |

See `docs/parallelization_plan.md`.
