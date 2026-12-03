# Parallel Conjugate Gradient Solver

A matrix-free Conjugate Gradient (CG) solver for the steady-state temperature
distribution on a square metal plate (2D Poisson equation, zero Dirichlet
boundaries, five-point finite-difference stencil).

Course: CS426 – Parallel and Distributed Computing

## Repository layout

```
src/sequential/main.cpp      sequential baseline (reference for correctness and timing)
benchmarks/benchmark.sh      runs the baseline benchmark, writes results/baseline_results.csv
benchmarks/analyze.py        median times (T_seq), summary CSV and plot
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

## Planned parallel versions

| Phase | Version |
|-------|---------|
| 2 | OpenMP (basic + fused-region variant) |
| 3 | MPI 1D row decomposition, CUDA (Google Colab) |
| Optional | Hybrid MPI + OpenMP, MPI 2D |

See `docs/parallelization_plan.md`.
