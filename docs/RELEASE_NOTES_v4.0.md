# v4.0-final — Parallel Conjugate Gradient Solver (CS426 final submission)

Matrix-free CG solver for the 2D Poisson equation with four implementations:

- Sequential baseline (`src/sequential/main.cpp`)
- OpenMP v1 basic and v2 fused (`src/openmp/main.cpp`)
- MPI with standard and single-reduction CG (`src/mpi/main.cpp`, build `cg_mpi`)
- Hybrid MPI + OpenMP (same source with `-fopenmp`, build `cg_hybrid`)

Live demo (sequential vs all parallel versions, measured speedup):

    ./demo.sh 1024

Correctness: 93/93 parallel configurations match the sequential result.
Best measured: N = 2048 58.3 s -> 25.2 s (MPI, 4 processes); N = 512 5.05x (hybrid 2 x 5).

Final report: `docs/PDC_Final_Report.pdf`. Raw data: `results/`.
