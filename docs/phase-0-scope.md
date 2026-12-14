# Project Scope (Phase 0, updated at final submission)

## Problem

Steady-state temperature on a square plate: the 2D Poisson equation
`-laplace(T) = f` on the unit square with zero Dirichlet boundaries,
discretised with the five-point stencil on an N x N interior grid
(N^2 unknowns, sparse symmetric positive definite system Ax = b).

Solver: matrix-free Conjugate Gradient (CG), tolerance 1e-8 on the
relative residual, iteration limit 10 N.

## Why this problem

- Listed category in the course guidelines (sparse linear algebra / iterative solvers).
- Sequential runtime in the seconds-to-minutes range (1.5 s at N = 512, 58 s at N = 2048).
- Real parallel challenges: neighbour (halo) data in the stencil and two global
  reductions per iteration, which act as synchronisation points.

## Parallel versions (final)

| Paradigm | Source | Phase |
|----------|--------|-------|
| Sequential baseline | `src/sequential/main.cpp` | 1 |
| OpenMP v1 (basic) and v2 (fused single region) | `src/openmp/main.cpp` | 2 |
| MPI, 1D row decomposition, standard and single-reduction CG | `src/mpi/main.cpp` | 3 |
| Hybrid MPI + OpenMP (same source with `-fopenmp`) | `src/mpi/main.cpp` | 3 |

Out of scope: CUDA (no NVIDIA GPU on the team laptop) and 2D decomposition.

## Hardware

Lenovo ThinkPad E15, Intel Core i5-1235U (2 performance + 8 efficiency cores,
12 threads), 16 GB RAM, Ubuntu 24.04.

## Release tags

| Tag | Content |
|-----|---------|
| v0.1.0-phase0 | Scope, team, ethics declaration |
| v1.0-phase1 | Sequential baseline |
| v2.0-phase2 | OpenMP implementation and results |
| v3.0-phase3 | MPI and hybrid implementation, strong and weak scaling |
| v4.0-final | Final report, live demo script, run instructions |
