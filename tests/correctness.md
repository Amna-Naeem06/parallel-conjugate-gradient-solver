# Correctness Testing

## Problem
Two-dimensional Poisson equation `-laplace(T) = f` on the unit square,
zero Dirichlet boundary conditions, five-point finite-difference stencil on an
N x N interior grid. Solved with the Conjugate Gradient method (matrix-free).

## Manufactured solution
A known field `u_exact` is chosen and the right-hand side is built with the
same discrete operator: `b = A * u_exact`. The exact discrete solution is then
`u_exact`, so the error of the computed `x` can be measured directly.

| Test | u_exact | Purpose |
|------|---------|---------|
| Random (default) | Pseudo-random values in [-1, 1], SplitMix64 hash of (seed, grid index), seed = 42 | Main test. Contains all frequencies, so CG needs many iterations. Used for all timings. |
| Sine (`--sine`) | `sin(pi x) * sin(pi y)` | Sanity check only. A single eigenvector of A, so CG converges in 1 iteration. |

Why the change from Phase 1: with the sine field CG finished in 1 iteration,
so the timings did not measure real solver work.

Why a hash instead of `std::mt19937`: every value depends only on the seed and
the global grid index, so the field is identical on every compiler and an MPI
rank or CUDA thread can generate its own part without generating the whole grid.

## Tolerance and limits
- Stopping test: `||r_k|| / ||b|| < 1e-8` (CG recurrence residual)
- Iteration limit: `10 * N` (default)

## Validation metrics
- Relative residual from the CG recurrence
- True residual `||b - A x|| / ||b||`, recomputed from scratch
- Relative error `||x - u_exact|| / ||u_exact||`
- Iteration count

## Acceptance criteria (sequential)
A run is accepted (`converged = Yes`) when:
1. CG reached the tolerance before the iteration limit, and
2. the true residual is below `1e-7` (10 x tolerance, allowing for rounding
   drift between the recurrence residual and the recomputed residual).

The relative error is reported but not used as a pass/fail test: it is bounded
by roughly (condition number) x (residual), and the condition number of A grows
like N^2, so the error grows with N (about 1e-7 at N = 64, about 1e-4 at N = 2048).

## Acceptance criteria (parallel versions vs sequential)
A parallel run passes when, for the same N and seed:
1. it is accepted by the rules above,
2. `|rel_error_parallel - rel_error_sequential| < 1e-6`, and
3. the iteration count matches the sequential count within ±2
   (summation order in parallel reductions changes rounding slightly).

## Reference results (sequential, random field, seed 42)

| Grid | CG iterations | True residual | Relative error |
|------|---------------|---------------|----------------|
| 16 x 16 | 50 | 8.08e-09 | 2.55e-08 |
| 32 x 32 | 93 | 7.70e-09 | 5.68e-08 |
| 64 x 64 | 173 | 9.11e-09 | 1.61e-07 |
| 128 x 128 | 324 | 9.79e-09 | 6.20e-07 |
| 256 x 256 | 576 | 9.96e-09 | 3.27e-06 |
| 512 x 512 | 1001 | 9.89e-09 | 6.54e-06 |
| 1024 x 1024 | 1383 | 1.00e-08 | 1.02e-04 |
| 2048 x 2048 | 1904 | 1.00e-08 | 2.39e-04 |

Iteration counts and errors depend on the numerical problem, not the machine,
so they should match (or be very close) on any x86-64 machine with the same
compiler flags. Timings are not listed here; see `results/`.
