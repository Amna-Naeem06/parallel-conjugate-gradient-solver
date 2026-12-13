
# Refined Parallelization Plan (updated before Phase 2)

## 1. Problem Overview

We solve the two-dimensional Poisson equation with a matrix-free Conjugate
Gradient (CG) solver on an N x N interior grid.

Each CG iteration performs:
- one five-point stencil application `q = A p` (needs neighbour values)
- two dot products `p.q` and `r.r` (global reductions = synchronisation points)
- three vector updates `x += a p`, `r -= a q`, `p = r + b p` (fully independent)

## 2. Sequential Baseline (fixed before Phase 2)

| Change | Reason |
|--------|--------|
| Random manufactured test field (seed 42) instead of `sin(pi x) sin(pi y)` | The sine field is an eigenvector of A, so CG converged in 1 iteration and timings measured no real work. |
| Padded (N+2) x (N+2) grid with a zero ghost layer | Removes the boundary `if` checks from the stencil loop (fair, vectorisable baseline). The same ghost layer becomes the halo in MPI and simplifies CUDA indexing. |
| Iteration limit 10 x N | Random field needs roughly 1–3 x N iterations. |
| Grid sizes 512, 1024, 2048 | Sequential runtime now in the seconds-to-minutes range required by the guidelines. |
| Extra CSV columns (version, threads, true residual, ...) | One format for all versions, so results can be compared directly. |

Baseline `T_seq` = median of 5 runs of the **sequential program**
(not the OpenMP program with 1 thread). Both are reported; the difference
is the OpenMP overhead.

## 3. Scope and Priority (updated for Phase 3)

The guidelines require at least two paradigms and allow a substantial hybrid
to replace a pure paradigm. Final scope:

| Phase | Version | Status |
|-------|---------|--------|
| 2 | OpenMP v1 (basic) and v2 (fused regions) | Done |
| 3 | MPI 1D row decomposition, standard CG and single-reduction CG | Done |
| 3 | Hybrid MPI + OpenMP (same source, `-fopenmp` build) | Done |
| Optional | CUDA on Google Colab, MPI 2D decomposition | Not in scope |

Reason for dropping CUDA from the required scope: the team laptop has no
NVIDIA GPU, Colab sessions are time-limited and not reproducible for the
timing campaign, and the hybrid MPI + OpenMP version gives a second,
fully measurable multi-level design.

## 4. OpenMP Implementation (Phase 2)

### v1 – basic
- Grid rows divided among threads: `#pragma omp parallel for schedule(static)`
  on every loop (stencil, updates).
- `reduction(+:sum)` for the two dot products.
- One parallel region (fork/join) per loop, i.e. several per CG iteration.

### v2 – fused (our non-trivial design decision, CP5)
- One `#pragma omp parallel` region around the whole CG loop; threads are
  created once.
- `x` and `r` updates and the new `r.r` dot product are done in one loop
  (one pass over memory instead of two).
- Scalars `alpha` and `beta` are computed by one thread (`omp single`) or
  redundantly by every thread after the reduction.
- Goal: fewer barriers and fewer passes over memory. v1 and v2 are compared
  directly.

### Experiments
- Thread counts: 1, 2, 4, 6, 8, 10, 12.
- `OMP_PROC_BIND=close`, `OMP_PLACES=cores`; laptop on charger, other apps closed.
- Same grid sizes, seed and tolerance as the baseline.

### Expected non-ideal behaviour (to explain in the report)
- **Memory bandwidth:** the stencil and vector updates do very little
  arithmetic per byte loaded, so speedup should flatten once memory bandwidth
  is saturated.
- **Hybrid CPU (i5-1235U):** 2 performance cores + 8 efficiency cores
  (12 threads). With static scheduling, threads on efficiency cores finish
  later, so load is unbalanced.
- **Synchronisation:** two global reductions per iteration (Amdahl).
- **Turbo / thermal throttling** on a laptop adds timing noise (handled with
  medians).

## 5. MPI and Hybrid Implementation (Phase 3, `src/mpi/main.cpp`)

- 1D row strips: about N/P rows per rank; the first `N mod P` ranks get one
  extra row. Local array = (rows + 2) x (N + 2): one halo row above and below,
  zero ghost columns.
- Halo exchange: `MPI_Irecv` / `MPI_Isend` of one row (N doubles) to each
  neighbour, overlapped with the interior rows of the stencil; boundary rows
  are computed after `MPI_Waitall`. Top and bottom ranks use `MPI_PROC_NULL`,
  so their outer ghost row keeps the Dirichlet value 0.
- Reductions: `MPI_Allreduce`.
  - `--variant std`: standard CG, 2 Allreduce of 1 double per iteration.
  - `--variant sr`: single-reduction CG (Chronopoulos–Gear), r.r and w.r in
    ONE Allreduce of 2 doubles per iteration; needs two extra vectors (s, w)
    and more memory traffic per iteration (communication vs memory trade-off).
- Each rank generates its own rows of `u_exact` from the global index
  (hash-based generator, no broadcast).
- Hybrid: the same file compiled with `-fopenmp`; loops inside each rank use
  `#pragma omp parallel for` with reductions; only the master thread calls MPI
  (`MPI_THREAD_FUNNELED`). Launch: `mpirun --map-by slot:PE=T`.
- Instrumentation: `comm_s` = time the slowest rank waited in halo exchange
  and Allreduce, to separate communication from computation.
- Note: on one laptop MPI ranks communicate through shared memory, not a
  network, so communication costs are a lower bound for a real cluster.

## 6. CUDA Implementation (optional, not implemented)

- One GPU thread per interior grid point, 2D thread blocks.
- Kernels: stencil, vector updates, dot product.
- Dot product: block-level tree reduction in shared memory, **followed by a
  grid-level reduction** (second kernel or `atomicAdd`) to get one value.
- All vectors stay on the GPU for the whole solve. Copies:
  - start: `b` (and `u_exact`) host -> device;
  - **every iteration: one scalar (`r.r`) device -> host** for the
    convergence check (alternatively alpha/beta computed on the GPU and the
    check done every k iterations);
  - end: `x` device -> host.
- Colab GPU memory and session limits decide the largest N.

## 7. Performance Metrics

- Execution time (median of runs), iterations, time per iteration
- Speedup `S(p) = T_seq / T_p`, efficiency `E(p) = S(p) / p`
- Strong scaling (fixed N, more threads/processes)
- Weak scaling (Phase 3: N grows so work per thread/process stays constant)
- True residual and relative error vs sequential (correctness)
- Communication / synchronisation overhead where measurable

## 8. Correctness Rule for Parallel Versions

Same N and seed as sequential; pass when converged, true residual < 1e-7,
`|error_par - error_seq| < 1e-6`, and iteration count within ±2 of the
sequential count. See `tests/correctness.md`.
