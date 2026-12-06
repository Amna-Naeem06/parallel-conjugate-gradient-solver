// ============================================================================
//  CS426 - Parallel and Distributed Computing
//  Phase 2: OpenMP (shared-memory) Conjugate Gradient solver.
//
//  Same problem, grid layout, test field, tolerance and validation as the
//  sequential baseline (src/sequential/main.cpp), so results can be compared
//  point by point.
//
//  Two variants (choose with --variant):
//
//  v1  "basic"  - every kernel (stencil, dot product, vector update) gets its
//                 own  #pragma omp parallel for. The CG loop itself is serial.
//                 5 parallel regions (fork/join + barrier) per CG iteration.
//
//  v2  "fused"  - ONE parallel region around the whole CG loop.
//                 * stencil q = A p is fused with the dot product p.q
//                 * x/r update is fused with the dot product r.r
//                 * dot products use per-thread partial sums (padded to a
//                   cache line to avoid false sharing), summed in a fixed
//                   order -> result does not change from run to run
//                 * only 3 barriers per iteration (the 3 real dependencies)
//                 * 3 fewer passes over memory per iteration than v1
//
//  Domain decomposition (both variants): grid rows i = 1..N are split into
//  contiguous blocks, one block per thread (schedule(static)).
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

using namespace std;

// ----------------------------------------------------------------------------
//  Grid indexing (identical to the sequential code)
// ----------------------------------------------------------------------------
// Interior points: i = 1..N, j = 1..N. Ghost ring (row/col 0 and N+1) = 0.
inline size_t idx(int i, int j, int N) {
    return static_cast<size_t>(i) * static_cast<size_t>(N + 2)
           + static_cast<size_t>(j);
}

inline size_t padded_size(int N) {
    return static_cast<size_t>(N + 2) * static_cast<size_t>(N + 2);
}

// ----------------------------------------------------------------------------
//  Test problem (identical values to the sequential code)
// ----------------------------------------------------------------------------
uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double hash_to_unit(uint64_t h) {
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

enum class Problem { Random, Sine };

// Every point depends only on (seed, global index), so threads can fill
// their own rows independently.
void generate_exact_solution(vector<double>& exact, int N,
                             Problem problem, uint64_t seed) {
    const double PI = acos(-1.0);

    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            if (problem == Problem::Sine) {
                const double x = double(i) / (N + 1);
                const double y = double(j) / (N + 1);
                exact[k] = sin(PI * x) * sin(PI * y);
            } else {
                const uint64_t g = static_cast<uint64_t>(i - 1) * N + (j - 1);
                exact[k] = hash_to_unit(splitmix64(seed ^ splitmix64(g)));
            }
        }
    }
}

// ============================================================================
//  v1 kernels: one "parallel for" per kernel
// ============================================================================

// q = A p  (five-point stencil). Each thread computes a block of rows.
// Reads one row above/below its block (owned by the neighbour thread):
// this is safe because p is only read here.
void apply_A_v1(const vector<double>& p, vector<double>& q, int N) {
    const size_t row = static_cast<size_t>(N + 2);

    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            q[k] = 4.0 * p[k] - p[k - row] - p[k + row] - p[k - 1] - p[k + 1];
        }
    }
}

// Dot product: each thread sums its rows, OpenMP combines the partial sums.
double dot_v1(const vector<double>& a, const vector<double>& b, int N) {
    double sum = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            sum += a[k] * b[k];
        }
    }
    return sum;
}

// ----------------------------------------------------------------------------
//  Result of one solve
// ----------------------------------------------------------------------------
struct SolverResult {
    int iterations;
    double relative_residual;   // CG recurrence ||r_k|| / ||b||
    double execution_time;      // seconds, solve loop only
    bool converged;
};

// ============================================================================
//  CG v1 (basic)
// ============================================================================
SolverResult cg_solve_v1(const vector<double>& b, vector<double>& x,
                         int N, double tolerance, int max_iterations) {
    const size_t size = padded_size(N);

    vector<double> r(b);             // r0 = b  (x0 = 0)
    vector<double> p(b);             // p0 = r0
    vector<double> q(size, 0.0);
    x.assign(size, 0.0);

    double rr = dot_v1(r, r, N);
    const double b_norm = sqrt(rr);

    SolverResult result{0, 0.0, 0.0, false};
    if (b_norm == 0.0) { result.converged = true; return result; }

    const auto start = chrono::steady_clock::now();
    double relative_residual = 1.0;

    for (int iter = 0; iter < max_iterations; iter++) {

        apply_A_v1(p, q, N);                       // parallel region 1

        const double pq = dot_v1(p, q, N);         // parallel region 2
        if (pq <= 0.0 || !isfinite(pq)) break;

        const double alpha = rr / pq;

        #pragma omp parallel for schedule(static)  // parallel region 3
        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= N; j++) {
                const size_t k = idx(i, j, N);
                x[k] += alpha * p[k];
                r[k] -= alpha * q[k];
            }
        }

        const double rr_new = dot_v1(r, r, N);     // parallel region 4

        relative_residual = sqrt(rr_new) / b_norm;
        result.iterations = iter + 1;

        if (relative_residual < tolerance) { result.converged = true; break; }

        const double beta = rr_new / rr;

        #pragma omp parallel for schedule(static)  // parallel region 5
        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= N; j++) {
                const size_t k = idx(i, j, N);
                p[k] = r[k] + beta * p[k];
            }
        }

        rr = rr_new;
    }

    const auto end = chrono::steady_clock::now();
    result.execution_time = chrono::duration<double>(end - start).count();
    result.relative_residual = relative_residual;
    return result;
}

// ============================================================================
//  CG v2 (fused, single parallel region)
// ============================================================================

// One partial sum per thread, padded to 64 bytes (one cache line) so that two
// threads never write to the same cache line (false sharing).
struct alignas(64) PaddedDouble {
    double value;
};

SolverResult cg_solve_v2(const vector<double>& b, vector<double>& x,
                         int N, double tolerance, int max_iterations) {
    const size_t size = padded_size(N);
    const size_t row = static_cast<size_t>(N + 2);

    vector<double> r(b);
    vector<double> p(b);
    vector<double> q(size, 0.0);
    x.assign(size, 0.0);

    const double rr0 = dot_v1(r, r, N);
    const double b_norm = sqrt(rr0);

    SolverResult result{0, 0.0, 0.0, false};
    if (b_norm == 0.0) { result.converged = true; return result; }

    const int max_threads = omp_get_max_threads();
    vector<PaddedDouble> part_pq(max_threads);   // partial sums of p.q
    vector<PaddedDouble> part_rr(max_threads);   // partial sums of r.r

    // Values written only by thread 0, read after the parallel region.
    int    shared_iterations = 0;
    double shared_relres = 1.0;
    bool   shared_converged = false;

    const auto start = chrono::steady_clock::now();

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        double rr = rr0;   // every thread keeps its own copy of r.r

        for (int iter = 0; iter < max_iterations; iter++) {

            // ---- Step 1: q = A p  fused with  p.q --------------------------
            double local = 0.0;
            #pragma omp for schedule(static) nowait
            for (int i = 1; i <= N; i++) {
                for (int j = 1; j <= N; j++) {
                    const size_t k = idx(i, j, N);
                    const double qk = 4.0 * p[k] - p[k - row] - p[k + row]
                                    - p[k - 1] - p[k + 1];
                    q[k] = qk;
                    local += p[k] * qk;
                }
            }
            part_pq[tid].value = local;

            #pragma omp barrier          // BARRIER 1: all partial p.q ready

            double pq = 0.0;             // every thread sums in the same order
            for (int t = 0; t < nthreads; t++) pq += part_pq[t].value;

            if (pq <= 0.0 || !isfinite(pq)) break;   // same decision on all threads

            const double alpha = rr / pq;

            // ---- Step 2: x += a p, r -= a q  fused with  r.r ---------------
            local = 0.0;
            #pragma omp for schedule(static) nowait
            for (int i = 1; i <= N; i++) {
                for (int j = 1; j <= N; j++) {
                    const size_t k = idx(i, j, N);
                    x[k] += alpha * p[k];
                    const double rk = r[k] - alpha * q[k];
                    r[k] = rk;
                    local += rk * rk;
                }
            }
            part_rr[tid].value = local;

            #pragma omp barrier          // BARRIER 2: all partial r.r ready

            double rr_new = 0.0;
            for (int t = 0; t < nthreads; t++) rr_new += part_rr[t].value;

            const double relres = sqrt(rr_new) / b_norm;

            if (tid == 0) {
                shared_iterations = iter + 1;
                shared_relres = relres;
            }

            if (relres < tolerance) {    // same decision on all threads
                if (tid == 0) shared_converged = true;
                break;
            }

            const double beta = rr_new / rr;

            // ---- Step 3: p = r + b p ---------------------------------------
            // Implicit barrier at the end (BARRIER 3) is required: the next
            // stencil reads p from neighbouring threads' rows.
            #pragma omp for schedule(static)
            for (int i = 1; i <= N; i++) {
                for (int j = 1; j <= N; j++) {
                    const size_t k = idx(i, j, N);
                    p[k] = r[k] + beta * p[k];
                }
            }

            rr = rr_new;
        }
    }   // implicit barrier: shared_* values are visible after this point

    const auto end = chrono::steady_clock::now();

    result.iterations = shared_iterations;
    result.relative_residual = shared_relres;
    result.converged = shared_converged;
    result.execution_time = chrono::duration<double>(end - start).count();
    return result;
}

// Why the partial-sum arrays are safe to reuse every iteration without reset:
//  - part_pq is written in step 1 of iteration k+1 and was last read after
//    barrier 1 of iteration k; barriers 2 and 3 lie in between.
//  - part_rr is written in step 2 of iteration k+1 and was last read after
//    barrier 2 of iteration k; barrier 3 and barrier 1 lie in between.

// ----------------------------------------------------------------------------
//  Validation (same formulas as sequential, parallel sums)
// ----------------------------------------------------------------------------
double calculate_error(const vector<double>& x, const vector<double>& exact,
                       int N) {
    double error_sum = 0.0, exact_sum = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:error_sum, exact_sum)
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            const double d = x[k] - exact[k];
            error_sum += d * d;
            exact_sum += exact[k] * exact[k];
        }
    }
    return sqrt(error_sum / exact_sum);
}

double calculate_true_residual(const vector<double>& b,
                               const vector<double>& x, int N) {
    vector<double> Ax(padded_size(N), 0.0);
    apply_A_v1(x, Ax, N);

    double residual_sum = 0.0, b_sum = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:residual_sum, b_sum)
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            const double r = b[k] - Ax[k];
            residual_sum += r * r;
            b_sum += b[k] * b[k];
        }
    }
    return sqrt(residual_sum / b_sum);
}

// ----------------------------------------------------------------------------
//  Command line + output
// ----------------------------------------------------------------------------
void print_usage() {
    cerr << "Usage:\n"
         << "  ./cg_omp [options] <grid_size>\n\n"
         << "Options:\n"
         << "  --variant v1|v2  v1 = basic parallel for, v2 = fused region (default v2)\n"
         << "  --threads <t>    number of OpenMP threads (default: OMP_NUM_THREADS)\n"
         << "  --csv            print one CSV row instead of the report\n"
         << "  --csv-header     print the CSV header line and exit\n"
         << "  --sine           use the sin(pi x) sin(pi y) test (1 iteration)\n"
         << "  --seed <s>       seed for the random test field (default 42)\n"
         << "  --max-iter <m>   iteration limit (default 10 * N)\n";
}

void print_csv_header() {
    cout << "version,problem,N,threads,iterations,time_s,"
            "rel_residual,true_residual,rel_error,converged\n";
}

int main(int argc, char* argv[]) {
    bool csv_mode = false;
    Problem problem = Problem::Random;
    uint64_t seed = 42;
    long long max_iter_arg = -1;
    long long N_arg = -1;
    long long threads_arg = -1;
    string variant = "v2";

    try {
        for (int a = 1; a < argc; a++) {
            const string arg = argv[a];

            if (arg == "--csv") {
                csv_mode = true;
            } else if (arg == "--csv-header") {
                print_csv_header();
                return 0;
            } else if (arg == "--sine") {
                problem = Problem::Sine;
            } else if (arg == "--seed" && a + 1 < argc) {
                seed = stoull(argv[++a]);
            } else if (arg == "--max-iter" && a + 1 < argc) {
                max_iter_arg = stoll(argv[++a]);
            } else if (arg == "--threads" && a + 1 < argc) {
                threads_arg = stoll(argv[++a]);
            } else if (arg == "--variant" && a + 1 < argc) {
                variant = argv[++a];
            } else if (!arg.empty() && arg[0] != '-' && N_arg < 0) {
                N_arg = stoll(arg);
            } else {
                print_usage();
                return 1;
            }
        }
    } catch (const exception&) {
        cerr << "Invalid number in arguments.\n";
        print_usage();
        return 1;
    }

    if (N_arg < 1 || N_arg > 10000) {
        cerr << "Grid size must be between 1 and 10000.\n";
        print_usage();
        return 1;
    }
    if (max_iter_arg == 0 || max_iter_arg < -1) {
        cerr << "--max-iter must be a positive number.\n";
        return 1;
    }
    if (threads_arg == 0 || threads_arg < -1 || threads_arg > 1024) {
        cerr << "--threads must be between 1 and 1024.\n";
        return 1;
    }
    if (variant != "v1" && variant != "v2") {
        cerr << "--variant must be v1 or v2.\n";
        return 1;
    }

    if (threads_arg > 0) omp_set_num_threads(static_cast<int>(threads_arg));
    omp_set_dynamic(0);   // always use exactly the requested number of threads

    const int threads = omp_get_max_threads();
    const int N = static_cast<int>(N_arg);
    const double tolerance = 1e-8;
    const int max_iterations =
        (max_iter_arg > 0) ? static_cast<int>(min<long long>(max_iter_arg, 1000000000LL))
                           : 10 * N;
    const double true_residual_limit = 10.0 * tolerance;

    const size_t size = padded_size(N);
    vector<double> exact(size, 0.0);
    vector<double> b(size, 0.0);
    vector<double> x(size, 0.0);

    generate_exact_solution(exact, N, problem, seed);
    apply_A_v1(exact, b, N);                     // b = A * u_exact

    const SolverResult result =
        (variant == "v1") ? cg_solve_v1(b, x, N, tolerance, max_iterations)
                          : cg_solve_v2(b, x, N, tolerance, max_iterations);

    const double relative_error = calculate_error(x, exact, N);
    const double true_residual = calculate_true_residual(b, x, N);

    const bool success = result.converged && true_residual < true_residual_limit;
    const char* problem_name = (problem == Problem::Sine) ? "sine" : "random";

    if (csv_mode) {
        cout << "omp_" << variant << "," << problem_name << ","
             << N << "," << threads << ","
             << result.iterations << ","
             << fixed << setprecision(6) << result.execution_time << ","
             << scientific << setprecision(6)
             << result.relative_residual << ","
             << true_residual << ","
             << relative_error << ","
             << (success ? "Yes" : "No") << "\n";
        return success ? 0 : 2;
    }

    const long long unknowns = static_cast<long long>(N) * N;

    cout << "\n"
         << "====================================================\n"
         << "      OPENMP CONJUGATE GRADIENT SOLVER  (" << variant
         << (variant == "v1" ? " basic)" : " fused)") << "\n"
         << "====================================================\n";

    cout << left << setw(32) << "Grid Size:" << N << " x " << N << "\n";
    cout << left << setw(32) << "Total Unknowns:" << unknowns << "\n";
    cout << left << setw(32) << "OpenMP Threads:" << threads << "\n";
    cout << left << setw(32) << "Test Problem:"
         << (problem == Problem::Sine ? "sine (single mode)"
                                      : "random field, seed " + to_string(seed))
         << "\n";
    cout << left << setw(32) << "Maximum Iterations:" << max_iterations << "\n";
    cout << left << setw(32) << "Tolerance:"
         << scientific << setprecision(1) << tolerance << "\n";

    cout << "----------------------------------------------------\n";

    cout << left << setw(32) << "CG Iterations:" << result.iterations << "\n";
    cout << left << setw(32) << "Execution Time:"
         << fixed << setprecision(6) << result.execution_time << " seconds\n";
    cout << scientific << setprecision(6);
    cout << left << setw(32) << "Relative Residual (CG):"
         << result.relative_residual << "\n";
    cout << left << setw(32) << "True Residual ||b-Ax||/||b||:"
         << true_residual << "\n";
    cout << left << setw(32) << "Relative Error:" << relative_error << "\n";

    cout << "----------------------------------------------------\n";
    cout << left << setw(32) << "Convergence Status:"
         << (success ? "SUCCESS" : "FAILED") << "\n";
    cout << "====================================================\n\n";

    return success ? 0 : 2;
}
