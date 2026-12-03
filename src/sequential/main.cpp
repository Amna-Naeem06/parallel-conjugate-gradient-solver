// ============================================================================
//  CS426 - Parallel and Distributed Computing
//  Sequential baseline: matrix-free Conjugate Gradient for the 2D Poisson
//  equation  -laplace(T) = f  on the unit square, zero Dirichlet boundaries.
//
//  Phase 2 changes to the Phase 1 baseline:
//    1. Test problem: u_exact is now a reproducible pseudo-random field
//       (b = A * u_exact). The old sin(pi x) sin(pi y) field is a single
//       eigenvector of A, so CG finished in 1 iteration. The random field
//       contains all frequencies, so CG has to do real work.
//       The sine test is still available with --sine (quick sanity check).
//    2. Grid layout: vectors are stored on a padded (N+2) x (N+2) grid.
//       The outer ring is a ghost layer that always holds 0 (the Dirichlet
//       boundary). apply_A therefore needs no if-checks in its inner loop.
//       The same layout will hold halo rows in MPI and simplifies CUDA
//       indexing.
//    3. Default iteration limit is 10 * N (CG on this problem needs roughly
//       3-6 * N iterations for a 1e-8 tolerance).
//    4. CSV output has more columns (see print_csv_header()).
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

// ----------------------------------------------------------------------------
//  Grid indexing
// ----------------------------------------------------------------------------
// Interior points are i = 1..N, j = 1..N.
// Ghost points are row 0, row N+1, column 0 and column N+1.
// Row-major storage with row length (N + 2).
inline size_t idx(int i, int j, int N) {
    return static_cast<size_t>(i) * static_cast<size_t>(N + 2)
           + static_cast<size_t>(j);
}

inline size_t padded_size(int N) {
    return static_cast<size_t>(N + 2) * static_cast<size_t>(N + 2);
}

// ----------------------------------------------------------------------------
//  Core numerical kernels (these are the parts that get parallelised)
// ----------------------------------------------------------------------------

// q = A * p using the five-point stencil.
// Ghost cells of p are always 0, so no boundary checks are needed.
// Only interior points of q are written; ghost cells of q stay 0.
void apply_A(const vector<double>& p, vector<double>& q, int N) {
    const size_t row = static_cast<size_t>(N + 2);

    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            q[k] = 4.0 * p[k]
                 - p[k - row]      // up    (i-1, j)
                 - p[k + row]      // down  (i+1, j)
                 - p[k - 1]        // left  (i, j-1)
                 - p[k + 1];       // right (i, j+1)
        }
    }
}

// Dot product over interior points only.
// (Ghost cells are 0 in the sequential code, but in MPI they will hold
//  neighbour data, so we never include them in a sum.)
double dot_product(const vector<double>& a, const vector<double>& b, int N) {
    double sum = 0.0;

    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);
            sum += a[k] * b[k];
        }
    }
    return sum;
}

// ----------------------------------------------------------------------------
//  Test problem generation
// ----------------------------------------------------------------------------

// SplitMix64: a small, well-known integer hash.
// Each grid point gets its value from (seed, global index) only, so:
//   - the result is identical on every compiler / machine,
//   - an MPI rank or a CUDA thread can generate its own points without
//     generating the whole grid first.
uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Map a 64-bit hash to a double in [-1, 1).
double hash_to_unit(uint64_t h) {
    // Top 53 bits -> [0, 1), then scale to [-1, 1).
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

enum class Problem { Random, Sine };

void generate_exact_solution(vector<double>& exact, int N,
                             Problem problem, uint64_t seed) {
    const double PI = acos(-1.0);

    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            const size_t k = idx(i, j, N);

            if (problem == Problem::Sine) {
                const double x = double(i) / (N + 1);
                const double y = double(j) / (N + 1);
                exact[k] = sin(PI * x) * sin(PI * y);
            } else {
                // Global interior index (0-based), independent of padding.
                const uint64_t g = static_cast<uint64_t>(i - 1) * N + (j - 1);
                exact[k] = hash_to_unit(splitmix64(seed ^ splitmix64(g)));
            }
        }
    }
}

// Manufactured right-hand side: b = A * u_exact.
// Then u_exact is the exact discrete solution, so the error can be measured.
void generate_rhs(const vector<double>& exact, vector<double>& b, int N) {
    apply_A(exact, b, N);
}

// ----------------------------------------------------------------------------
//  Conjugate Gradient
// ----------------------------------------------------------------------------

struct SolverResult {
    int iterations;
    double relative_residual;   // from the CG recurrence: ||r_k|| / ||b||
    double execution_time;      // seconds, solve loop only (setup excluded)
    bool converged;
};

SolverResult cg_solve(const vector<double>& b, vector<double>& x,
                      int N, double tolerance, int max_iterations) {
    const size_t size = padded_size(N);

    vector<double> r(size, 0.0);
    vector<double> p(size, 0.0);
    vector<double> q(size, 0.0);

    x.assign(size, 0.0);

    // x0 = 0  =>  r0 = b - A*x0 = b,  p0 = r0
    r = b;
    p = r;

    double rr = dot_product(r, r, N);
    const double b_norm = sqrt(rr);

    SolverResult result{0, 0.0, 0.0, false};

    if (b_norm == 0.0) {
        result.converged = true;
        return result;
    }

    const auto start = chrono::steady_clock::now();

    double relative_residual = 1.0;

    for (int iter = 0; iter < max_iterations; iter++) {

        // q = A * p
        apply_A(p, q, N);

        // alpha = (r.r) / (p.q)          <- global reduction #1
        const double denominator = dot_product(p, q, N);

        if (denominator <= 0.0 || !isfinite(denominator))
            break;   // A is SPD, so this only happens on breakdown

        const double alpha = rr / denominator;

        // x = x + alpha p ,  r = r - alpha q
        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= N; j++) {
                const size_t k = idx(i, j, N);
                x[k] += alpha * p[k];
                r[k] -= alpha * q[k];
            }
        }

        // new r.r                        <- global reduction #2
        const double rr_new = dot_product(r, r, N);

        relative_residual = sqrt(rr_new) / b_norm;
        result.iterations = iter + 1;

        if (relative_residual < tolerance) {
            result.converged = true;
            break;
        }

        // beta = new r.r / old r.r ,  p = r + beta p
        const double beta = rr_new / rr;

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

// ----------------------------------------------------------------------------
//  Validation metrics
// ----------------------------------------------------------------------------

// Relative error ||x - u_exact|| / ||u_exact|| over interior points.
double calculate_error(const vector<double>& x,
                       const vector<double>& exact, int N) {
    double error_sum = 0.0;
    double exact_sum = 0.0;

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

// True residual ||b - A x|| / ||b||, recomputed from scratch.
// It can be slightly larger than the CG recurrence residual because of
// rounding error accumulated over many iterations.
double calculate_true_residual(const vector<double>& b,
                               const vector<double>& x, int N) {
    vector<double> Ax(padded_size(N), 0.0);
    apply_A(x, Ax, N);

    double residual_sum = 0.0;
    double b_sum = 0.0;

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
         << "  ./cg_solver [options] <grid_size>\n\n"
         << "Options:\n"
         << "  --csv            print one CSV row instead of the report\n"
         << "  --csv-header     print the CSV header line and exit\n"
         << "  --sine           use the old sin(pi x) sin(pi y) test (1 iteration)\n"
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

    const int N = static_cast<int>(N_arg);
    const double tolerance = 1e-8;
    const int max_iterations =
        (max_iter_arg > 0) ? static_cast<int>(min<long long>(max_iter_arg, 1000000000LL))
                           : 10 * N;

    // Accept the run if CG reached the tolerance and the recomputed true
    // residual agrees within one order of magnitude (rounding drift).
    const double true_residual_limit = 10.0 * tolerance;

    const size_t size = padded_size(N);

    vector<double> exact(size, 0.0);
    vector<double> b(size, 0.0);
    vector<double> x(size, 0.0);

    generate_exact_solution(exact, N, problem, seed);
    generate_rhs(exact, b, N);

    const SolverResult result = cg_solve(b, x, N, tolerance, max_iterations);

    const double relative_error = calculate_error(x, exact, N);
    const double true_residual = calculate_true_residual(b, x, N);

    const bool success = result.converged && true_residual < true_residual_limit;
    const char* problem_name = (problem == Problem::Sine) ? "sine" : "random";

    if (csv_mode) {
        cout << "sequential," << problem_name << ","
             << N << ",1,"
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
         << "          SEQUENTIAL CONJUGATE GRADIENT SOLVER\n"
         << "====================================================\n";

    cout << left << setw(32) << "Grid Size:" << N << " x " << N << "\n";
    cout << left << setw(32) << "Total Unknowns:" << unknowns << "\n";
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
