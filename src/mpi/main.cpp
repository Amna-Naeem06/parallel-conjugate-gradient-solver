// ============================================================================
//  CS426 - Parallel and Distributed Computing
//  Phase 3: MPI (distributed-memory) and Hybrid MPI + OpenMP
//           matrix-free Conjugate Gradient for the 2D Poisson equation.
//
//  ONE source file, two builds:
//    mpicxx -O2 ...            src/mpi/main.cpp -o cg_mpi      (pure MPI)
//    mpicxx -O2 ... -fopenmp   src/mpi/main.cpp -o cg_hybrid   (MPI + OpenMP)
//  Without -fopenmp the "#pragma omp" lines are ignored, so the pure MPI
//  build is exactly the hybrid code with one thread per process.
//
//  Same problem, test field (SplitMix64 hash, seed 42), tolerance (1e-8),
//  iteration limit (10 N) and validation as src/sequential/main.cpp.
//
//  Decomposition: 1D row strips. Rank r owns a contiguous block of grid
//  rows; the first (N mod P) ranks get one extra row. Each rank stores its
//  rows plus one ghost row above and below (halo) and the zero ghost
//  columns, i.e. a (local_rows + 2) x (N + 2) array.
//
//  Communication per CG iteration:
//    - halo exchange: one row (N doubles) to/from each neighbour rank,
//      non-blocking, overlapped with the interior rows of the stencil;
//    - global reductions with MPI_Allreduce.
//
//  Two CG variants (--variant):
//    std  standard CG: 2 MPI_Allreduce per iteration (p.q and r.r)
//    sr   single-reduction CG (Chronopoulos-Gear): r.r and w.r are packed
//         into ONE MPI_Allreduce of 2 doubles per iteration, at the cost
//         of two extra vectors (s, w) and more memory traffic.
//
//  Hybrid: inside each rank the loops are shared among OpenMP threads.
//  Only the master thread calls MPI (MPI_THREAD_FUNNELED).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#define OMPI_SKIP_MPICXX 1      // use the C API only (skip the deprecated C++ bindings)
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

// ----------------------------------------------------------------------------
//  Local grid: rows 0 .. ln+1 (0 and ln+1 = halo), columns 0 .. N+1
// ----------------------------------------------------------------------------
struct Grid {
    int N = 0;        // global interior size (N x N)
    int ln = 0;       // number of rows owned by this rank
    int start = 0;    // global index (1-based) of local row 1
    int rank = 0, procs = 1;
    int up = MPI_PROC_NULL, down = MPI_PROC_NULL;   // neighbour ranks

    size_t row() const { return static_cast<size_t>(N + 2); }
    size_t idx(int i, int j) const {
        return static_cast<size_t>(i) * row() + static_cast<size_t>(j);
    }
    size_t size() const { return static_cast<size_t>(ln + 2) * row(); }
};

Grid make_grid(int N, int rank, int procs) {
    Grid g;
    g.N = N;
    g.rank = rank;
    g.procs = procs;
    const int base = N / procs, rem = N % procs;
    g.ln = base + (rank < rem ? 1 : 0);
    g.start = 1 + rank * base + min(rank, rem);
    g.up = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    g.down = (rank < procs - 1) ? rank + 1 : MPI_PROC_NULL;
    return g;
}

// Time spent waiting in MPI calls (halo wait + Allreduce), this rank.
static double g_comm_time = 0.0;

// ----------------------------------------------------------------------------
//  Halo exchange (non-blocking). Rows travel with tags:
//    TAG_DOWN: my last row  -> rank below, received into its ghost row 0
//    TAG_UP:   my first row -> rank above, received into its ghost row ln+1
//  MPI_PROC_NULL at the top/bottom rank turns the call into a no-op, so the
//  ghost rows there keep the Dirichlet value 0.
// ----------------------------------------------------------------------------
const int TAG_UP = 0, TAG_DOWN = 1;

struct Halo {
    MPI_Request req[4];
    void begin(vector<double>& v, const Grid& g) {
        const int n = g.N;   // interior columns only; ghost columns stay 0
        MPI_Irecv(&v[g.idx(0, 1)],        n, MPI_DOUBLE, g.up,   TAG_DOWN, MPI_COMM_WORLD, &req[0]);
        MPI_Irecv(&v[g.idx(g.ln + 1, 1)], n, MPI_DOUBLE, g.down, TAG_UP,   MPI_COMM_WORLD, &req[1]);
        MPI_Isend(&v[g.idx(1, 1)],        n, MPI_DOUBLE, g.up,   TAG_UP,   MPI_COMM_WORLD, &req[2]);
        MPI_Isend(&v[g.idx(g.ln, 1)],     n, MPI_DOUBLE, g.down, TAG_DOWN, MPI_COMM_WORLD, &req[3]);
    }
    void end() {
        const double t0 = MPI_Wtime();
        MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
        g_comm_time += MPI_Wtime() - t0;
    }
};

double allreduce_sum(double local) {
    double global = 0.0;
    const double t0 = MPI_Wtime();
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g_comm_time += MPI_Wtime() - t0;
    return global;
}

void allreduce_sum2(double& a, double& b) {
    double in[2] = {a, b}, out[2] = {0.0, 0.0};
    const double t0 = MPI_Wtime();
    MPI_Allreduce(in, out, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g_comm_time += MPI_Wtime() - t0;
    a = out[0];
    b = out[1];
}

// ----------------------------------------------------------------------------
//  Stencil  q = A p  fused with the local dot product  dot(dotv, q).
//  Halo exchange is overlapped: interior rows 2..ln-1 do not need the
//  neighbours' data, so they are computed while the messages travel;
//  rows 1 and ln are computed after the halo has arrived.
// ----------------------------------------------------------------------------
double row_stencil(const vector<double>& p, vector<double>& q,
                   const vector<double>& dotv, const Grid& g, int i) {
    const size_t row = g.row();
    double acc = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (int j = 1; j <= g.N; j++) {
        const size_t k = g.idx(i, j);
        const double qk = 4.0 * p[k] - p[k - row] - p[k + row] - p[k - 1] - p[k + 1];
        q[k] = qk;
        acc += dotv[k] * qk;
    }
    return acc;
}

double stencil_dot(vector<double>& p, vector<double>& q,
                   const vector<double>& dotv, const Grid& g) {
    const size_t row = g.row();
    Halo h;
    h.begin(p, g);

    double acc = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:acc)
    for (int i = 2; i <= g.ln - 1; i++) {          // interior rows: no halo needed
        for (int j = 1; j <= g.N; j++) {
            const size_t k = g.idx(i, j);
            const double qk = 4.0 * p[k] - p[k - row] - p[k + row] - p[k - 1] - p[k + 1];
            q[k] = qk;
            acc += dotv[k] * qk;
        }
    }

    h.end();                                        // halo rows have arrived

    acc += row_stencil(p, q, dotv, g, 1);
    if (g.ln > 1) acc += row_stencil(p, q, dotv, g, g.ln);
    return acc;                                     // local part of dot(dotv, A p)
}

// ----------------------------------------------------------------------------
//  Test problem (identical global values to the sequential code)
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

// Each rank fills only its own rows, using the GLOBAL row/column index.
void generate_exact_solution(vector<double>& exact, const Grid& g,
                             Problem problem, uint64_t seed) {
    const double PI = acos(-1.0);
    const int N = g.N;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= g.ln; i++) {
        const int gi = g.start + i - 1;             // global row 1..N
        for (int j = 1; j <= N; j++) {
            const size_t k = g.idx(i, j);
            if (problem == Problem::Sine) {
                exact[k] = sin(PI * double(gi) / (N + 1)) * sin(PI * double(j) / (N + 1));
            } else {
                const uint64_t gidx = static_cast<uint64_t>(gi - 1) * N + (j - 1);
                exact[k] = hash_to_unit(splitmix64(seed ^ splitmix64(gidx)));
            }
        }
    }
}

// ----------------------------------------------------------------------------
//  Results
// ----------------------------------------------------------------------------
struct SolverResult {
    int iterations = 0;
    double relative_residual = 1.0;
    double time = 0.0;
    bool converged = false;
};

// ============================================================================
//  Standard CG: 2 Allreduce per iteration
// ============================================================================
SolverResult cg_std(const vector<double>& b, vector<double>& x, const Grid& g,
                    double tol, int max_it) {
    const int N = g.N;
    vector<double> r(b), p(b), q(g.size(), 0.0);
    x.assign(g.size(), 0.0);

    double rr_local = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:rr_local)
    for (int i = 1; i <= g.ln; i++)
        for (int j = 1; j <= N; j++) { const size_t k = g.idx(i, j); rr_local += r[k] * r[k]; }
    double rr = allreduce_sum(rr_local);
    const double b_norm = sqrt(rr);

    SolverResult res;
    if (b_norm == 0.0) { res.converged = true; return res; }

    MPI_Barrier(MPI_COMM_WORLD);
    g_comm_time = 0.0;
    const double t0 = MPI_Wtime();

    for (int it = 0; it < max_it; it++) {
        // q = A p (halo + stencil) fused with p.q
        const double pq = allreduce_sum(stencil_dot(p, q, p, g));      // reduction #1
        if (pq <= 0.0 || !isfinite(pq)) break;
        const double alpha = rr / pq;

        // x += a p ; r -= a q   fused with r.r
        double loc = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:loc)
        for (int i = 1; i <= g.ln; i++) {
            for (int j = 1; j <= N; j++) {
                const size_t k = g.idx(i, j);
                x[k] += alpha * p[k];
                const double rk = r[k] - alpha * q[k];
                r[k] = rk;
                loc += rk * rk;
            }
        }
        const double rr_new = allreduce_sum(loc);                         // reduction #2

        res.relative_residual = sqrt(rr_new) / b_norm;
        res.iterations = it + 1;
        if (res.relative_residual < tol) { res.converged = true; break; }

        const double beta = rr_new / rr;
        #pragma omp parallel for schedule(static)
        for (int i = 1; i <= g.ln; i++)
            for (int j = 1; j <= N; j++) { const size_t k = g.idx(i, j); p[k] = r[k] + beta * p[k]; }
        rr = rr_new;
    }

    res.time = MPI_Wtime() - t0;
    return res;
}

// ============================================================================
//  Single-reduction CG (Chronopoulos & Gear, 1989): 1 Allreduce per iteration
//    w = A r ;  gamma = r.r ;  delta = w.r      (one Allreduce of 2 values)
//    beta  = gamma_new / gamma
//    alpha = gamma_new / (delta - beta * gamma_new / alpha_old)
//    p = r + beta p ;  s = w + beta s ;  x += alpha p ;  r -= alpha s
//  Mathematically equal to standard CG (s = A p is kept by recurrence).
// ============================================================================
SolverResult cg_sr(const vector<double>& b, vector<double>& x, const Grid& g,
                   double tol, int max_it) {
    const int N = g.N;
    vector<double> r(b), w(g.size(), 0.0), p(g.size(), 0.0), s(g.size(), 0.0);
    x.assign(g.size(), 0.0);

    // w0 = A r0, gamma0 = r.r, delta0 = w.r
    double gamma_loc = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:gamma_loc)
    for (int i = 1; i <= g.ln; i++)
        for (int j = 1; j <= N; j++) { const size_t k = g.idx(i, j); gamma_loc += r[k] * r[k]; }
    double delta_loc = stencil_dot(r, w, r, g);
    double gamma = gamma_loc, delta = delta_loc;
    allreduce_sum2(gamma, delta);

    const double b_norm = sqrt(gamma);
    SolverResult res;
    if (b_norm == 0.0) { res.converged = true; return res; }

    MPI_Barrier(MPI_COMM_WORLD);
    g_comm_time = 0.0;
    const double t0 = MPI_Wtime();

    if (delta <= 0.0 || !isfinite(delta)) { res.time = MPI_Wtime() - t0; return res; }
    double alpha = gamma / delta, beta = 0.0;

    for (int it = 0; it < max_it; it++) {
        // p = r + b p ; s = w + b s ; x += a p ; r -= a s   fused with r.r
        double gl = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:gl)
        for (int i = 1; i <= g.ln; i++) {
            for (int j = 1; j <= N; j++) {
                const size_t k = g.idx(i, j);
                const double pk = r[k] + beta * p[k];
                const double sk = w[k] + beta * s[k];
                p[k] = pk;
                s[k] = sk;
                x[k] += alpha * pk;
                const double rk = r[k] - alpha * sk;
                r[k] = rk;
                gl += rk * rk;
            }
        }

        // w = A r (halo + stencil) fused with w.r
        double dl = stencil_dot(r, w, r, g);

        double gamma_new = gl, delta_new = dl;
        allreduce_sum2(gamma_new, delta_new);                // the ONE reduction

        res.relative_residual = sqrt(gamma_new) / b_norm;
        res.iterations = it + 1;
        if (res.relative_residual < tol) { res.converged = true; break; }

        beta = gamma_new / gamma;
        const double denom = delta_new - beta * gamma_new / alpha;
        if (denom <= 0.0 || !isfinite(denom)) break;
        alpha = gamma_new / denom;
        gamma = gamma_new;
    }

    res.time = MPI_Wtime() - t0;
    return res;
}

// ----------------------------------------------------------------------------
//  Validation (global, via Allreduce)
// ----------------------------------------------------------------------------
double calculate_error(const vector<double>& x, const vector<double>& exact, const Grid& g) {
    double e = 0.0, u = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:e, u)
    for (int i = 1; i <= g.ln; i++)
        for (int j = 1; j <= g.N; j++) {
            const size_t k = g.idx(i, j);
            const double d = x[k] - exact[k];
            e += d * d;
            u += exact[k] * exact[k];
        }
    allreduce_sum2(e, u);
    return sqrt(e / u);
}

double calculate_true_residual(const vector<double>& b, vector<double> x, const Grid& g) {
    vector<double> Ax(g.size(), 0.0);
    stencil_dot(x, Ax, x, g);
    double rs = 0.0, bs = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:rs, bs)
    for (int i = 1; i <= g.ln; i++)
        for (int j = 1; j <= g.N; j++) {
            const size_t k = g.idx(i, j);
            const double r = b[k] - Ax[k];
            rs += r * r;
            bs += b[k] * b[k];
        }
    allreduce_sum2(rs, bs);
    return sqrt(rs / bs);
}

// ----------------------------------------------------------------------------
//  Main
// ----------------------------------------------------------------------------
void print_usage() {
    cerr << "Usage:\n"
         << "  mpirun -np <P> ./cg_mpi    [options] <grid_size>\n"
         << "  mpirun -np <P> ./cg_hybrid [options] <grid_size>\n\n"
         << "Options:\n"
         << "  --variant std|sr  std = 2 Allreduce/iteration, sr = single reduction (default std)\n"
         << "  --threads <t>     OpenMP threads per process (hybrid build only)\n"
         << "  --csv             print one CSV row instead of the report\n"
         << "  --csv-header      print the CSV header line and exit\n"
         << "  --sine            sin(pi x) sin(pi y) test (1 iteration)\n"
         << "  --seed <s>        seed for the random test field (default 42)\n"
         << "  --max-iter <m>    iteration limit (default 10 * N)\n";
}

void print_csv_header() {
    cout << "version,problem,N,procs,threads_per_proc,workers,iterations,time_s,"
            "comm_s,rel_residual,true_residual,rel_error,converged\n";
}

int main(int argc, char* argv[]) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);

    bool csv_mode = false, header_only = false, bad = false;
    Problem problem = Problem::Random;
    uint64_t seed = 42;
    long long max_iter_arg = -1, N_arg = -1, threads_arg = -1;
    string variant = "std";

    try {
        for (int a = 1; a < argc; a++) {
            const string arg = argv[a];
            if (arg == "--csv") csv_mode = true;
            else if (arg == "--csv-header") header_only = true;
            else if (arg == "--sine") problem = Problem::Sine;
            else if (arg == "--seed" && a + 1 < argc) seed = stoull(argv[++a]);
            else if (arg == "--max-iter" && a + 1 < argc) max_iter_arg = stoll(argv[++a]);
            else if (arg == "--threads" && a + 1 < argc) threads_arg = stoll(argv[++a]);
            else if (arg == "--variant" && a + 1 < argc) variant = argv[++a];
            else if (!arg.empty() && arg[0] != '-' && N_arg < 0) N_arg = stoll(arg);
            else bad = true;
        }
    } catch (const exception&) { bad = true; }

    if (header_only) {
        if (rank == 0) print_csv_header();
        MPI_Finalize();
        return 0;
    }

    string error;
    if (bad) error = "Invalid arguments.";
    else if (N_arg < 1 || N_arg > 10000) error = "Grid size must be between 1 and 10000.";
    else if (N_arg < procs) error = "Grid size must be at least the number of processes.";
    else if (max_iter_arg == 0 || max_iter_arg < -1) error = "--max-iter must be a positive number.";
    else if (threads_arg == 0 || threads_arg < -1 || threads_arg > 1024) error = "--threads must be between 1 and 1024.";
    else if (variant != "std" && variant != "sr") error = "--variant must be std or sr.";

    if (!error.empty()) {
        if (rank == 0) { cerr << error << "\n"; print_usage(); }
        MPI_Finalize();
        return 1;
    }

    int threads = 1;
#ifdef _OPENMP
    if (threads_arg > 0) omp_set_num_threads(static_cast<int>(threads_arg));
    omp_set_dynamic(0);
    threads = omp_get_max_threads();
    const string build = "hybrid";
#else
    const string build = "mpi";
#endif

    const int N = static_cast<int>(N_arg);
    const double tol = 1e-8;
    const int max_it = (max_iter_arg > 0)
        ? static_cast<int>(min<long long>(max_iter_arg, 1000000000LL)) : 10 * N;

    const Grid g = make_grid(N, rank, procs);

    vector<double> exact(g.size(), 0.0), b(g.size(), 0.0), x(g.size(), 0.0);
    generate_exact_solution(exact, g, problem, seed);
    stencil_dot(exact, b, exact, g);                 // b = A * u_exact (needs halo)

    const SolverResult res = (variant == "std") ? cg_std(b, x, g, tol, max_it)
                                                : cg_sr(b, x, g, tol, max_it);

    // Slowest rank defines the run time; report the largest communication time.
    double time_max = 0.0, comm_max = 0.0;
    MPI_Reduce(&res.time, &time_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&g_comm_time, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    const double rel_error = calculate_error(x, exact, g);
    const double true_res = calculate_true_residual(b, x, g);
    const bool success = res.converged && true_res < 10.0 * tol;

    if (rank == 0) {
        const string version = build + "_" + variant;
        const char* pname = (problem == Problem::Sine) ? "sine" : "random";
        if (csv_mode) {
            cout << version << "," << pname << "," << N << "," << procs << ","
                 << threads << "," << procs * threads << "," << res.iterations << ","
                 << fixed << setprecision(6) << time_max << "," << comm_max << ","
                 << scientific << setprecision(6) << res.relative_residual << ","
                 << true_res << "," << rel_error << "," << (success ? "Yes" : "No") << "\n";
        } else {
            cout << "\n====================================================\n"
                 << "   " << (build == "mpi" ? "MPI" : "HYBRID MPI+OpenMP")
                 << " CONJUGATE GRADIENT SOLVER (" << variant << ")\n"
                 << "====================================================\n";
            cout << left << setw(32) << "Grid Size:" << N << " x " << N << "\n";
            cout << left << setw(32) << "MPI Processes:" << procs << "\n";
            cout << left << setw(32) << "OpenMP Threads per Process:" << threads << "\n";
            cout << left << setw(32) << "Rows per Process:"
                 << N / procs << (N % procs ? " or " + to_string(N / procs + 1) : "") << "\n";
            cout << left << setw(32) << "Test Problem:"
                 << (problem == Problem::Sine ? "sine (single mode)"
                                              : "random field, seed " + to_string(seed)) << "\n";
            cout << left << setw(32) << "Tolerance:" << scientific << setprecision(1) << tol << "\n";
            cout << "----------------------------------------------------\n";
            cout << left << setw(32) << "CG Iterations:" << res.iterations << "\n";
            cout << left << setw(32) << "Execution Time:" << fixed << setprecision(6) << time_max << " seconds\n";
            cout << left << setw(32) << "Communication Time (max rank):" << comm_max << " seconds\n";
            cout << scientific << setprecision(6);
            cout << left << setw(32) << "Relative Residual (CG):" << res.relative_residual << "\n";
            cout << left << setw(32) << "True Residual ||b-Ax||/||b||:" << true_res << "\n";
            cout << left << setw(32) << "Relative Error:" << rel_error << "\n";
            cout << "----------------------------------------------------\n";
            cout << left << setw(32) << "Convergence Status:" << (success ? "SUCCESS" : "FAILED") << "\n";
            cout << "====================================================\n\n";
        }
    }

    MPI_Finalize();
    return success ? 0 : 2;
}
