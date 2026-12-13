"""
Phase 3 analysis: correctness of MPI / hybrid vs sequential, strong scaling,
paradigm comparison and weak scaling.

Usage (from the project root):
    python3 benchmarks/compare_phase3.py

Reads (missing files are skipped):
    results/baseline_results.csv    sequential baseline       (Phase 1/2)
    results/omp_results.csv         OpenMP strong scaling     (Phase 2)
    results/mpi_strong.csv          pure MPI strong scaling   (Phase 3)
    results/hybrid_strong.csv       MPI + OpenMP              (Phase 3)
    results/weak_mpi.csv, results/weak_omp.csv   weak scaling (Phase 3)

Writes:
    results/phase3_correctness.csv, results/phase3_strong.csv,
    results/phase3_weak.csv, results/phase3_tables.md,
    results/phase3_strong_speedup.png, results/phase3_comm_fraction.png,
    results/phase3_weak_scaling.png

Definitions:
    S = T_seq / T_workers,  E = S / workers   (workers = procs x threads)
    comm fraction = comm_s / time_s  (time the slowest rank spent waiting
                    in halo exchange + Allreduce, as a share of solve time)
    weak efficiency = (time per iteration at 1 worker) / (time per iteration at P)
    Weak scaling uses time PER ITERATION because CG needs more iterations
    on a larger grid (iterations grow with N), which is a property of the
    algorithm, not of the parallelisation.
"""

import csv
import os
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ERR_TOL, ITER_TOL = 1e-6, 2
R = "results/"


def load(name):
    path = R + name
    if not os.path.exists(path):
        print(f"(skipping {path}: not found)")
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("problem", "random") == "random"]


med = statistics.median

# ---- sequential reference ---------------------------------------------------
seq_rows = [r for r in load("baseline_results.csv") if r["version"] == "sequential"]
if not seq_rows:
    sys.exit("Need results/baseline_results.csv (run benchmarks/benchmark.sh).")
seq = {}
for n in {int(r["N"]) for r in seq_rows}:
    rows = [r for r in seq_rows if int(r["N"]) == n]
    seq[n] = {"time": med(float(r["time_s"]) for r in rows),
              "iters": int(med(int(r["iterations"]) for r in rows)),
              "error": float(rows[0]["rel_error"])}

# ---- unify all strong-scaling rows -----------------------------------------
# key = (version, N, procs, threads) -> list of rows
groups = defaultdict(list)
for r in load("omp_results.csv"):
    groups[(r["version"], int(r["N"]), 1, int(r["threads"]))].append(r)
for r in load("mpi_strong.csv") + load("hybrid_strong.csv"):
    groups[(r["version"], int(r["N"]), int(r["procs"]), int(r["threads_per_proc"]))].append(r)

# ---- correctness ------------------------------------------------------------
correct = []
for (v, n, p, t), rows in sorted(groups.items()):
    if n not in seq or v.startswith("omp"):
        continue
    its = [int(r["iterations"]) for r in rows]
    errs = [float(r["rel_error"]) for r in rows]
    d_err = max(abs(e - seq[n]["error"]) for e in errs)
    d_it = max(abs(i - seq[n]["iters"]) for i in its)
    ok = all(r["converged"] == "Yes" for r in rows) and d_err < ERR_TOL and d_it <= ITER_TOL
    correct.append({"version": v, "N": n, "procs": p, "threads": t, "runs": len(rows),
                    "iter_seq": seq[n]["iters"], "iter_par": int(med(its)),
                    "max_iter_diff": d_it, "err_seq": seq[n]["error"], "max_err_diff": d_err,
                    "true_residual": max(float(r["true_residual"]) for r in rows),
                    "result": "PASS" if ok else "FAIL"})

# ---- strong scaling summary --------------------------------------------------
strong = []
for (v, n, p, t), rows in sorted(groups.items()):
    if n not in seq:
        continue
    tm = med(float(r["time_s"]) for r in rows)
    comm = med(float(r["comm_s"]) for r in rows) if "comm_s" in rows[0] else float("nan")
    w = p * t
    s = seq[n]["time"] / tm
    strong.append({"version": v, "N": n, "procs": p, "threads": t, "workers": w,
                   "runs": len(rows), "T_seq_s": seq[n]["time"], "T_s": tm,
                   "speedup": s, "efficiency": s / w,
                   "comm_s": comm, "comm_fraction": comm / tm if comm == comm else float("nan"),
                   "ms_per_iter": 1000 * tm / int(rows[0]["iterations"])})

# ---- weak scaling -------------------------------------------------------------
weak = []
wg = defaultdict(list)
for r in load("weak_mpi.csv"):
    wg[(r["version"], int(r["procs"]) * int(r["threads_per_proc"]), int(r["N"]))].append(r)
for r in load("weak_omp.csv"):
    wg[(r["version"], int(r["threads"]), int(r["N"]))].append(r)
base_tpi = {}
for (v, w, n), rows in sorted(wg.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    tm = med(float(r["time_s"]) for r in rows)
    it = int(med(int(r["iterations"]) for r in rows))
    tpi = 1000 * tm / it
    if w == 1:
        base_tpi[v] = tpi
    comm = med(float(r["comm_s"]) for r in rows) if "comm_s" in rows[0] else float("nan")
    weak.append({"version": v, "workers": w, "N": n, "points_per_worker": n * n // w,
                 "iterations": it, "T_s": tm, "ms_per_iter": tpi,
                 "comm_fraction": comm / tm if comm == comm else float("nan"),
                 "converged": all(r["converged"] == "Yes" for r in rows)})
for row in weak:
    b = base_tpi.get(row["version"])
    row["weak_efficiency"] = b / row["ms_per_iter"] if b else float("nan")


def write_csv(name, rows):
    if rows:
        with open(R + name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)


write_csv("phase3_correctness.csv", correct)
write_csv("phase3_strong.csv", strong)
write_csv("phase3_weak.csv", weak)

# ---- console + markdown -------------------------------------------------------
md = []
fmt_pct = lambda x: "-" if x != x else f"{100 * x:.0f}%"

print("\nCORRECTNESS vs sequential (MPI and hybrid)")
md += ["## Correctness vs sequential (MPI and hybrid)", "",
       "| Version | N | Configs | Iter (seq) | Iter (par) range | Max abs error diff | Max true residual | Result |",
       "|---|---|---|---|---|---|---|---|"]
by_vn = defaultdict(list)
for c in correct:
    by_vn[(c["version"], c["N"])].append(c)
for (v, n), cs in sorted(by_vn.items()):
    lo, hi = min(c["iter_par"] for c in cs), max(c["iter_par"] for c in cs)
    npass = sum(c["result"] == "PASS" for c in cs)
    line = (f"| {v} | {n} | {len(cs)} | {cs[0]['iter_seq']} | {lo}-{hi} | "
            f"{max(c['max_err_diff'] for c in cs):.1e} | {max(c['true_residual'] for c in cs):.3e} | "
            f"{npass}/{len(cs)} PASS |")
    md.append(line)
    print(f"  {v:<11} N={n:<5} configs={len(cs):<3} iter seq={cs[0]['iter_seq']:<5} par={lo}-{hi:<6} "
          f"max|err diff|={max(c['max_err_diff'] for c in cs):.1e}  {npass}/{len(cs)} PASS")
n_fail = sum(c["result"] == "FAIL" for c in correct)
print(f"  TOTAL: {len(correct) - n_fail} PASS, {n_fail} FAIL")

for n in sorted({s["N"] for s in strong}):
    print(f"\nSTRONG SCALING  N = {n}   T_seq = {seq[n]['time']:.3f} s")
    print(f"  {'version':<11}{'PxT':>7}{'workers':>8}{'T (s)':>10}{'S':>7}{'E':>7}{'comm':>7}{'ms/it':>9}")
    md += ["", f"## Strong scaling, N = {n} (T_seq = {seq[n]['time']:.3f} s)", "",
           "| Version | P x T | Workers | T (s) | Speedup | Efficiency | Comm. share | ms / iter |",
           "|---|---|---|---|---|---|---|---|"]
    for s in strong:
        if s["N"] != n:
            continue
        print(f"  {s['version']:<11}{str(s['procs']) + 'x' + str(s['threads']):>7}{s['workers']:>8}"
              f"{s['T_s']:>10.3f}{s['speedup']:>7.2f}{s['efficiency']:>7.2f}"
              f"{fmt_pct(s['comm_fraction']):>7}{s['ms_per_iter']:>9.3f}")
        md.append(f"| {s['version']} | {s['procs']}x{s['threads']} | {s['workers']} | {s['T_s']:.3f} | "
                  f"{s['speedup']:.2f} | {s['efficiency']:.2f} | {fmt_pct(s['comm_fraction'])} | {s['ms_per_iter']:.3f} |")

# best configuration per version and N
print("\nBEST CONFIGURATION PER PARADIGM")
md += ["", "## Best configuration per paradigm", "",
       "| N | Version | Best P x T | T (s) | Speedup | Efficiency | Comm. share |", "|---|---|---|---|---|---|---|"]
for n in sorted({s["N"] for s in strong}):
    for v in sorted({s["version"] for s in strong if s["N"] == n}):
        b = min((s for s in strong if s["N"] == n and s["version"] == v), key=lambda s: s["T_s"])
        print(f"  N={n:<5} {v:<11} {b['procs']}x{b['threads']:<4} T={b['T_s']:.3f}s  S={b['speedup']:.2f}  "
              f"E={b['efficiency']:.2f}  comm={fmt_pct(b['comm_fraction'])}")
        md.append(f"| {n} | {v} | {b['procs']}x{b['threads']} | {b['T_s']:.3f} | {b['speedup']:.2f} | "
                  f"{b['efficiency']:.2f} | {fmt_pct(b['comm_fraction'])} |")

if weak:
    print("\nWEAK SCALING (N = 512 x sqrt(workers); time per iteration)")
    md += ["", "## Weak scaling (constant points per worker)", "",
           "| Version | Workers | N | Points / worker | Iterations | ms / iter | Weak efficiency | Comm. share |",
           "|---|---|---|---|---|---|---|---|"]
    for w in weak:
        print(f"  {w['version']:<11} P={w['workers']:<3} N={w['N']:<5} iters={w['iterations']:<5} "
              f"ms/it={w['ms_per_iter']:.3f}  E_weak={w['weak_efficiency']:.2f}  comm={fmt_pct(w['comm_fraction'])}")
        md.append(f"| {w['version']} | {w['workers']} | {w['N']} | {w['points_per_worker']:,} | {w['iterations']} | "
                  f"{w['ms_per_iter']:.3f} | {w['weak_efficiency']:.2f} | {fmt_pct(w['comm_fraction'])} |")

with open(R + "phase3_tables.md", "w") as f:
    f.write("\n".join(md) + "\n")

# ---- plots --------------------------------------------------------------------
style = {"omp_v1": ("#9aa5b8", ":", "o"), "omp_v2": ("#1a2b54", "-", "s"),
         "mpi_std": ("#b8902a", "-", "^"), "mpi_sr": ("#d9772b", "--", "v"),
         "hybrid_std": ("#4a7fc1", "-", "D"), "hybrid_sr": ("#7aa6d9", "--", "d")}
sizes = sorted({s["N"] for s in strong})
if strong:
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.8), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        maxw = max(s["workers"] for s in strong if s["N"] == n)
        ax.plot([1, maxw], [1, maxw], ":", color="grey", lw=1, label="ideal")
        for v in sorted({s["version"] for s in strong if s["N"] == n}):
            pts = sorted((s["workers"], s["speedup"]) for s in strong if s["N"] == n and s["version"] == v)
            c, ls, m = style.get(v, ("black", "-", "o"))
            ax.plot([a for a, _ in pts], [b for _, b in pts], ls=ls, marker=m, ms=4, color=c, label=v)
        ax.set_title(f"N = {n}", fontsize=11)
        ax.set_xlabel("Workers (processes x threads)")
        ax.set_ylim(0, max(4.5, max(s["speedup"] for s in strong if s["N"] == n) * 1.2))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Speedup vs sequential")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(R + "phase3_strong_speedup.png", dpi=200)
    plt.close(fig)

    mpi_pts = [s for s in strong if s["version"].startswith("mpi") and s["comm_fraction"] == s["comm_fraction"]]
    if mpi_pts:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for n, col in zip(sizes, ["#1a2b54", "#b8902a", "#4a7fc1"]):
            for v, ls in (("mpi_std", "-"), ("mpi_sr", "--")):
                pts = sorted((s["procs"], 100 * s["comm_fraction"]) for s in mpi_pts if s["N"] == n and s["version"] == v)
                if pts:
                    ax.plot([a for a, _ in pts], [b for _, b in pts], ls=ls, marker="o", ms=3.5, color=col, label=f"{v}, N={n}")
        ax.set_xlabel("MPI processes")
        ax.set_ylabel("Communication share of time (%)")
        ax.set_title("Time spent waiting in halo exchange + Allreduce", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(R + "phase3_comm_fraction.png", dpi=200)
        plt.close(fig)

if weak:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.axhline(1, ls=":", color="grey", label="ideal")
    for v in sorted({w["version"] for w in weak}):
        pts = sorted((w["workers"], w["weak_efficiency"]) for w in weak if w["version"] == v)
        c, ls, m = style.get(v, ("black", "-", "o"))
        ax.plot([a for a, _ in pts], [b for _, b in pts], ls=ls, marker=m, ms=4, color=c, label=v)
    ax.set_xlabel("Workers (N grows as 512 x sqrt(workers))")
    ax.set_ylabel("Weak-scaling efficiency")
    ax.set_ylim(0, 1.2)
    ax.set_title("Weak scaling: time per iteration, constant work per worker", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R + "phase3_weak_scaling.png", dpi=200)
    plt.close(fig)

print("\nWritten: results/phase3_*.csv, results/phase3_tables.md, results/phase3_*.png")
