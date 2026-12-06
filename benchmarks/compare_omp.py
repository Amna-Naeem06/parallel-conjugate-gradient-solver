"""
Phase 2: correctness check + speedup / efficiency for the OpenMP solver.

Usage (from the project root):
    python3 benchmarks/compare_omp.py

Reads:
    results/baseline_results.csv   sequential baseline (benchmark.sh)
    results/omp_results.csv        OpenMP runs (benchmark_omp.sh)

Writes:
    results/omp_correctness.csv    side-by-side check vs sequential
    results/omp_summary.csv        median time, speedup, efficiency, Karp-Flatt
    results/omp_tables.md          the same tables in Markdown (for the report)
    results/omp_speedup.png        speedup vs threads (+ ideal line)
    results/omp_efficiency.png     efficiency vs threads

Definitions:
    T_seq       median time of the SEQUENTIAL program for that N
    T_p         median time of the OpenMP variant with p threads
    S(p)        = T_seq / T_p                       (speedup vs baseline)
    E(p)        = S(p) / p                          (efficiency)
    S_self(p)   = T_variant(1) / T_p                (scaling of the variant itself)
    Karp-Flatt  e = (1/S_self - 1/p) / (1 - 1/p)    (measured serial fraction, p > 1)

Correctness rule (tests/correctness.md): a setting passes when every run
converged, |rel_error - rel_error_seq| < 1e-6 and the iteration count is
within +-2 of the sequential count.
"""

import csv
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEQ_FILE = "results/baseline_results.csv"
OMP_FILE = "results/omp_results.csv"
ERR_TOL = 1e-6
ITER_TOL = 2


def load(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        sys.exit(f"Missing {path}. Run the matching benchmark script first.")


seq_rows = [r for r in load(SEQ_FILE) if r["version"] == "sequential" and r["problem"] == "random"]
omp_rows = [r for r in load(OMP_FILE) if r["version"].startswith("omp_") and r["problem"] == "random"]

if not seq_rows or not omp_rows:
    sys.exit("No usable rows (need problem = random in both files).")

# ---- sequential reference per N --------------------------------------------
seq = {}
by_n = defaultdict(list)
for r in seq_rows:
    by_n[int(r["N"])].append(r)
for n, rows in by_n.items():
    seq[n] = {
        "time": statistics.median(float(r["time_s"]) for r in rows),
        "iters": int(statistics.median(int(r["iterations"]) for r in rows)),
        "error": float(rows[0]["rel_error"]),
        "true_res": float(rows[0]["true_residual"]),
    }

# ---- OpenMP runs grouped by (variant, N, threads) ---------------------------
groups = defaultdict(list)
for r in omp_rows:
    groups[(r["version"], int(r["N"]), int(r["threads"]))].append(r)

variants = sorted({k[0] for k in groups})
sizes = sorted({k[1] for k in groups if k[1] in seq})
missing = sorted({k[1] for k in groups if k[1] not in seq})
if missing:
    print(f"WARNING: no sequential baseline for N = {missing}; those sizes are skipped.")

# ---- correctness ------------------------------------------------------------
correctness = []
for (v, n, p), rows in sorted(groups.items()):
    if n not in seq:
        continue
    iters = [int(r["iterations"]) for r in rows]
    errs = [float(r["rel_error"]) for r in rows]
    tres = [float(r["true_residual"]) for r in rows]
    max_err_diff = max(abs(e - seq[n]["error"]) for e in errs)
    max_iter_diff = max(abs(i - seq[n]["iters"]) for i in iters)
    ok = (all(r["converged"] == "Yes" for r in rows)
          and max_err_diff < ERR_TOL and max_iter_diff <= ITER_TOL)
    correctness.append({
        "version": v, "N": n, "threads": p, "runs": len(rows),
        "iter_seq": seq[n]["iters"], "iter_par": int(statistics.median(iters)),
        "err_seq": seq[n]["error"], "err_par": errs[0],
        "max_err_diff": max_err_diff,
        "true_res_seq": seq[n]["true_res"], "true_res_par": max(tres),
        "result": "PASS" if ok else "FAIL",
    })

# ---- performance ------------------------------------------------------------
t_med = {k: statistics.median(float(r["time_s"]) for r in rows) for k, rows in groups.items()}

summary = []
for v in variants:
    for n in sizes:
        threads = sorted(p for (vv, nn, p) in groups if vv == v and nn == n)
        t1 = t_med.get((v, n, 1))
        for p in threads:
            tp = t_med[(v, n, p)]
            s = seq[n]["time"] / tp
            s_self = (t1 / tp) if t1 else float("nan")
            kf = ((1 / s_self - 1 / p) / (1 - 1 / p)) if (t1 and p > 1) else float("nan")
            summary.append({
                "version": v, "N": n, "threads": p,
                "runs": len(groups[(v, n, p)]),
                "T_seq_s": seq[n]["time"], "T_p_s": tp,
                "speedup": s, "efficiency": s / p,
                "self_speedup": s_self, "karp_flatt": kf,
            })

# ---- write CSVs -------------------------------------------------------------
def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

write_csv("results/omp_correctness.csv", correctness)
write_csv("results/omp_summary.csv", summary)

# ---- console + markdown tables ---------------------------------------------
md = []

print("\nCORRECTNESS: OpenMP vs sequential (same N, seed 42)")
print("-" * 100)
print(f"{'Version':<8}{'N':>6}{'Thr':>5}{'Iter seq':>10}{'Iter par':>10}"
      f"{'Error seq':>14}{'Error par':>14}{'|diff|':>11}{'TrueRes par':>13}{'Result':>8}")
print("-" * 100)
md += ["## Correctness: OpenMP vs sequential", "",
       "| Version | N | Threads | Iter (seq) | Iter (par) | Rel. error (seq) | Rel. error (par) | abs diff | True residual (par) | Result |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for c in correctness:
    print(f"{c['version']:<8}{c['N']:>6}{c['threads']:>5}{c['iter_seq']:>10}{c['iter_par']:>10}"
          f"{c['err_seq']:>14.6e}{c['err_par']:>14.6e}{c['max_err_diff']:>11.2e}"
          f"{c['true_res_par']:>13.3e}{c['result']:>8}")
    md.append(f"| {c['version']} | {c['N']} | {c['threads']} | {c['iter_seq']} | {c['iter_par']} | "
              f"{c['err_seq']:.6e} | {c['err_par']:.6e} | {c['max_err_diff']:.1e} | "
              f"{c['true_res_par']:.3e} | {c['result']} |")
n_fail = sum(c["result"] == "FAIL" for c in correctness)
print("-" * 100)
print(f"{len(correctness) - n_fail} PASS, {n_fail} FAIL")

print("\nPERFORMANCE (median times)")
md += ["", "## Speedup and efficiency (median of runs)", ""]
for n in sizes:
    print("-" * 92)
    print(f"N = {n} x {n}    T_seq = {seq[n]['time']:.3f} s")
    print(f"{'Version':<8}{'Thr':>5}{'T_p (s)':>11}{'Speedup':>10}{'Effic.':>9}"
          f"{'Self-S':>9}{'Karp-Flatt':>12}")
    md += [f"### N = {n} x {n} (T_seq = {seq[n]['time']:.3f} s)", "",
           "| Version | Threads | T_p (s) | Speedup | Efficiency | Self-speedup | Karp-Flatt e |",
           "|---|---|---|---|---|---|---|"]
    for s in summary:
        if s["N"] != n:
            continue
        kf = "-" if s["threads"] == 1 else f"{s['karp_flatt']:.3f}"
        print(f"{s['version']:<8}{s['threads']:>5}{s['T_p_s']:>11.3f}{s['speedup']:>10.2f}"
              f"{s['efficiency']:>9.2f}{s['self_speedup']:>9.2f}{kf:>12}")
        md.append(f"| {s['version']} | {s['threads']} | {s['T_p_s']:.3f} | {s['speedup']:.2f} | "
                  f"{s['efficiency']:.2f} | {s['self_speedup']:.2f} | {kf} |")
    md.append("")
print("-" * 92)

with open("results/omp_tables.md", "w") as f:
    f.write("\n".join(md) + "\n")

# ---- plots ------------------------------------------------------------------
colors = ["#1f5fbf", "#e07b00", "#2a9d5c", "#b23a48", "#6a4c93"]
styles = {"omp_v1": "--", "omp_v2": "-"}
markers = {"omp_v1": "o", "omp_v2": "s"}
all_p = sorted({s["threads"] for s in summary})


def plot(metric, ylabel, title, path, ideal):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if ideal == "linear":
        ax.plot(all_p, all_p, ":", color="grey", label="ideal (S = p)")
    else:
        ax.axhline(1.0, linestyle=":", color="grey", label="ideal (E = 1)")
    for ci, n in enumerate(sizes):
        for v in variants:
            pts = [(s["threads"], s[metric]) for s in summary if s["N"] == n and s["version"] == v]
            if not pts:
                continue
            ax.plot([a for a, _ in pts], [b for _, b in pts],
                    linestyle=styles.get(v, "-"), marker=markers.get(v, "o"),
                    color=colors[ci % len(colors)], label=f"{v}, N={n}")
    ax.set_xlabel("OpenMP threads (p)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(all_p)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


plot("speedup", "Speedup  S = T_seq / T_p", "OpenMP strong scaling: speedup vs sequential",
     "results/omp_speedup.png", "linear")
plot("efficiency", "Efficiency  E = S / p", "OpenMP strong scaling: efficiency",
     "results/omp_efficiency.png", "flat")

print("\nWritten: results/omp_correctness.csv, results/omp_summary.csv, results/omp_tables.md,")
print("         results/omp_speedup.png, results/omp_efficiency.png")
