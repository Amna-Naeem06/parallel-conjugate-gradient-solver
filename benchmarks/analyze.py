"""
Summarise the sequential baseline benchmark.

Usage (from the project root):
    python3 benchmarks/analyze.py

Reads:   results/baseline_results.csv
Writes:  results/baseline_summary.csv      (median per grid size = T_seq)
         results/sequential_performance.png
"""

import csv
import statistics
import sys

import matplotlib

matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt

INPUT = "results/baseline_results.csv"
SUMMARY = "results/baseline_summary.csv"
FIGURE = "results/sequential_performance.png"

runs = {}  # N -> list of rows

with open(INPUT, newline="") as f:
    for row in csv.DictReader(f):
        if row["version"] != "sequential":
            continue
        runs.setdefault(int(row["N"]), []).append(row)

if not runs:
    sys.exit(f"No sequential rows found in {INPUT}")

summary = []
for n in sorted(runs):
    rows = runs[n]
    times = [float(r["time_s"]) for r in rows]
    iters = [int(r["iterations"]) for r in rows]
    median_t = statistics.median(times)
    median_it = statistics.median(iters)
    summary.append({
        "N": n,
        "unknowns": n * n,
        "runs": len(rows),
        "iterations": int(median_it),
        "median_time_s": median_t,
        "min_time_s": min(times),
        "max_time_s": max(times),
        "time_per_iter_ms": 1000.0 * median_t / median_it if median_it else 0.0,
        "true_residual": max(float(r["true_residual"]) for r in rows),
        "rel_error": max(float(r["rel_error"]) for r in rows),
        "all_converged": all(r["converged"] == "Yes" for r in rows),
    })

# ---- console table ---------------------------------------------------------
print("\nSEQUENTIAL BASELINE (median of runs = T_seq)")
print("-" * 92)
print(f"{'Grid':>11} {'Unknowns':>10} {'Runs':>5} {'Iter':>6} {'Median (s)':>12} "
      f"{'Min (s)':>10} {'Max (s)':>10} {'ms/iter':>9} {'Conv':>5}")
print("-" * 92)
for s in summary:
    print(f"{s['N']:>5} x{s['N']:>5} {s['unknowns']:>10} {s['runs']:>5} {s['iterations']:>6} "
          f"{s['median_time_s']:>12.4f} {s['min_time_s']:>10.4f} {s['max_time_s']:>10.4f} "
          f"{s['time_per_iter_ms']:>9.3f} {'Yes' if s['all_converged'] else 'NO':>5}")
print("-" * 92)

# ---- summary CSV -----------------------------------------------------------
with open(SUMMARY, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    writer.writerows(summary)
print(f"Summary written to {SUMMARY}")

# ---- figure ----------------------------------------------------------------
ns = [s["N"] for s in summary]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(ns, [s["median_time_s"] for s in summary], marker="o", color="#1f5fbf")
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xlabel("Grid size N (N x N unknowns)")
ax1.set_ylabel("Median solve time (s)")
ax1.set_title("Total solve time")
ax1.set_xticks(ns)
ax1.set_xticklabels([str(n) for n in ns])
ax1.grid(True, which="both", alpha=0.3)

ax2.plot(ns, [s["time_per_iter_ms"] for s in summary], marker="s", color="#1f5fbf")
ax2.set_xscale("log", base=2)
ax2.set_yscale("log")
ax2.set_xlabel("Grid size N (N x N unknowns)")
ax2.set_ylabel("Time per CG iteration (ms)")
ax2.set_title("Cost of one CG iteration")
ax2.set_xticks(ns)
ax2.set_xticklabels([str(n) for n in ns])
ax2.grid(True, which="both", alpha=0.3)

fig.suptitle("Sequential matrix-free CG baseline (random test field, tol = 1e-8)")
fig.tight_layout()
fig.savefig(FIGURE, dpi=200, bbox_inches="tight")
print(f"Figure written to {FIGURE}")
