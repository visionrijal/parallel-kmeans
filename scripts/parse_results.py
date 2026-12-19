#!/usr/bin/env python3
"""Turn benchmark logs into result tables (numbers are never retyped by hand).

  python3 scripts/parse_results.py [results/run_<time>]   (default: newest run)

Writes, next to the run folder:
  results/raw.csv      one row per run (every trial)
  results/summary.csv  median per configuration with min/max over trials,
                       speedup S = T_seq / T(P) and efficiency E = S / P
  results/summary.md   the same medians as Markdown tables (for the README)

All implementations ran on the same machine, so one sequential baseline
(median over trials, same workload) is used for OpenMP and MPI alike.
"""
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

FIELDS = ["impl", "N", "K", "d", "iters", "workers", "trial", "time",
          "time_comm", "time_comm_min", "time_merge", "file"]


def read_runs(run_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.log"))):
        with open(path) as f:
            lines = f.readlines()
        result = [l for l in lines if l.startswith("RESULT ")]
        if not result:
            print("warning: no RESULT in", path, "(failed or timed out run)")
            continue
        kv = dict(item.split("=", 1) for item in result[0].split()[1:])
        row = {k: kv.get(k, "") for k in FIELDS}
        row["file"] = path
        row["trial"] = path.rsplit("_t", 1)[1].split(".")[0]
        # MPI: each rank's own time inside MPI_Allreduce. The smallest one is
        # closest to the cost of the collective itself; time_comm is the largest.
        rank_comm = [float(l.split("time_comm=")[1]) for l in lines
                     if l.startswith("RANKCOMM ")]
        if rank_comm:
            row["time_comm_min"] = "%.6f" % min(rank_comm)
        rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["N"]), r["K"], r["d"], r["iters"], r["impl"], int(r["workers"]))].append(r)

    def med(rs, field):
        vals = [float(r[field]) for r in rs if r[field] != ""]
        return statistics.median(vals) if vals else None

    out = []
    for key in sorted(groups):
        n, k, d, iters, impl, p = key
        rs = groups[key]
        seq = groups.get((n, k, d, iters, "seq", 1))
        t = med(rs, "time")
        t_seq = med(seq, "time") if seq else None
        aux = med(rs, "time_comm") if impl == "mpi" else med(rs, "time_merge")
        s = t_seq / t if t_seq else None
        out.append({
            "N": n, "K": k, "d": d, "iters": iters, "impl": impl, "workers": p,
            "trials": len(rs),
            "median_time": "%.4f" % t,
            "min_time": "%.4f" % min(float(r["time"]) for r in rs),
            "max_time": "%.4f" % max(float(r["time"]) for r in rs),
            "median_comm_or_merge": "" if aux is None else "%.4f" % aux,
            "aux_fraction": "" if aux is None else "%.4f" % (aux / t),
            "median_comm_min": "" if med(rs, "time_comm_min") is None
                               else "%.4f" % med(rs, "time_comm_min"),
            "baseline_seq_time": "" if t_seq is None else "%.4f" % t_seq,
            "speedup": "" if s is None else "%.3f" % s,
            "efficiency": "" if s is None else "%.3f" % (s / p),
        })
        if len(rs) < 3:
            print("warning: only %d trial(s) for %s" % (len(rs), key))
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_markdown(path, summary):
    """Per-workload tables for the README: median time, speedup, efficiency."""
    by = {(r["N"], r["impl"], r["workers"]): r for r in summary}
    lines = []
    for n in sorted({r["N"] for r in summary}):
        seq = by[(n, "seq", 1)]
        lines += ["**N=%d, K=%s, d=%s, %s iterations** (sequential: %s s)" % (
                      n, seq["K"], seq["d"], seq["iters"], seq["median_time"]), "",
                  "| workers | OpenMP reduction | OpenMP local | MPI | MPI time in Allreduce |",
                  "|---:|---:|---:|---:|---:|"]
        for p in sorted({r["workers"] for r in summary if r["impl"] == "mpi"}):
            cells = []
            for impl in ("omp_reduction", "omp_local", "mpi"):
                r = by[(n, impl, p)]
                cells.append("%.2f s, S=%.2f, E=%.2f" % (
                    float(r["median_time"]), float(r["speedup"]), float(r["efficiency"])))
            m = by[(n, "mpi", p)]
            cells.append("%.3f s (%.1f%%)" % (float(m["median_comm_or_merge"]),
                                              100 * float(m["aux_fraction"])))
            lines.append("| %d | %s |" % (p, " | ".join(cells)))
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    runs = sorted(glob.glob("results/run_*"))
    run_dir = sys.argv[1] if len(sys.argv) > 1 else (runs[-1] if runs else None)
    if not run_dir:
        sys.exit("no results/run_* folder; run scripts/bench.sh first")
    rows = read_runs(run_dir)
    summary = summarize(rows)
    write_csv("results/raw.csv", rows, FIELDS)
    write_csv("results/summary.csv", summary, list(summary[0]))
    write_markdown("results/summary.md", summary)
    print("from", run_dir)
    fmt = "%-8s %-14s %3s %3s %9s %9s %9s %9s %7s %6s"
    print(fmt % ("N", "impl", "P", "n", "time", "min", "max", "aux", "S", "E"))
    for r in summary:
        print(fmt % (r["N"], r["impl"], r["workers"], r["trials"], r["median_time"],
                     r["min_time"], r["max_time"], r["median_comm_or_merge"],
                     r["speedup"], r["efficiency"]))
    print("wrote results/raw.csv, results/summary.csv and results/summary.md")
