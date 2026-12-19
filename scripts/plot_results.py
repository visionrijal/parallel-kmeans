#!/usr/bin/env python3
"""Figures for the README, drawn only from results/summary.csv.

  python3 scripts/parse_results.py   (first)
  python3 scripts/plot_results.py    (needs matplotlib: pip install matplotlib)

Writes results/figures/*.png:
  scaling.png     speedup and efficiency vs workers, OpenMP and MPI, both sizes
  breakdown.png   MPI: share of the run spent in MPI_Allreduce;
                  OpenMP: local (padded per-thread arrays) vs reduction
Error bars span the fastest to slowest trial.
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

OUT = "results/figures"
SIZES = [(1000000, "small: N=1M, K=8"), (2000000, "large: N=2M, K=16")]
IMPLS = [("omp_reduction", "OpenMP (reduction)", "#2a7ab9", "s", "-"),
         ("omp_local", "OpenMP (padded local arrays)", "#7fb3d5", "o", "--"),
         ("mpi", "MPI (Allreduce)", "#d1495b", "^", "-")]
TICKS = [1, 2, 4, 8, 16]


def load():
    rows = defaultdict(list)  # (N, impl) -> rows sorted by workers
    with open("results/summary.csv") as f:
        for r in csv.DictReader(f):
            rows[(int(r["N"]), r["impl"])].append(r)
    for v in rows.values():
        v.sort(key=lambda r: int(r["workers"]))
    return rows


def ecore_band(ax, top):
    # Workers 9-16 run on the efficiency cores (see scripts/config.sh).
    ax.axvspan(11.3, 22, color="grey", alpha=0.10, lw=0)
    ax.text(11.8, top, "E-cores\nin use", fontsize=8, va="top", color="#555")


def log2_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(TICKS)
    ax.set_xticklabels([str(t) for t in TICKS])
    ax.set_xlim(0.8, 20)
    ax.grid(True, alpha=0.3)


def fig_scaling(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for col, (n, title) in enumerate(SIZES):
        ax_s, ax_e = axes[0][col], axes[1][col]
        for impl, label, color, marker, ls in IMPLS:
            rs = rows[(n, impl)]
            p = [int(r["workers"]) for r in rs]
            t_seq = float(rs[0]["baseline_seq_time"])
            s = [t_seq / float(r["median_time"]) for r in rs]
            lo = [si - t_seq / float(r["max_time"]) for si, r in zip(s, rs)]
            hi = [t_seq / float(r["min_time"]) - si for si, r in zip(s, rs)]
            ax_s.errorbar(p, s, yerr=[lo, hi], label=label, color=color,
                          marker=marker, linestyle=ls, capsize=3)
            ax_e.plot(p, [si / pi for si, pi in zip(s, p)], label=label,
                      color=color, marker=marker, linestyle=ls)
        ax_s.plot(TICKS, TICKS, "k:", lw=1, label="ideal")
        ax_e.axhline(1.0, color="k", linestyle=":", lw=1)
        ax_s.set_title(title)
        ax_s.set_ylim(0, 16.5)
        ax_e.set_ylim(0, 1.15)
        ax_s.set_ylabel("speedup over sequential")
        ax_e.set_ylabel("efficiency (speedup / workers)")
        ax_e.set_xlabel("workers (threads or ranks)")
        for ax, top in ((ax_s, 16), (ax_e, 1.12)):
            log2_axis(ax)
            ecore_band(ax, top)
    axes[0][0].legend(fontsize=8, loc="upper left")
    save(fig, "scaling")


def fig_breakdown(rows):
    fig, (ax_m, ax_o) = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {1000000: "#2a7ab9", 2000000: "#d1495b"}
    for n, title in SIZES:
        rs = rows[(n, "mpi")]
        ax_m.plot([int(r["workers"]) for r in rs],
                  [100 * float(r["aux_fraction"]) for r in rs],
                  marker="o", color=colors[n], label=title)
        loc, red = rows[(n, "omp_local")], rows[(n, "omp_reduction")]
        ax_o.plot([int(r["workers"]) for r in loc],
                  [float(a["median_time"]) / float(b["median_time"]) for a, b in zip(loc, red)],
                  marker="o", color=colors[n], label=title)
    ax_m.set_ylabel("% of run time in MPI_Allreduce\n(rank with the most)")
    ax_m.set_title("MPI: time inside the collective")
    ax_m.set_ylim(bottom=0)
    ax_o.axhline(1.0, color="k", linestyle=":", lw=1)
    ax_o.set_ylabel("time(local) / time(reduction)")
    ax_o.set_title("OpenMP: padded local arrays vs reduction")
    for ax in (ax_m, ax_o):
        log2_axis(ax)
        ax.set_xlabel("workers")
        ax.legend(fontsize=8)
    save(fig, "breakdown")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)
    plt.close(fig)
    print("wrote %s/%s.png" % (OUT, name))


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    os.makedirs(OUT, exist_ok=True)
    rows = load()
    fig_scaling(rows)
    fig_breakdown(rows)
