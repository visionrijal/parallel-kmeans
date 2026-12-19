#!/bin/bash
# Check every timed run of a benchmark against the sequential run of the same
# workload and trial (exact counts, centroids and inertia within 1e-9).
#   scripts/check_run.sh [results/run_<time>]     (default: newest run)
# Writes <run>/check.txt; exit status 1 if any run fails or has no result.
cd "$(dirname "$0")/.."
RUN=${1:-$(ls -d results/run_* | tail -1)}
fail=0
tmp=$(mktemp)
{
  for f in "$RUN"/omp_*.log "$RUN"/mpi_*.log; do
    b=$(basename "$f" .log)
    size=$(echo "$b" | grep -o 'small\|large')
    trial=${b##*_}
    if python3 scripts/check.py compare "$RUN/seq_${size}_${trial}.log" "$f" > "$tmp" 2>&1; then
      echo "$(cat "$tmp")  [$b]"
    else
      echo "FAIL $(cat "$tmp")  [$b]"; fail=$((fail + 1))
    fi
  done
  echo "== checked $(ls "$RUN"/omp_*.log "$RUN"/mpi_*.log | wc -l) runs, failures: $fail"
} > "$RUN/check.txt"
rm -f "$tmp"
cat "$RUN/check.txt"
grep -q "failures: 0$" "$RUN/check.txt"
