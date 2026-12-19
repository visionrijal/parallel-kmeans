#!/bin/bash
# Correctness suite: run before any timing.
#   scripts/test_correctness.sh
# 1. The sequential result must match the known answer: blobs are far apart,
#    so cluster c holds exactly the points with i mod K == c.
# 2. Every OpenMP and MPI run must match the sequential run: identical cluster
#    counts, centroids and inertia within relative tolerance 1e-9 (summation
#    order changes with the number of workers).
# Cases use N not divisible by 3 or 16, so uneven chunks/blocks are tested.
set -u
cd "$(dirname "$0")/.."
source scripts/config.sh
make -s seq omp mpi || exit 1
mkdir -p results
LOG=results/correctness.log
TMP=$(mktemp -d)
FAILS=0
CASES=("10007 5 3 10 42" "200003 16 8 10 7")

check() {  # check <description> <check.py args...>
  local out
  out=$(python3 scripts/check.py "${@:2}")
  [ $? -ne 0 ] && FAILS=$((FAILS + 1))
  echo "$out  [$1]"
}

{
  echo "== correctness, $(date), commit $(git rev-parse --short HEAD 2>/dev/null || echo none)"
  for c in "${CASES[@]}"; do
    echo "-- case N K d iters seed = $c"
    ./kmeans_seq $c > "$TMP/seq.out"
    check "seq known answer" known "$TMP/seq.out"
    for v in local reduction; do
      for t in 1 2 3 4 8 16; do
        OMP_NUM_THREADS=$t ./kmeans_omp $c $v > "$TMP/omp.out"
        check "omp $v T=$t" compare "$TMP/seq.out" "$TMP/omp.out"
      done
    done
    for p in 1 2 3 4 8 16; do
      timeout 300 mpiexec $MPI_BIND -n $p ./kmeans_mpi $c > "$TMP/mpi.out" 2>&1
      check "mpi P=$p" compare "$TMP/seq.out" "$TMP/mpi.out"
    done
  done
  echo "== failures: $FAILS"
} 2>&1 | tee "$LOG"
rm -rf "$TMP"
[ "$FAILS" -eq 0 ]
