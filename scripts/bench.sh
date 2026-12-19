#!/bin/bash
# Full benchmark on one machine: sequential, OpenMP (both variants) and MPI,
# every worker count, both workloads, TRIALS times.
#   scripts/bench.sh                 (about 20 minutes with the default sizes)
# Every run's output goes to results/run_<time>/; trials are interleaved
# (trial -> size -> configuration) so slow drift (thermal, background load)
# is spread over all configurations instead of biasing one.
set -u
cd "$(dirname "$0")/.."
source scripts/config.sh
make -s seq omp mpi || exit 1
RUN=results/run_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN"
scripts/env_snapshot.sh > "$RUN/env.txt" 2>&1
log() { echo "$(date +%T) $*" | tee -a "$RUN/progress.txt"; }
run() {  # run <log file> <command...>
  timeout "$TIMEOUT" "${@:2}" > "$RUN/$1" 2>&1 || log "  !! exit code $? for $1"
}

for trial in $(seq 1 "$TRIALS"); do
  for s in "${SIZES[@]}"; do
    read -r name n k d iters seed <<< "$s"
    log "trial $trial $name seq"
    run "seq_${name}_t${trial}.log" taskset -c "$SEQ_CPUS" ./kmeans_seq "$n" "$k" "$d" "$iters" "$seed"
    for v in local reduction; do
      for t in $WORKERS; do
        log "trial $trial $name omp_$v T=$t"
        OMP_NUM_THREADS=$t run "omp_${v}_${name}_T${t}_t${trial}.log" \
          ./kmeans_omp "$n" "$k" "$d" "$iters" "$seed" "$v"
      done
    done
    for p in $WORKERS; do
      log "trial $trial $name mpi P=$p"
      run "mpi_${name}_P${p}_t${trial}.log" \
        mpiexec $MPI_BIND -n "$p" ./kmeans_mpi "$n" "$k" "$d" "$iters" "$seed"
    done
  done
done
log "done: $RUN  (next: python3 scripts/parse_results.py)"
