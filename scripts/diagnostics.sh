#!/bin/bash
# Two small experiments that explain the benchmark results (about 2 minutes).
#   scripts/diagnostics.sh       -> results/diagnostics.txt
# 1. Clock speed: average frequency of a P-core and an E-core while the
#    sequential program, 8 threads and 16 threads run (turbo drops as more
#    cores are busy, so per-core speed is not constant).
# 2. Stride sweep: the 'local' OpenMP variant with its per-thread accumulator
#    rounded up to 8, 16, 32, 128 and 512 doubles (stride 576, 640, 768, 1024
#    and 4096 bytes for K=8, d=8), against the reduction variant.
cd "$(dirname "$0")/.."
source scripts/config.sh
make -s seq omp || exit 1
PADS="8 16 32 128 512"
for b in $PADS; do
  gcc -O2 -std=c11 -Wall -Wextra -fopenmp -DCACHE_LINE_DOUBLES=$b \
      -o kmeans_omp_pad$b src/kmeans_omp.c src/common.c -lm || exit 1
done
OUT=results/diagnostics.txt
mhz() { echo $(( $(cat /sys/devices/system/cpu/cpu$1/cpufreq/scaling_cur_freq) / 1000 )); }
sample() {  # sample <label> <command...>: run it, read clocks every 0.5 s from 1 s on
  "${@:2}" > /dev/null & local pid=$! p=0 e=0 n=0
  sleep 1
  while kill -0 $pid 2>/dev/null; do
    p=$((p + $(mhz 0))); e=$((e + $(mhz 16))); n=$((n + 1)); sleep 0.5
  done
  echo "$1: P-core (cpu0) avg $((p / n)) MHz, E-core (cpu16) avg $((e / n)) MHz, $n samples"
}
t() { "$@" | grep -o ' time=[0-9.]*'; }
{
  echo "== $(date); load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "== 1. clock speed under load (small workload, 200 iterations)"
  sample "sequential (core 0)" taskset -c "$SEQ_CPUS" ./kmeans_seq 1000000 8 8 200 42
  sample "OpenMP 8 threads   " env OMP_NUM_THREADS=8 ./kmeans_omp 1000000 8 8 400 42 reduction
  sample "OpenMP 16 threads  " env OMP_NUM_THREADS=16 ./kmeans_omp 1000000 8 8 600 42 reduction
  echo "== 2. stride sweep, small workload, 300 iterations, 3 trials"
  for trial in 1 2 3; do
    for T in 2 4 8 16; do
      for b in $PADS; do
        stride=$(( (72 + b - 1) / b * b * 8 ))
        echo "trial $trial T=$T local_stride${stride}B $(OMP_NUM_THREADS=$T t ./kmeans_omp_pad$b 1000000 8 8 300 42 local)"
      done
      echo "trial $trial T=$T reduction $(OMP_NUM_THREADS=$T t ./kmeans_omp 1000000 8 8 300 42 reduction)"
    done
  done
} 2>&1 | tee "$OUT"
for b in $PADS; do rm -f kmeans_omp_pad$b; done
# Median time of each stride relative to the reduction variant.
python3 - "$OUT" <<'PY' | tee -a "$OUT"
import re, sys, statistics as st
t = {}
for m in re.finditer(r"T=(\d+) (\S+)  ?time=([\d.]+)", open(sys.argv[1]).read()):
    t.setdefault((int(m[1]), m[2]), []).append(float(m[3]))
names = sorted({n for _, n in t if n != "reduction"}, key=lambda n: int(re.sub(r"\D", "", n)))
print("== median time relative to reduction")
print("T    " + " ".join(f"{n:>18}" for n in names))
for T in sorted({T for T, _ in t}):
    r = st.median(t[(T, "reduction")])
    print(f"{T:<4} " + " ".join(f"{st.median(t[(T, n)]) / r:>18.3f}" for n in names))
PY

