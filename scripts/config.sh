# Benchmark settings shared by the scripts (sourced, not executed).

# One workload per line: name N K d iters seed
SIZES=(
  "small  1000000  8 8 600 42"
  "large  2000000 16 8 160 42"
)

WORKERS="1 2 4 8 16"     # OpenMP threads / MPI ranks
TRIALS=${TRIALS:-5}      # trials per configuration; the median is reported
TIMEOUT=${TIMEOUT:-900}  # seconds; kills a stuck run

# Pin worker i to physical core i, identically for both frameworks.
# On a hybrid CPU this fills the performance cores first, then the
# efficiency cores. The sequential baseline runs on core 0 (SEQ_CPUS).
export OMP_PLACES=cores
export OMP_PROC_BIND=close
MPI_BIND="-bind-to core"
SEQ_CPUS=$(lscpu -p=CPU,CORE | awk -F, '!/^#/ && $2==0 {printf "%s%s", s, $1; s=","}')
