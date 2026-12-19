#!/bin/bash
# Record the machine and software a benchmark ran on.
#   scripts/env_snapshot.sh            (prints to stdout)
cd "$(dirname "$0")/.."
source scripts/config.sh
echo "date: $(date)"
echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
uname -srm
echo "nproc: $(nproc)"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\)|Core\(s\)|Socket|NUMA node\(s\)|max MHz|min MHz|L1d|L2|L3'
echo "== cores (CPU, core, max MHz)"; lscpu -e=CPU,CORE,MAXMHZ
free -h | head -2
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "platform profile: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null)"
gcc --version | head -1
echo "_OPENMP: $(echo | cpp -fopenmp -dM | grep _OPENMP | cut -d' ' -f3)"
mpiexec --version 2>&1 | grep -E 'Version|Release Date' | head -2
echo "OMP_PLACES=$OMP_PLACES OMP_PROC_BIND=$OMP_PROC_BIND MPI_BIND=$MPI_BIND SEQ_CPUS=$SEQ_CPUS"
