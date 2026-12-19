# Parallel k-means in C: sequential, OpenMP and MPI

The same k-means clustering algorithm written three ways: a plain sequential
C program, a shared-memory version with **OpenMP**, and a distributed-memory
version with **MPI**. I built it to learn parallel programming: how to split
work across threads and processes, how to keep parallel results correct, and
how to measure whether the parallel version is actually faster.

All three programs solve the same problem on the same data, so you can run
them side by side and compare them directly.

## What the program does

It runs Lloyd's k-means for a fixed number of iterations:

1. Assign every point to its nearest centroid (squared Euclidean distance;
   ties go to the lowest centroid index).
2. Add up the coordinates and the number of points assigned to each cluster.
3. Move each centroid to the mean of its points. A cluster with no points
   keeps its old centroid.

A fixed iteration count, rather than "stop when nothing changes", means every
version does exactly the same amount of work. That makes timing comparisons fair.

The input is synthetic: K well-separated Gaussian blobs in d dimensions. Each
coordinate comes from a hash of (seed, point index, dimension). There is no
running random-number state, so any thread or process can generate any range
of points on its own, and the dataset is identical for every worker count.

## Parallel versions

**OpenMP** ([src/kmeans_omp.c](src/kmeans_omp.c)): threads split the points
with `schedule(static)`. The difficult part is step 2: many threads adding into
the same K sums. The program has two ways to handle it, chosen on the command line:

- `local`: each thread has its own accumulator array, padded so that two
  threads never write to the same cache line (avoids *false sharing*). The
  arrays are merged after the loop.
- `reduction`: an OpenMP array reduction, `reduction(+: acc[:len])`, which
  leaves the private copies and the merge to the runtime.

**MPI** ([src/kmeans_mpi.c](src/kmeans_mpi.c)): each rank owns a contiguous
block of about N/P points and generates them itself, so no data is sent at the
start. Every rank keeps a full copy of the centroids. Each iteration, every rank
computes partial sums for its block, then a single `MPI_Allreduce` combines
them. The sums and counts are packed into one buffer of K·d + K doubles. After
that, every rank computes the same new centroids. The message size depends on
K and d, not on N.

Shared code ([src/common.c](src/common.c)) holds the data generator, the
distance function and the centroid update. Using one copy means all three
versions generate the same data and use the same arithmetic.

## Concepts this project covers

- **Decomposition**: splitting the data by loop iterations (OpenMP) and by
  contiguous blocks with remainder handling (MPI).
- **Shared vs distributed memory**: threads share one array of points; ranks
  each hold only their own block and exchange partial results.
- **Races and how to avoid them**: thread-private accumulators, padding
  against false sharing, and OpenMP reductions.
- **Collective communication**: in-place `MPI_Allreduce`, with every rank
  calling it the same number of times.
- **Reproducibility**: counter-based random generation, so the data does not
  depend on how many workers there are.
- **Floating-point non-associativity**: parallel sums add numbers in a
  different order, so results differ in the last few bits. Correctness is
  checked with a tolerance, not with `==`.
- **Measuring performance**: what is inside and outside the timed region, a
  barrier before the MPI timer, the slowest rank's time as the run time,
  several trials with the median reported, speedup S = T_seq / T_P and
  efficiency E = S / P.
- **Hardware effects**: thread and process pinning, turbo frequency dropping
  as more cores are busy, oversubscription, and load imbalance on a hybrid
  CPU where performance and efficiency cores run at different speeds.

## Build

Needs gcc with OpenMP, an MPI implementation (developed with MPICH), and
Python 3 for the check scripts.

```sh
make            # builds kmeans_seq, kmeans_omp, kmeans_mpi
```

All builds use the same flags (`-O2 -std=c11 -Wall -Wextra`). There is no
`-ffast-math` or `-march=native`, so floating-point results stay comparable
across versions.

## Run

Arguments for all three programs: `N K d iterations seed`.

```sh
./kmeans_seq 1000000 8 8 50 42
OMP_NUM_THREADS=8 ./kmeans_omp 1000000 8 8 50 42 reduction   # or: local
mpiexec -n 4 ./kmeans_mpi 1000000 8 8 50 42
```

Each program prints one `RESULT` line with the timing, final inertia (sum of
squared distances), cluster sizes and centroids. The OpenMP version also prints
the number of active threads. The MPI version prints which host each rank ran
on and how long each rank spent in the Allreduce.

## Checking correctness

```sh
scripts/test_correctness.sh
```

This runs small cases with several thread and rank counts, including odd ones
such as 3, so the blocks don't divide evenly. It checks each result in two ways
([scripts/check.py](scripts/check.py)):

- **Known answer**: the generator puts point i in blob i mod K, and the blobs
  are far apart, so the cluster sizes are known in advance and must match exactly.
- **Against the sequential version**: cluster sizes must be identical, and
  centroids and inertia must agree within a relative tolerance of 1e-9.

## Benchmarking scripts

To measure scaling on your own machine:

| script | what it does |
|---|---|
| [scripts/config.sh](scripts/config.sh) | workload sizes, worker counts (1–16), trials, pinning settings |
| [scripts/bench.sh](scripts/bench.sh) | runs every configuration, with trials interleaved; saves each run's output and an environment snapshot |
| [scripts/check_run.sh](scripts/check_run.sh) | checks every benchmark run against the sequential result |
| [scripts/parse_results.py](scripts/parse_results.py) | computes medians, speedup and efficiency from the logs into CSV/Markdown |
| [scripts/plot_results.py](scripts/plot_results.py) | speedup/efficiency plots (needs matplotlib) |
| [scripts/diagnostics.sh](scripts/diagnostics.sh) | samples clock speeds under load and sweeps the OpenMP padding size |

Threads and ranks are pinned one per physical core (`OMP_PLACES=cores`,
`OMP_PROC_BIND=close`, `mpiexec -bind-to core`), so both versions place their
workers the same way.

## Layout

```
src/       common.c/.h (generator, distance, update), kmeans_seq.c, kmeans_omp.c, kmeans_mpi.c
scripts/   correctness tests, benchmark runner, parsing and plotting
Makefile
```

## License

MIT, see [LICENSE](LICENSE).
