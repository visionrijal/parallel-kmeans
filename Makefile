# Same flags for every build, so timings are comparable across versions.
# No -ffast-math / -march=native: they change FP results or codegen per host.
CC     = gcc
MPICC  = mpicc
CFLAGS = -O2 -std=c11 -Wall -Wextra
LDLIBS = -lm

COMMON = src/common.c src/common.h

.PHONY: all seq omp mpi clean
all: seq omp mpi
seq: kmeans_seq
omp: kmeans_omp
mpi: kmeans_mpi

kmeans_seq: src/kmeans_seq.c $(COMMON)
	$(CC) $(CFLAGS) -o $@ src/kmeans_seq.c src/common.c $(LDLIBS)

kmeans_omp: src/kmeans_omp.c $(COMMON)
	$(CC) $(CFLAGS) -fopenmp -o $@ src/kmeans_omp.c src/common.c $(LDLIBS)

kmeans_mpi: src/kmeans_mpi.c $(COMMON)
	$(MPICC) $(CFLAGS) -o $@ src/kmeans_mpi.c src/common.c $(LDLIBS)

clean:
	rm -f kmeans_seq kmeans_omp kmeans_mpi
