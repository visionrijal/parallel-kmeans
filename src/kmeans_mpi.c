/*
 * kmeans_mpi.c - distributed-memory k-means with MPI.
 * Usage: mpiexec -n P ./kmeans_mpi N K d iters seed
 * Each rank owns ~N/P points, replicates K centroids, and syncs via one MPI_Allreduce(SUM).
 */
#include "common.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_placement(int rank, int size)
{
    char name[MPI_MAX_PROCESSOR_NAME] = {0};
    int len;
    MPI_Get_processor_name(name, &len);

    char *all = NULL;
    if (rank == 0)
        all = malloc((size_t)size * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               all, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; r++)
            printf("PLACEMENT rank=%d host=%s\n", r, &all[r * MPI_MAX_PROCESSOR_NAME]);
        free(all);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Params p;
    if (parse_params(argc, argv, &p) != 0) {
        if (rank == 0)
            fprintf(stderr, "usage: %s N K d iters seed\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    /* Block bounds: first (N mod P) ranks get one extra point. */
    long base = p.n / size, rem = p.n % size;
    long count = base + (rank < rem ? 1 : 0);
    long first = rank * base + (rank < rem ? rank : rem);

    int len = acc_len(&p);
    double *x = malloc(sizeof(double) * (count > 0 ? count : 1) * p.d);
    double *cent = malloc(sizeof(double) * p.k * p.d);
    double *acc = malloc(sizeof(double) * len);
    long *counts = calloc(p.k, sizeof(long));
    if (!x || !cent || !acc || !counts) {
        fprintf(stderr, "rank %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    generate_points(&p, first, count, x);
    generate_points(&p, 0, p.k, cent); /* initial centroids = first K points */

    print_placement(rank, size);

    /* Start together so data generation skew is excluded from iteration timing. */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comm = 0.0;
    double t0 = MPI_Wtime();
    for (int it = 0; it < p.iters; it++) {
        memset(acc, 0, sizeof(double) * len);
        for (long i = 0; i < count; i++)
            accumulate_point(&x[i * p.d], cent, p.k, p.d, acc);

        double tc = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, acc, len, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        t_comm += MPI_Wtime() - tc;

        update_centroids(cent, acc, p.k, p.d);
    }
    double elapsed = MPI_Wtime() - t0;

    double max_elapsed, max_comm;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* Per-rank Allreduce time: min approximates pure collective cost; spread shows imbalance wait. */
    double *all_comm = malloc(sizeof(double) * size);
    MPI_Gather(&t_comm, 1, MPI_DOUBLE, all_comm, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0)
        for (int r = 0; r < size; r++)
            printf("RANKCOMM rank=%d time_comm=%.6f\n", r, all_comm[r]);
    free(all_comm);

    double inertia = 0.0, total_inertia = 0.0;
    final_stats(x, count, cent, p.k, p.d, counts, &inertia);
    long *total_counts = calloc(p.k, sizeof(long));
    MPI_Reduce(counts, total_counts, p.k, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&inertia, &total_inertia, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
        print_result("mpi", &p, size, max_elapsed, "time_comm", max_comm,
                     cent, total_counts, total_inertia);

    free(x);
    free(cent);
    free(acc);
    free(counts);
    free(total_counts);
    MPI_Finalize();
    return 0;
}
