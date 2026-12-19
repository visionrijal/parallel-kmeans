/*
 * kmeans_omp.c - shared-memory k-means with OpenMP (static schedule).
 * Usage: OMP_NUM_THREADS=T ./kmeans_omp N K d iters seed [local|reduction]
 * Variants: 'local' pads per-thread accumulators and merges serially (timed);
 *           'reduction' uses OpenMP array-section reduction.
 */
#include "common.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 8 doubles = 64-byte cache line; override with -DCACHE_LINE_DOUBLES=N. */
#ifndef CACHE_LINE_DOUBLES
#define CACHE_LINE_DOUBLES 8
#endif

int main(int argc, char **argv)
{
    Params p;
    if (parse_params(argc, argv, &p) != 0) {
        fprintf(stderr, "usage: %s N K d iters seed [local|reduction]\n",
                argv[0]);
        return 1;
    }
    int use_reduction = (argc > 6 && strcmp(argv[6], "reduction") == 0);
    if (argc > 6 && !use_reduction && strcmp(argv[6], "local") != 0) {
        fprintf(stderr, "variant must be 'local' or 'reduction'\n");
        return 1;
    }

    int len = acc_len(&p);
    int max_threads = omp_get_max_threads();
    /* Pad each thread's slice to whole cache lines to prevent false sharing. */
    int stride = (len + CACHE_LINE_DOUBLES - 1) / CACHE_LINE_DOUBLES * CACHE_LINE_DOUBLES;

    double *x = malloc(sizeof(double) * p.n * p.d);
    double *cent = malloc(sizeof(double) * p.k * p.d);
    double *acc = malloc(sizeof(double) * len);
    double *local = aligned_alloc(64, sizeof(double) * stride * max_threads);
    long *counts = calloc(p.k, sizeof(long));
    if (!x || !cent || !acc || !local || !counts) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    generate_points(&p, 0, p.n, x);
    generate_points(&p, 0, p.k, cent);

    int active = 0;
#pragma omp parallel
    {
#pragma omp single
        active = omp_get_num_threads();
    }
    printf("THREADS active=%d max=%d procs=%d variant=%s\n", active,
           max_threads, omp_get_num_procs(), use_reduction ? "reduction" : "local");

    double t_merge = 0.0;
    double t0 = omp_get_wtime();
    for (int it = 0; it < p.iters; it++) {
        if (!use_reduction) {
#pragma omp parallel
            {
                double *my = &local[omp_get_thread_num() * stride];
                memset(my, 0, sizeof(double) * len);
#pragma omp for schedule(static)
                for (long i = 0; i < p.n; i++)
                    accumulate_point(&x[i * p.d], cent, p.k, p.d, my);
            }

            double tm = omp_get_wtime();
            memset(acc, 0, sizeof(double) * len);
            for (int t = 0; t < active; t++)
                for (int j = 0; j < len; j++)
                    acc[j] += local[t * stride + j];
            t_merge += omp_get_wtime() - tm;
        } else {
            memset(acc, 0, sizeof(double) * len);
#pragma omp parallel for schedule(static) reduction(+ : acc[:len])
            for (long i = 0; i < p.n; i++)
                accumulate_point(&x[i * p.d], cent, p.k, p.d, acc);
        }
        update_centroids(cent, acc, p.k, p.d);
    }
    double elapsed = omp_get_wtime() - t0;

    double inertia = 0.0;
    final_stats(x, p.n, cent, p.k, p.d, counts, &inertia);

    print_host();
    print_result(use_reduction ? "omp_reduction" : "omp_local", &p, active,
                 elapsed, use_reduction ? NULL : "time_merge", t_merge,
                 cent, counts, inertia);

    free(x);
    free(cent);
    free(acc);
    free(local);
    free(counts);
    return 0;
}
