/*
 * kmeans_seq.c - sequential Lloyd's k-means baseline.
 * Usage: ./kmeans_seq N K d iters seed (times iteration loop only).
 */
#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    Params p;
    if (parse_params(argc, argv, &p) != 0) {
        fprintf(stderr, "usage: %s N K d iters seed\n", argv[0]);
        return 1;
    }

    double *x = malloc(sizeof(double) * p.n * p.d);
    double *cent = malloc(sizeof(double) * p.k * p.d);
    double *acc = malloc(sizeof(double) * acc_len(&p));
    long *counts = calloc(p.k, sizeof(long));
    if (!x || !cent || !acc || !counts) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    generate_points(&p, 0, p.n, x);
    generate_points(&p, 0, p.k, cent); /* initial centroids = first K points */

    double t0 = wall_time();
    for (int it = 0; it < p.iters; it++) {
        memset(acc, 0, sizeof(double) * acc_len(&p));
        for (long i = 0; i < p.n; i++)
            accumulate_point(&x[i * p.d], cent, p.k, p.d, acc);
        update_centroids(cent, acc, p.k, p.d);
    }
    double elapsed = wall_time() - t0;

    double inertia = 0.0;
    final_stats(x, p.n, cent, p.k, p.d, counts, &inertia);

    print_host();
    print_result("seq", &p, 1, elapsed, NULL, 0.0, cent, counts, inertia);

    free(x);
    free(cent);
    free(acc);
    free(counts);
    return 0;
}
