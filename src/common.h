/*
 * common.h - shared deterministic generator, k-means kernels, and I/O.
 * Accumulator layout: acc[0..k*d-1] coordinate sums, acc[k*d..k*d+k-1] counts (as doubles).
 */
#ifndef KMEANS_COMMON_H
#define KMEANS_COMMON_H

#include <stdint.h>

typedef struct {
    long n;
    int k;
    int d;
    int iters;
    uint64_t seed;
} Params;

int parse_params(int argc, char **argv, Params *p);

/* Counter-based generation of points [first, first+count): independent of worker count P. */
void generate_points(const Params *p, long first, long count, double *x);

int acc_len(const Params *p);

/* Nearest centroid (squared Euclidean); strict '<' breaks ties toward lowest index. */
int nearest_centroid(const double *point, const double *cent, int k, int d);

void accumulate_point(const double *point, const double *cent, int k, int d,
                      double *acc);

/* Update centroids from accumulated sums/counts; empty clusters retain previous centroid. */
void update_centroids(double *cent, const double *acc, int k, int d);

/* Accumulate final counts and inertia into existing buffers (for MPI reduction). */
void final_stats(const double *x, long count, const double *cent, int k, int d,
                 long *counts, double *inertia);

double wall_time(void);
void print_host(void);

/* Print machine-parsable RESULT line; extra_key may be NULL. */
void print_result(const char *impl, const Params *p, int workers,
                  double time_total, const char *extra_key, double extra_val,
                  const double *cent, const long *counts, double inertia);

#endif
