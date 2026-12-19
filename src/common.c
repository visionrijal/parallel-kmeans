#define _POSIX_C_SOURCE 200809L /* clock_gettime, gethostname under -std=c11 */

#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define TWO_PI 6.283185307179586
#define SIGMA 1.0
#define CENTER_RANGE 100.0
#define CENTER_TAG (1ULL << 62) /* separates center hashes from point hashes */

int parse_params(int argc, char **argv, Params *p)
{
    if (argc < 6)
        return -1;
    p->n = strtol(argv[1], NULL, 10);
    p->k = (int)strtol(argv[2], NULL, 10);
    p->d = (int)strtol(argv[3], NULL, 10);
    p->iters = (int)strtol(argv[4], NULL, 10);
    p->seed = strtoull(argv[5], NULL, 10);
    if (p->n < 1 || p->k < 1 || p->d < 1 || p->iters < 1 || p->k > p->n)
        return -1;
    return 0;
}

/* SplitMix64 finalizer: stateless RNG so any point can be generated independently. */
static uint64_t mix64(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t seed, uint64_t a, uint64_t b)
{
    uint64_t h = mix64(seed ^ mix64(a ^ mix64(b)));
    return ((double)(h >> 11) + 0.5) / 9007199254740992.0; /* 2^53 */
}

static double blob_center(uint64_t seed, int b, int j)
{
    double u = uniform01(seed, CENTER_TAG + (uint64_t)b, (uint64_t)j);
    return (2.0 * u - 1.0) * CENTER_RANGE;
}

void generate_points(const Params *p, long first, long count, double *x)
{
    for (long i = 0; i < count; i++) {
        long g = first + i;
        int blob = (int)(g % p->k);
        for (int j = 0; j < p->d; j++) {
            double u1 = uniform01(p->seed, (uint64_t)g, 2 * (uint64_t)j);
            double u2 = uniform01(p->seed, (uint64_t)g, 2 * (uint64_t)j + 1);
            double z = sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
            x[i * p->d + j] = blob_center(p->seed, blob, j) + SIGMA * z;
        }
    }
}

int acc_len(const Params *p)
{
    return p->k * p->d + p->k;
}

int nearest_centroid(const double *point, const double *cent, int k, int d)
{
    int best = 0;
    double best_dist = INFINITY;
    for (int c = 0; c < k; c++) {
        double dist = 0.0;
        for (int j = 0; j < d; j++) {
            double diff = point[j] - cent[c * d + j];
            dist += diff * diff;
        }
        if (dist < best_dist) { /* strict '<': lowest index wins ties */
            best_dist = dist;
            best = c;
        }
    }
    return best;
}

void accumulate_point(const double *point, const double *cent, int k, int d,
                      double *acc)
{
    int c = nearest_centroid(point, cent, k, d);
    for (int j = 0; j < d; j++)
        acc[c * d + j] += point[j];
    acc[k * d + c] += 1.0;
}

void update_centroids(double *cent, const double *acc, int k, int d)
{
    for (int c = 0; c < k; c++) {
        double count = acc[k * d + c];
        if (count > 0.0) /* empty cluster: keep previous centroid */
            for (int j = 0; j < d; j++)
                cent[c * d + j] = acc[c * d + j] / count;
    }
}

void final_stats(const double *x, long count, const double *cent, int k, int d,
                 long *counts, double *inertia)
{
    for (long i = 0; i < count; i++) {
        const double *pt = &x[i * d];
        int c = nearest_centroid(pt, cent, k, d);
        double dist = 0.0;
        for (int j = 0; j < d; j++) {
            double diff = pt[j] - cent[c * d + j];
            dist += diff * diff;
        }
        counts[c] += 1;
        *inertia += dist;
    }
}

double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void print_host(void)
{
    char name[256] = "unknown";
    gethostname(name, sizeof name - 1);
    printf("HOST name=%s\n", name);
}

void print_result(const char *impl, const Params *p, int workers,
                  double time_total, const char *extra_key, double extra_val,
                  const double *cent, const long *counts, double inertia)
{
    printf("RESULT impl=%s N=%ld K=%d d=%d iters=%d seed=%llu workers=%d "
           "time=%.6f",
           impl, p->n, p->k, p->d, p->iters, (unsigned long long)p->seed,
           workers, time_total);
    if (extra_key)
        printf(" %s=%.6f", extra_key, extra_val);
    printf(" inertia=%.17g counts=", inertia);
    for (int c = 0; c < p->k; c++)
        printf("%s%ld", c ? "," : "", counts[c]);
    printf(" centroids=");
    for (int i = 0; i < p->k * p->d; i++)
        printf("%s%.17g", i ? "," : "", cent[i]);
    printf("\n");
}
