#!/usr/bin/env python3
"""Correctness checks on RESULT lines printed by the k-means programs.

  check.py known LOG          counts must equal the known answer: the
                              generator puts point i in blob (i mod K), and
                              blobs are far apart, so cluster c gets exactly
                              the points with i mod K == c.
  check.py compare REF TEST   TEST must match REF: identical counts, and
                              centroids + inertia within relative tolerance
                              RTOL (absolute ATOL near zero). The tolerance
                              exists because summation order changes with P.

Exit status 0 = pass, 1 = fail. Uses only the Python standard library.
"""
import sys

RTOL = 1e-9
ATOL = 1e-9


def read_result(path):
    with open(path) as f:
        for line in f:
            if line.startswith("RESULT "):
                return dict(kv.split("=", 1) for kv in line.split()[1:])
    sys.exit("FAIL no RESULT line in " + path)


def close(a, b):
    return abs(a - b) <= RTOL * max(abs(a), abs(b)) + ATOL


def known(path):
    r = read_result(path)
    n, k = int(r["N"]), int(r["K"])
    expected = [n // k + (1 if c < n % k else 0) for c in range(k)]
    got = [int(v) for v in r["counts"].split(",")]
    return got == expected, "counts=%s expected=%s" % (got, expected)


def compare(ref_path, test_path):
    ref, test = read_result(ref_path), read_result(test_path)
    for key in ("N", "K", "d", "iters", "seed"):
        if ref[key] != test[key]:
            return False, "parameter mismatch: %s" % key
    if ref["counts"] != test["counts"]:
        return False, "counts differ"
    rc = [float(v) for v in ref["centroids"].split(",")]
    tc = [float(v) for v in test["centroids"].split(",")]
    worst = max(abs(a - b) / max(abs(a), abs(b), 1e-300) for a, b in zip(rc, tc))
    if not all(close(a, b) for a, b in zip(rc, tc)):
        return False, "centroids differ (max rel err %.2e)" % worst
    ri, ti = float(ref["inertia"]), float(test["inertia"])
    if not close(ri, ti):
        return False, "inertia differs (%r vs %r)" % (ri, ti)
    return True, "max centroid rel err %.2e, inertia rel err %.2e" % (
        worst, abs(ri - ti) / max(abs(ri), 1e-300))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "known":
        ok, msg = known(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        ok, msg = compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
    print(("PASS " if ok else "FAIL ") + msg)
    sys.exit(0 if ok else 1)
