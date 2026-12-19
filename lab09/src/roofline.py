"""Step 5 (measurement): achieved FLOP/s of matrix multiplication and memory bandwidth of an
element-wise add, with all threads and with 1 thread. roofline_plot.py adds the published peaks."""
import time

import pandas as pd
import torch

from common import MAX_THREADS, QUICK, RESULTS, set_seeds

MATMUL_N = [128, 256, 512] if QUICK else [128, 256, 512, 1024, 2048]
ADD_N = [2**k for k in range(14, 27, 2)] if not QUICK else [2**14, 2**18]   # 16 K ... 64 M floats


def median_time_s(fn, min_reps=10, min_seconds=0.5, warmup=3):
    for _ in range(warmup):
        fn()
    times, total = [], 0.0
    while len(times) < min_reps or total < min_seconds:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        times.append(dt)
        total += dt
        if len(times) >= 2000:
            break
    times.sort()
    return times[len(times) // 2], len(times)


set_seeds()
rows = []
for threads in sorted({1, MAX_THREADS}, reverse=True):
    torch.set_num_threads(threads)
    for n in MATMUL_N:
        a, b = torch.randn(n, n), torch.randn(n, n)
        c = torch.empty(n, n)
        t, reps = median_time_s(lambda: torch.mm(a, b, out=c),
                                min_reps=5 if (threads == 1 and n >= 1024) else 10)
        flop = 2 * n**3
        nbytes = 3 * 4 * n * n                      # read A, B, write C once (minimum traffic)
        rows.append({"kernel": "matmul", "threads": threads, "size": n, "time_ms": t * 1000, "reps": reps,
                     "flop": flop, "bytes": nbytes, "intensity_flop_per_byte": flop / nbytes,
                     "gflops": flop / t / 1e9, "gb_per_s": nbytes / t / 1e9})
        print(f"matmul n={n:5d} threads={threads:2d}: {t * 1000:9.3f} ms  {flop / t / 1e9:8.1f} GFLOP/s")
    for N in ADD_N:
        a, b = torch.randn(N), torch.randn(N)
        c = torch.empty(N)
        t, reps = median_time_s(lambda: torch.add(a, b, out=c))
        nbytes = 3 * 4 * N                          # read a, b, write c, float32
        rows.append({"kernel": "add", "threads": threads, "size": N, "time_ms": t * 1000, "reps": reps,
                     "flop": N, "bytes": nbytes, "intensity_flop_per_byte": N / nbytes,
                     "gflops": N / t / 1e9, "gb_per_s": nbytes / t / 1e9})
        print(f"add N={N:9d} ({nbytes / 2**20:7.1f} MiB) threads={threads:2d}: "
              f"{t * 1000:9.4f} ms  {nbytes / t / 1e9:7.1f} GB/s")
pd.DataFrame(rows).round(6).to_csv(RESULTS / "roofline.csv", index=False)
print("saved roofline.csv")
