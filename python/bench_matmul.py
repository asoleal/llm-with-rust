# Benchmark de matmul escalando el tamano: NumPy (BLAS) como
# referencia profesional. Mismos tamanos y misma matriz que
# bench_matmul.rs: A_k = (k mod 7)/7, deterministica.
import time
import numpy as np

print(f"{'n':>5} {'numpy (s)':>14} {'GFLOPS':>10}")
for n in [2, 8, 32, 128, 512]:
    data = np.array([(k % 7) / 7.0 for k in range(n * n)]).reshape(n, n)
    reps = max((512 // n) ** 3, 1)
    reps = min(reps, 200_000)
    data @ data  # calentamiento
    t0 = time.perf_counter()
    for _ in range(reps):
        c = data @ data
    dt = (time.perf_counter() - t0) / reps
    flops = 2.0 * n ** 3
    print(f"{n:>5} {dt:>14.3e} {flops / dt / 1e9:>10.3}")
