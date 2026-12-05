# Benchmark equivalente al de Rust: multiplicacion 200x200.
# Tres versiones: python puro (listas), numpy, y comparacion.
import time
import numpy as np

n = 200
datos = [[((i * n + j) % 97) * 0.001 for j in range(n)] for i in range(n)]

# --- Python puro: el mismo triple ciclo, listas de listas ---
t0 = time.perf_counter()
checksum = 0.0
for _ in range(3):  # pocas iteraciones: esto es lento
    c = [[sum(datos[i][k] * datos[k][j] for k in range(n)) for j in range(n)]
         for i in range(n)]
    checksum += c[0][0]
dt_puro = (time.perf_counter() - t0) / 3

# --- NumPy ---
a = np.array(datos)
t0 = time.perf_counter()
checksum_np = 0.0
for _ in range(20):
    c = a @ a
    checksum_np += c[0, 0]
dt_np = (time.perf_counter() - t0) / 20

print(f"checksums: puro={checksum/3:.4f} numpy={checksum_np:.4f} (deben coincidir)")
print(f"python puro: {dt_puro*1000:.3f} ms por iteracion")
print(f"numpy      : {dt_np*1e6:.1f} us por iteracion")
print(f"numpy es {dt_puro/dt_np:.0f}x mas rapido que python puro")
