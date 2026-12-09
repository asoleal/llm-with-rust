# Figura: teorema de aproximacion universal sobre f(x) = x^2.
# Izquierda: suma de Riemann (escalones ideales), N=4 y N=16.
# Derecha: la misma construccion con sigmoides de pendiente k=60.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

x = np.linspace(0, 1, 600)
f = x ** 2

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))

# Panel izquierdo: escalones ideales
for N, color, alpha in [(4, "crimson", 0.9), (16, "steelblue", 0.9)]:
    bordes = np.linspace(0, 1, N + 1)
    medios = (bordes[:-1] + bordes[1:]) / 2
    alturas = medios ** 2
    ax0.step(bordes, np.append(alturas, alturas[-1]), where="post",
             color=color, linewidth=1.6, label=f"N = {N}")
ax0.plot(x, f, "k-", linewidth=2, label=r"$f(x)=x^2$")
ax0.set_title("Suma de rectangulos (escalones ideales)")
ax0.legend(fontsize=9, loc="upper left")
ax0.grid(alpha=0.3)

# Panel derecho: la red con sigmoides, k=60, N=8
k = 60.0
N = 8
bordes = np.linspace(0, 1, N + 1)
medios = (bordes[:-1] + bordes[1:]) / 2
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
aprox = np.zeros_like(x)
for i, (a, b, xm) in enumerate(zip(bordes[:-1], bordes[1:], medios)):
    if i == N - 1:
        # el ultimo rectangulo se apaga justo en x=1: se extiende un
        # intervalo mas para que el borde derecho no caiga
        b = 1.0 + 1.0 / N
    aprox += xm ** 2 * (sig(k * (x - a)) - sig(k * (x - b)))
ax1.plot(x, f, "k-", linewidth=2, label=r"$f(x)=x^2$")
ax1.plot(x, aprox, color="green", linewidth=1.8,
         label=f"red: N = {N}, k = {k:.0f}")
ax1.set_title("La misma construccion con sigmoides")
ax1.legend(fontsize=9, loc="upper left")
ax1.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_aproximacion.pdf"))
print("guardado", os.path.join(FIGS, "fig_aproximacion.pdf"))
