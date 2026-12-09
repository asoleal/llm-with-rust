# Figura: el dataset del clasificador de m5 (dos nubes gaussianas).
# Los datos se regeneran con el LCG portado (identicos a los de Rust).
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)


class Lcg:
    """Replica exacta del LCG de m2-regresion (Numerical Recipes)."""
    A = 1664525
    C = 1013904223
    M = 2 ** 32

    def __init__(self, semilla):
        self.estado = semilla

    def uniforme(self):
        self.estado = (self.A * self.estado + self.C) % self.M
        return self.estado / self.M

    def gaussiana(self):
        u1 = max(self.uniforme(), 1e-12)
        u2 = self.uniforme()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def normal(self, mu, sigma):
        return mu + sigma * self.gaussiana()


rng = Lcg(12345)
c0 = [(rng.normal(0.0, 0.3), rng.normal(0.0, 0.3)) for _ in range(50)]
c1 = [(rng.normal(1.5, 0.3), rng.normal(1.5, 0.3)) for _ in range(50)]

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter([p[0] for p in c0], [p[1] for p in c0], s=35,
           facecolor="white", edgecolor="crimson", linewidth=1.5,
           label="clase 0")
ax.scatter([p[0] for p in c1], [p[1] for p in c1], s=35, marker="X",
           color="steelblue", label="clase 1")
t = np.linspace(-0.6, 2.2, 10)
ax.plot(t, 1.5 - t, "g--", linewidth=1.6, label=r"$x_1+x_2=1.5$")
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title("Dos nubes gaussianas (semilla 12345)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_clasificador.pdf"))
print("guardado", os.path.join(FIGS, "fig_clasificador.pdf"))
