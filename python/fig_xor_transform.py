# Figura: el espacio de caracteristicas (h1, h2) tras la capa de dos neuronas.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

fig, ax = plt.subplots(figsize=(5.5, 5))

# Puntos transformados: clase 0 en (0,0) y (1,1); clase 1 colapsa en (1,0)
ax.scatter([0, 1], [0, 1], s=180, marker="o", facecolor="white",
           edgecolor="crimson", linewidth=2.5, zorder=3, label="clase 0")
ax.scatter([1], [0], s=180, marker="X", color="steelblue",
           zorder=3, label="clase 1")

# Recta separadora h1 - h2 = 1/2 y regiones
t = np.linspace(-0.4, 1.5, 100)
ax.plot(t, t - 0.5, "g--", linewidth=1.8, label=r"$h_1-h_2=\frac{1}{2}$")
ax.fill_between(t, t - 0.5, 1.6, color="crimson", alpha=0.05)
ax.fill_between(t, -0.6, t - 0.5, color="steelblue", alpha=0.08)

# Anotaciones: que punto original aterrizo donde
ax.annotate("$(0,0)\\mapsto(0,0)$", xy=(0, 0), xytext=(-0.28, 0.22),
            fontsize=9, color="crimson")
ax.annotate("$(0,1)$ y $(1,0)$ colapsan aqui", xy=(1, 0),
            xytext=(0.35, -0.28), arrowprops=dict(arrowstyle="->",
            color="steelblue"), fontsize=9, color="steelblue")
ax.annotate("$(1,1)\\mapsto(1,1)$", xy=(1, 1), xytext=(0.72, 1.2),
            fontsize=9, color="crimson")

ax.set_xlabel("$h_1$"); ax.set_ylabel("$h_2$")
ax.set_xlim(-0.45, 1.45); ax.set_ylim(-0.45, 1.45)
ax.set_title("Espacio de caracteristicas: separable")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_xor_transform.pdf"))
print("guardado", os.path.join(FIGS, "fig_xor_transform.pdf"))
