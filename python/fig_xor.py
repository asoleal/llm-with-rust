# Figura: la geometria de XOR y dos clasificadores lineales que fallan.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

fig, ax = plt.subplots(figsize=(5.5, 5))

# Puntos por clase
ax.scatter([0, 1], [0, 1], s=180, marker="o", facecolor="white",
           edgecolor="crimson", linewidth=2.5, zorder=3, label="clase 0")
ax.scatter([0, 1], [1, 0], s=180, marker="X", color="steelblue",
           zorder=3, label="clase 1")

# Dos rectas candidatas que fallan
t = np.linspace(-0.4, 1.4, 10)
ax.plot(t, 0.5 - t, "g--", linewidth=1.8, label=r"$x_1+x_2=\frac{1}{2}$")
ax.plot(t, 1.5 - t, "m--", linewidth=1.8, label=r"$x_1+x_2=\frac{3}{2}$")

# Anotaciones de los fallos
ax.annotate("(1,1) mal clasificado", xy=(1, 1), xytext=(0.62, 1.18),
            arrowprops=dict(arrowstyle="->", color="crimson"), fontsize=9,
            color="crimson")
ax.annotate("(0,0) mal clasificado", xy=(0, 0), xytext=(0.05, -0.32),
            arrowprops=dict(arrowstyle="->", color="magenta"), fontsize=9,
            color="magenta")

ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_xlim(-0.45, 1.45); ax.set_ylim(-0.45, 1.45)
ax.set_title("XOR: ninguna recta separa las clases")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_xor.pdf"))
print("guardado", os.path.join(FIGS, "fig_xor.pdf"))
