# Figura: la sigmoide y su derivada, con el maximo 1/4 en z=0 marcado.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

z = np.linspace(-8, 8, 400)
sig = 1.0 / (1.0 + np.exp(-z))
dsig = sig * (1.0 - sig)

fig, ax = plt.subplots(figsize=(7, 4.2))

ax.plot(z, sig, color="steelblue", linewidth=2.2, label=r"$\sigma(z)$")
ax.plot(z, dsig, color="green", linewidth=1.8, linestyle="--",
        label=r"$\sigma'(z)$")

# Maximo de la derivada en z=0
ax.plot([0], [0.25], "o", color="green", markersize=7, zorder=3)
ax.annotate(r"maximo $\sigma'(0)=\frac{1}{4}$", xy=(0, 0.25),
            xytext=(1.2, 0.32), arrowprops=dict(arrowstyle="->",
            color="green"), fontsize=9, color="green")

# Regiones de saturacion: gradiente casi nulo
ax.annotate("gradiente $\\approx 0$", xy=(-6, 0.045), xytext=(-6.6, 0.35),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9,
            color="gray")
ax.annotate("gradiente $\\approx 0$", xy=(6, 0.045), xytext=(4.6, 0.35),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9,
            color="gray")

ax.set_xlabel("$z$")
ax.set_title(r"La sigmoide y su derivada $\sigma' = \sigma\,(1-\sigma)$")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
ax.set_xlim(-8, 8); ax.set_ylim(-0.05, 1.05)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_sigmoide.pdf"))
print("guardado", os.path.join(FIGS, "fig_sigmoide.pdf"))
