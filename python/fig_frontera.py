# Figura: frontera de decision de una neurona con sigmoide.
# Neurona concreta: z = x1 + 2*x2 - 3.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

def z(x1, x2):
    return x1 + 2.0 * x2 - 3.0

def sigmoide(v):
    return 1.0 / (1.0 + np.exp(-v))

x1 = np.linspace(-0.5, 4.5, 300)
x2 = np.linspace(-0.5, 4.5, 300)
X1, X2 = np.meshgrid(x1, x2)
Z = z(X1, X2)
A = sigmoide(Z)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

# --- Panel 1: frontera lineal y regiones ---
ax1.contourf(X1, X2, Z, levels=[-10, 0, 10], colors=["#f4cccc", "#cfe2f3"],
             alpha=0.7)
ax1.contour(X1, X2, Z, levels=[0], colors="k", linewidths=2)
ax1.text(0.4, 3.9, "z < 0: silencio", fontsize=11, color="#a33")
ax1.text(2.6, 0.1, "z > 0: activa", fontsize=11, color="#357")

# vector de pesos w=(1,2), perpendicular a la frontera, desde un punto de ella
px, py = 3.0, 0.0
ax1.arrow(px, py, 0.45, 0.9, head_width=0.12, color="darkgreen",
          length_includes_head=True, zorder=5)
ax1.text(3.55, 0.75, r"$w=(1,2)$", fontsize=11, color="darkgreen")

# puntos de referencia con su z
for (px_, py_, etiqueta, color) in [(1, 1, "z=0\n(en la frontera)", "k"),
                                     (2, 2, "z=3\n(activa)", "#357"),
                                     (0.15, 0.35, "z=-3\n(silencio)", "#a33")]:
    ax1.scatter(px_, py_, s=60, color=color, zorder=6)
    ax1.annotate(etiqueta, xy=(px_, py_), xytext=(px_ - 1.15, py_ + 0.5),
                 fontsize=9, color=color,
                 arrowprops=dict(arrowstyle="->", color=color, lw=1))

ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$")
ax1.set_title("Frontera de decisión: $x_1 + 2x_2 - 3 = 0$")
ax1.set_xlim(-0.5, 4.5); ax1.set_ylim(-0.5, 4.5)

# --- Panel 2: salida de la sigmoide ---
im = ax2.imshow(A, extent=[-0.5, 4.5, -0.5, 4.5], origin="lower",
                cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
ax2.contour(X1, X2, A, levels=[0.5], colors="k", linewidths=2)
ax2.contour(X1, X2, A, levels=[0.25, 0.75], colors="gray",
            linewidths=0.8, linestyles="--")
fig.colorbar(im, ax=ax2, label="salida $a = \\sigma(z)$")
ax2.set_xlabel("$x_1$"); ax2.set_ylabel("$x_2$")
ax2.set_title("La sigmoide suaviza la frontera")

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_frontera.pdf"))
print("guardado", os.path.join(FIGS, "fig_frontera.pdf"))
