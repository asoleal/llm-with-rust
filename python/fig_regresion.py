# Genera las figuras del ejemplo detallado de regresion lineal.
import os
import matplotlib
matplotlib.use("Agg")          # sin ventana: solo guardar archivos
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")
os.makedirs(FIGS, exist_ok=True)

# Datos del ejemplo
xs = np.array([1.0, 2.0, 3.0])
ys = np.array([1.0, 2.0, 2.0])
n = 3
w_opt, b_opt = 0.5, 2.0 / 3.0  # solucion exacta (fracciones del documento)

# Trayectoria del descenso por gradiente con alpha = 0.1
w, b, alpha = 0.0, 0.0, 0.1
tray_w, tray_b = [w], [b]
for _ in range(15):
    r = ys - w * xs - b                    # residuos
    w -= alpha * (-(2.0 / n) * np.sum(r * xs))  # gradiente respecto a w
    b -= alpha * (-(2.0 / n) * np.sum(r))       # gradiente respecto a b
    tray_w.append(w)
    tray_b.append(b)

# --- Figura 1: datos, recta ajustada y residuos ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(xs, ys, s=60, zorder=3, label="observaciones $(x_i, y_i)$")
xline = np.linspace(0.5, 3.5, 100)
ax.plot(xline, w_opt * xline + b_opt, label=rf"recta ajustada $\hat{{y}}=\frac{{1}}{{2}}x+\frac{{2}}{{3}}$")
for xi, yi in zip(xs, ys):  # segmentos verticales = residuos
    ax.plot([xi, xi], [yi, w_opt * xi + b_opt], "r--", linewidth=1.5)
ax.plot([], [], "r--", label="residuos $y_i - \hat{y}_i$")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("El MSE es el promedio de los cuadrados de los residuos")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_datos_recta.pdf"))
plt.close(fig)

# --- Figura 2: superficie de costo y trayectoria del descenso ---
W, B = np.meshgrid(np.linspace(-0.6, 1.6, 200), np.linspace(-0.6, 1.6, 200))
J = np.mean((ys[None, None, :] - W[..., None] * xs[None, None, :] - B[..., None]) ** 2, axis=2)

fig, ax = plt.subplots(figsize=(6, 4.5))
cs = ax.contour(W, B, J, levels=np.logspace(-2.2, 0.8, 14), cmap="viridis")
ax.clabel(cs, fmt="%.3f", fontsize=7)
ax.plot(tray_w, tray_b, "o-", color="crimson", markersize=4,
        label="descenso por gradiente (15 pasos, $\\alpha=0.1$)")
ax.plot(w_opt, b_opt, "*", color="gold", markersize=16, markeredgecolor="k",
        label="solución exacta $(1/2, 2/3)$")
ax.annotate("inicio $(0,0)$", xy=(0, 0), xytext=(0.15, -0.45),
            arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("w"); ax.set_ylabel("b")
ax.set_title("Cada punto del plano es un modelo; el costo mide su error")
ax.legend(loc="upper right"); fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_descenso.pdf"))
plt.close(fig)

print("figuras guardadas en", os.path.abspath(FIGS))
