# Figura 3: paraboloide del costo J(w,b) con trayectoria del descenso.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "..", "docs", "latex", "figs")

xs = np.array([1.0, 2.0, 3.0])
ys = np.array([1.0, 2.0, 2.0])
n = 3
w_opt, b_opt = 0.5, 2.0 / 3.0

def costo(w, b):
    return np.mean((ys - w * xs - b) ** 2)

# Trayectoria del descenso
w, b, alpha = 0.0, 0.0, 0.1
tray_w, tray_b, tray_j = [w], [b], [costo(w, b)]
for _ in range(15):
    r = ys - w * xs - b
    w -= alpha * (-(2.0 / n) * np.sum(r * xs))
    b -= alpha * (-(2.0 / n) * np.sum(r))
    tray_w.append(w)
    tray_b.append(b)
    tray_j.append(costo(w, b))

# Superficie del costo
W, B = np.meshgrid(np.linspace(-0.6, 1.6, 120), np.linspace(-0.6, 1.6, 120))
J = np.mean((ys[None, None, :] - W[..., None] * xs[None, None, :] - B[..., None]) ** 2, axis=2)

fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(W, B, J, cmap="viridis", alpha=0.85, linewidth=0)
ax.plot(tray_w, tray_b, tray_j, "o-", color="crimson", markersize=4,
        linewidth=1.5, label="descenso por gradiente", zorder=5)
ax.scatter([w_opt], [b_opt], [costo(w_opt, b_opt)], marker="*", s=200,
           color="gold", edgecolor="k", label="minimo global", zorder=6)
ax.set_xlabel("w"); ax.set_ylabel("b"); ax.set_zlabel("J(w, b)")
ax.set_title("El costo es un paraboloide: un unico minimo global")
ax.view_init(elev=28, azim=-110)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_paraboloide.pdf"))
print("guardado", os.path.join(FIGS, "fig_paraboloide.pdf"))

# --- Vista 2: desde mas arriba (la original se conserva) ---
fig = plt.figure(figsize=(9, 6.5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(W, B, J, cmap="viridis", alpha=0.75, linewidth=0)
# curvas de nivel proyectadas en el fondo: une ambas vistas
ax.contour(W, B, J, levels=np.logspace(-2.2, 0.8, 10),
           zdir="z", offset=J.min(), cmap="viridis", alpha=0.6)
ax.plot(tray_w, tray_b, tray_j, "o-", color="crimson", markersize=4,
        linewidth=1.5, label="descenso por gradiente", zorder=5)
ax.scatter([w_opt], [b_opt], [costo(w_opt, b_opt)], marker="*", s=200,
           color="gold", edgecolor="k", label="minimo global", zorder=6)
ax.set_xlabel("w"); ax.set_ylabel("b"); ax.set_zlabel("J(w, b)")
ax.set_title("Vista cenital: el valle se ve como las curvas de nivel")
ax.view_init(elev=32, azim=-110)
ax.set_xlim(-2.1, 3.1)
ax.set_ylim(-2.1, 3.1)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_paraboloide_alta.pdf"), bbox_inches="tight", pad_inches=0.4)
print("guardado", os.path.join(FIGS, "fig_paraboloide_alta.pdf"))
