import numpy as np
import matplotlib.pyplot as plt

# ============================================
# Configuración
# ============================================
step = 40  


unit_length = 1.0   # lambda_D
unit_vel    = 1.0   # v_th (velocidad térmica electrónica)

# ============================================
# Cargar datos
# Formato: X Y Vx Vy Vz
# ============================================
data_e = np.loadtxt(f'phase_e_{step}.txt', comments='#')
data_i = np.loadtxt(f'phase_i_{step}.txt', comments='#')

# Electrones
xe, ye, vxe, vye, vze = (data_e[:, k] / u for k, u in
    enumerate([unit_length, unit_length, unit_vel, unit_vel, unit_vel]))

# Iones
xi, yi, vxi, vyi, vzi = (data_i[:, k] / u for k, u in
    enumerate([unit_length, unit_length, unit_vel, unit_vel, unit_vel]))


fig, axes = plt.subplots(2, 3, figsize=(14, 8))

# Submuestrear si hay muchas partículas
def sub(arr, n_max=20000):
    if len(arr) <= n_max:
        return np.arange(len(arr))
    return np.random.choice(len(arr), n_max, replace=False)

idx_e = sub(xe)
idx_i = sub(xi)

scatter_kw = dict(s=0.5, alpha=0.3, rasterized=True)

# --- Electrones ---
axes[0, 0].scatter(xe[idx_e], vxe[idx_e], color='C0', **scatter_kw)
axes[0, 0].set_xlabel(r'$x / \lambda_D$')
axes[0, 0].set_ylabel(r'$v_x / v_{th}$')
axes[0, 0].set_title('Electrones: $x$–$v_x$')

axes[0, 1].scatter(ye[idx_e], vye[idx_e], color='C0', **scatter_kw)
axes[0, 1].set_xlabel(r'$y / \lambda_D$')
axes[0, 1].set_ylabel(r'$v_y / v_{th}$')
axes[0, 1].set_title('Electrones: $y$–$v_y$')

axes[0, 2].scatter(xe[idx_e], vye[idx_e], color='C0', **scatter_kw)
axes[0, 2].set_xlabel(r'$x / \lambda_D$')
axes[0, 2].set_ylabel(r'$v_y / v_{th}$')
axes[0, 2].set_title('Electrones: $x$–$v_y$')

# --- Iones ---
axes[1, 0].scatter(xi[idx_i], vxi[idx_i], color='C3', **scatter_kw)
axes[1, 0].set_xlabel(r'$x / \lambda_D$')
axes[1, 0].set_ylabel(r'$v_x / v_{th}$')
axes[1, 0].set_title('Iones: $x$–$v_x$')

axes[1, 1].scatter(xi[idx_i], vyi[idx_i], color='C3', **scatter_kw)
axes[1, 1].set_xlabel(r'$y / \lambda_D$')
axes[1, 1].set_ylabel(r'$v_y / v_{th}$')
axes[1, 1].set_title('Iones: $y$–$v_y$')

axes[1, 2].scatter(xi[idx_i], vyi[idx_i], color='C3', **scatter_kw)
axes[1, 2].set_xlabel(r'$x / \lambda_D$')
axes[1, 2].set_ylabel(r'$v_y / v_{th}$')
axes[1, 2].set_title('Iones: $x$–$v_y$')

for ax in axes.flat:
    ax.grid(alpha=0.3)

plt.suptitle(f'Espacio de fase (paso {step})', y=1.00)
plt.tight_layout()
plt.savefig(f'fase_{step}.png', dpi=150)
plt.show()