import numpy as np
import matplotlib.pyplot as plt

# ============================================
# Constantes de normalización (Tabla I)
# Si el código C++ ya escribe datos adimensionales,
# deja todas en 1.0. Si escribe en SI, pon los
# valores físicos correspondientes.
# ============================================
omega_pe = 1.0      # frecuencia de plasma electrónica
n0       = 1.0      # densidad de partículas
T_e      = 1.0      # temperatura electrónica (en energía, k_B T_e)
eps0     = 1.0      # permitividad del vacío

# Unidades derivadas
unit_time   = 1.0 / omega_pe        # ω_pe^{-1}
unit_energy = n0 * T_e / eps0       # n_0 T_e / ε_0

# ============================================
# Cargar y normalizar datos
# ============================================
data = np.loadtxt('energy_data.txt')

t       = data[:, 0] / unit_time
KE_e    = data[:, 1] / unit_energy
KE_i    = data[:, 2] / unit_energy
E_field = data[:, 3] / unit_energy
E_total = data[:, 4] / unit_energy

# ============================================
# Gráficas
# ============================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# --- Energías vs tiempo ---
axes[0].plot(t, KE_e,    label=r'$KE_e$ (electrones)')
axes[0].plot(t, KE_i,    label=r'$KE_i$ (iones)')
axes[0].plot(t, E_field, label=r'$U_E$ (campo)')
axes[0].plot(t, E_total, 'k--', label=r'$E_{\mathrm{tot}}$')
axes[0].set_xlabel(r'$\omega_{pe}\, t$')
axes[0].set_ylabel(r'Energía $/\,(n_0 T_e / \varepsilon_0)$')
axes[0].set_title('Energías vs tiempo')
axes[0].legend()
axes[0].grid(alpha=0.3)

# --- Conservación de energía (error relativo) ---
E0 = E_total[0]
rel_err = np.abs(E_total - E0) / np.abs(E0)
axes[1].semilogy(t, rel_err)
axes[1].set_xlabel(r'$\omega_{pe}\, t$')
axes[1].set_ylabel(r'$|E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)| / |E_{\mathrm{tot}}(0)|$')
axes[1].set_title('Conservación de energía')
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('energias.png', dpi=150)
plt.show()