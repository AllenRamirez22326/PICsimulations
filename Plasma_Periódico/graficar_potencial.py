import numpy as np
import matplotlib.pyplot as plt

# ============================================
# Configuración
# ============================================
step = 150 
fname = f'fields_{step}.txt'

# Normalización (Tabla I)
unit_phi    = 1.0   # T_e / e
unit_length = 1.0   # lambda_D

# ============================================
# Cargar datos
# Formato: X Y Rho Phi Ex Ey  (Nx*Ny filas)
# El loop en C++ es: for i in Nx: for k in Ny  →  orden 'C'
# ============================================
data = np.loadtxt(fname, comments='#')
x_flat = data[:, 0]
y_flat = data[:, 1]
phi_flat = data[:, 3]


Ny = np.sum(x_flat == x_flat[0])
Nx = len(x_flat) // Ny

X   = x_flat.reshape(Nx, Ny) / unit_length
Y   = y_flat.reshape(Nx, Ny) / unit_length
phi = phi_flat.reshape(Nx, Ny) / unit_phi

# ============================================
# Gráfica
# ============================================
fig, ax = plt.subplots(figsize=(7, 6))

vmax = np.abs(phi).max()
im = ax.pcolormesh(X, Y, phi, cmap='RdBu_r', shading='auto',
                   vmin=-vmax, vmax=vmax)
cbar = plt.colorbar(im, ax=ax)
cbar.set_label(r'$\phi \,/\, (T_e/e)$')

ax.contour(X, Y, phi, levels=10, colors='k', linewidths=0.5, alpha=0.4)

ax.set_xlabel(r'$x / \lambda_D$')
ax.set_ylabel(r'$y / \lambda_D$')
ax.set_title(f'Potencial electrostático (paso {step})')
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig(f'potencial_{step}.png', dpi=150)
plt.show()