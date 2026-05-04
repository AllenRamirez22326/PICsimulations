import numpy as np
import matplotlib.pyplot as plt
import os

L = 6.4
Nx = 64
Ny = 64
DT = 0.01
STEPS = 40
SAVE_EVERY = 0

steps = [s for s in range(0, STEPS + 1, SAVE_EVERY) if os.path.exists(f"fields_{s}.txt")]

if not steps:
    raise FileNotFoundError("No se encontraron archivos fields_*.txt en el directorio actual.")

step = steps[-1]
data = np.loadtxt(f"fields_{step}.txt", comments="#")

X = data[:, 0].reshape(Nx, Ny)
Y = data[:, 1].reshape(Nx, Ny)
Ex = data[:, 4].reshape(Nx, Ny)
Ey = data[:, 5].reshape(Nx, Ny)
Emag = np.sqrt(Ex**2 + Ey**2)

fig, ax = plt.subplots(figsize=(7, 6))
pcm = ax.pcolormesh(X, Y, Emag, cmap="inferno", shading="auto")
cbar = fig.colorbar(pcm, ax=ax)
cbar.set_label(r"$|E|\ \ [m_e\,\omega_{pe}\,v_{th}/e]$")

ax.set_xlabel(r"$x\ [\lambda_D]$")
ax.set_ylabel(r"$y\ [\lambda_D]$")
ax.set_title(rf"Campo eléctrico  $E(x,y)$ ")
ax.set_aspect("equal")
ax.set_xlim(0, L)
ax.set_ylim(0, L)

plt.tight_layout()
plt.savefig(f"campo_electrico_{step}.png", dpi=150)
plt.show()