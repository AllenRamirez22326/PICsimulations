import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import glob, os, re

L = 6.4
Nx, Ny = 64, 64
STEP_SAVE = 50

def get_steps():
    files = glob.glob("phase_e_*.txt")
    steps = sorted(int(re.search(r"phase_e_(\d+)\.txt", f).group(1)) for f in files)
    return steps

def density_2d(filename):
    data = np.loadtxt(filename, comments="#")
    x = data[:, 0]
    y = data[:, 1]
    H, _, _ = np.histogram2d(x, y, bins=[Nx, Ny], range=[[0, L], [0, L]])
    return H.T

steps = get_steps()
if not steps:
    raise SystemExit("No se encontraron archivos phase_e_*.txt en el directorio.")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
ax_e, ax_i = axes

H_e0 = density_2d(f"phase_e_{steps[0]}.txt")
H_i0 = density_2d(f"phase_i_{steps[0]}.txt")

vmax_e = max(density_2d(f"phase_e_{s}.txt").max() for s in steps)
vmax_i = max(density_2d(f"phase_i_{s}.txt").max() for s in steps)

im_e = ax_e.imshow(H_e0, origin="lower", extent=[0, L, 0, L],
                   cmap="plasma", vmin=0, vmax=vmax_e, aspect="equal")
im_i = ax_i.imshow(H_i0, origin="lower", extent=[0, L, 0, L],
                   cmap="viridis", vmin=0, vmax=vmax_i, aspect="equal")

ax_e.set_title("Densidad de electrones")
ax_i.set_title("Densidad de iones")
for ax in axes:
    ax.set_xlabel(r"$x / \lambda_D$")
    ax.set_ylabel(r"$y / \lambda_D$")

cb_e = fig.colorbar(im_e, ax=ax_e, fraction=0.046, pad=0.04)
cb_i = fig.colorbar(im_i, ax=ax_i, fraction=0.046, pad=0.04)
cb_e.set_label("partículas / celda")
cb_i.set_label("partículas / celda")

suptitle = fig.suptitle(f"Paso {steps[0]}")

def update(frame):
    s = steps[frame]
    H_e = density_2d(f"phase_e_{s}.txt")
    H_i = density_2d(f"phase_i_{s}.txt")
    im_e.set_data(H_e)
    im_i.set_data(H_i)
    suptitle.set_text(f"Paso {s}")
    return im_e, im_i, suptitle

ani = animation.FuncAnimation(fig, update, frames=len(steps),
                              interval=300, blit=False, repeat=True)

plt.tight_layout()
plt.show()
