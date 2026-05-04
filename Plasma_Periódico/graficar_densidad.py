import numpy as np
import matplotlib.pyplot as plt
import glob, os, re
 
# --- Parámetros del dominio ---
L = 6.4
Nx, Ny = 64, 64
DT = 0.01               # mismo paso que en la simulación C++
OUTDIR = "frames"       # carpeta donde se guardarán los PNG
DPI = 150               # resolución de cada imagen
 
 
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
 
 
def main():
    steps = get_steps()
    if not steps:
        raise SystemExit("No se encontraron archivos phase_e_*.txt en el directorio.")
 
    os.makedirs(OUTDIR, exist_ok=True)
 
    # Escala de color global para que todos los frames sean comparables
    vmax_e = max(density_2d(f"phase_e_{s}.txt").max() for s in steps)
    vmax_i = max(density_2d(f"phase_i_{s}.txt").max() for s in steps)
 
    print(f"Generando {len(steps)} imágenes en '{OUTDIR}/'...")
 
    for idx, s in enumerate(steps):
        H_e = density_2d(f"phase_e_{s}.txt")
        H_i = density_2d(f"phase_i_{s}.txt")
 
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        ax_e, ax_i = axes
 
        im_e = ax_e.imshow(H_e, origin="lower", extent=[0, L, 0, L],
                           cmap="plasma", vmin=0, vmax=vmax_e, aspect="equal")
        im_i = ax_i.imshow(H_i, origin="lower", extent=[0, L, 0, L],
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
 
        t_phys = s * DT
        fig.suptitle(rf"Paso {s}    $\omega_{{pe}} t = {t_phys:.2f}$")
        plt.tight_layout()
 
        fname = os.path.join(OUTDIR, f"density_{s:06d}.png")
        fig.savefig(fname, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
 
        print(f"  [{idx+1}/{len(steps)}] {fname}")
 
    print("Listo.")
 
 
if __name__ == "__main__":
    main()
 