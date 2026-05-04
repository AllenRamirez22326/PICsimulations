import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import re

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 110,
})

DT = 0.05
Nx = 101
Ny = 32
Lx = 50.0
Ly = 16.0

DATA_DIR = "."
OUT_DIR  = "figuras_densidad"
os.makedirs(OUT_DIR, exist_ok=True)


def listar_pasos(data_dir=DATA_DIR):
    archivos = glob.glob(os.path.join(data_dir, "fields_*.txt"))
    pasos = []
    for f in archivos:
        m = re.search(r"fields_(\d+)\.txt", os.path.basename(f))
        if m:
            pasos.append(int(m.group(1)))
    return sorted(pasos)


def cargar_campo(step, data_dir=DATA_DIR):
    archivo = os.path.join(data_dir, f"fields_{step}.txt")
    datos = np.loadtxt(archivo, comments="#")
    X     = datos[:, 0].reshape(Nx, Ny)
    Y     = datos[:, 1].reshape(Nx, Ny)
    rho_e = datos[:, 6].reshape(Nx, Ny)
    rho_i = datos[:, 7].reshape(Nx, Ny)
    return X, Y, rho_e, rho_i


def cargar_perfil(step, data_dir=DATA_DIR):
    archivo = os.path.join(data_dir, f"profile_{step}.txt")
    datos = np.loadtxt(archivo, comments="#")
    x   = datos[:, 0]
    ne  = datos[:, 1]
    ni  = datos[:, 2]
    return x, ne, ni


def graficar_mapa_2d(step, save=True, show=False):
    X, Y, rho_e, rho_i = cargar_campo(step)
    t_phys = step * DT

    vmax = max(rho_e.max(), rho_i.max())
    vmin = 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)

    im0 = axes[0].pcolormesh(X, Y, rho_e, cmap="plasma",
                             vmin=vmin, vmax=vmax, shading="auto")
    axes[0].set_title(r"Densidad electrónica  $\rho_e$")
    axes[0].set_xlabel(r"$x \, / \, \lambda_{De}$")
    axes[0].set_ylabel(r"$y \, / \, \lambda_{De}$")
    axes[0].set_aspect("equal")
    cb0 = fig.colorbar(im0, ax=axes[0])
    cb0.set_label(r"$\rho_e$")

    im1 = axes[1].pcolormesh(X, Y, rho_i, cmap="viridis",
                             vmin=vmin, vmax=vmax, shading="auto")
    axes[1].set_title(r"Densidad iónica  $\rho_i$")
    axes[1].set_xlabel(r"$x \, / \, \lambda_{De}$")
    axes[1].set_ylabel(r"$y \, / \, \lambda_{De}$")
    axes[1].set_aspect("equal")
    cb1 = fig.colorbar(im1, ax=axes[1])
    cb1.set_label(r"$\rho_i$")

    fig.suptitle(rf"Paso $t = {t_phys:.2f}\,\omega_{{pe}}^{{-1}}$  (step = {step})",
                 fontsize=14)

    if save:
        fname = os.path.join(OUT_DIR, f"densidad_2D_step_{step:05d}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def graficar_perfil_1d(step, save=True, show=False):
    x, ne, ni = cargar_perfil(step)
    t_phys = step * DT

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(x, ne, color="#d62728", lw=2.0, label=r"$\rho_e$  (electrones)")
    ax.plot(x, ni, color="#1f77b4", lw=2.0, label=r"$\rho_i$  (iones)")
    ax.fill_between(x, ne, ni, where=(ni >= ne), color="#1f77b4",
                    alpha=0.15, label=r"$\rho_i - \rho_e > 0$")
    ax.fill_between(x, ne, ni, where=(ne >  ni), color="#d62728",
                    alpha=0.15, label=r"$\rho_e - \rho_i > 0$")

    ax.set_xlabel(r"$x \, / \, \lambda_{De}$")
    ax.set_ylabel(r"$\rho$  (promedio en $y$)")
    ax.set_title(rf"Perfil de densidad  -  $t = {t_phys:.2f}\,\omega_{{pe}}^{{-1}}$")
    ax.set_xlim(0, Lx)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="best", framealpha=0.9)

    if save:
        fname = os.path.join(OUT_DIR, f"perfil_1D_step_{step:05d}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def panel_evolucion_2d(pasos=None, especie="e"):
    if pasos is None:
        pasos = listar_pasos()
    n = len(pasos)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.6*ncols, 3.2*nrows),
                             constrained_layout=True, squeeze=False)

    rho_max = 0.0
    cache = {}
    for s in pasos:
        X, Y, re_, ri_ = cargar_campo(s)
        cache[s] = (X, Y, re_ if especie == "e" else ri_)
        rho_max = max(rho_max, cache[s][2].max())

    cmap = "plasma" if especie == "e" else "viridis"
    simbolo = r"\rho_e" if especie == "e" else r"\rho_i"
    nombre  = "electrónica" if especie == "e" else "iónica"

    last_im = None
    for idx, s in enumerate(pasos):
        ax = axes[idx // ncols][idx % ncols]
        X, Y, R = cache[s]
        last_im = ax.pcolormesh(X, Y, R, cmap=cmap,
                                vmin=0.0, vmax=rho_max, shading="auto")
        ax.set_title(rf"$t = {s*DT:.1f}\,\omega_{{pe}}^{{-1}}$")
        ax.set_xlabel(r"$x / \lambda_{De}$")
        ax.set_ylabel(r"$y / \lambda_{De}$")
        ax.set_aspect("equal")

    for idx in range(n, nrows*ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    cb = fig.colorbar(last_im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label(rf"${simbolo}$")
    fig.suptitle(f"Evolución temporal de la densidad {nombre}", fontsize=15)

    fname = os.path.join(OUT_DIR, f"panel_evolucion_rho_{especie}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def panel_evolucion_perfiles(pasos=None):
    if pasos is None:
        pasos = listar_pasos()

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(pasos)))

    for c, s in zip(cmap, pasos):
        x, ne, ni = cargar_perfil(s)
        ax.plot(x, ne, color=c, ls="--", lw=1.6)
        ax.plot(x, ni, color=c, ls="-",  lw=1.8,
                label=rf"$t = {s*DT:.1f}\,\omega_{{pe}}^{{-1}}$")

    ax.set_xlabel(r"$x \, / \, \lambda_{De}$")
    ax.set_ylabel(r"$\rho$  (promedio en $y$)")
    ax.set_title(r"Evolución de $\rho_i$ (—) y $\rho_e$ (- -)")
    ax.set_xlim(0, Lx)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(ncol=2, fontsize=9, framealpha=0.9)

    fname = os.path.join(OUT_DIR, "panel_evolucion_perfiles.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pasos = listar_pasos()
    if not pasos:
        raise SystemExit("No se encontraron archivos fields_*.txt en el directorio actual.")

    print(f"Pasos detectados: {pasos}")

    for s in pasos:
        graficar_mapa_2d(s)
        graficar_perfil_1d(s)

    panel_evolucion_2d(pasos, especie="e")
    panel_evolucion_2d(pasos, especie="i")
    panel_evolucion_perfiles(pasos)

    print(f"Figuras guardadas en: {os.path.abspath(OUT_DIR)}")
