#!/usr/bin/env python3
"""
Visualiza el potencial eléctrico φ(x,y) en 2D del simulador de sheath PIC2D.
Lee fields_*.txt y produce mapas de calor en 4 instantes de la simulación.

Uso:  python3 plot_phi_2d.py
"""
import glob, re, sys
import numpy as np
import matplotlib.pyplot as plt

# --- Parámetros ---
NX = 101
NY = 32
LX = 50.0
LY = 16.0
DT = 0.05

def step_from_filename(f):
    return int(re.search(r'fields_(\d+)\.txt', f).group(1))

# Cargar archivos ordenados numéricamente por paso
files = glob.glob('fields_*.txt')
files.sort(key=step_from_filename)
if not files:
    sys.exit("No se encontraron fields_*.txt en el directorio actual")

# Elegir 4 instantes representativos (inicio, dos intermedios, final)
idx = sorted(set([0, len(files)//3, 2*len(files)//3, len(files)-1]))
files_to_plot = [files[i] for i in idx]

# Pre-cargar todo para fijar la escala de color común
snapshots = []
for f in files_to_plot:
    data = np.loadtxt(f)

    phi = data[:, 3].reshape(NX, NY).T
    snapshots.append({'step': step_from_filename(f), 'phi': phi})

vmin = min(s['phi'].min() for s in snapshots)
vmax = max(s['phi'].max() for s in snapshots)

if vmin < 0 < vmax:
    v = max(abs(vmin), abs(vmax)); vmin, vmax = -v, v

# --- 2x2 grid: evolución de phi(x,y) ---
n = len(snapshots)
nrows = (n + 1) // 2
fig, axes = plt.subplots(nrows, 2, figsize=(12, 3.6*nrows), squeeze=False)

for ax, s in zip(axes.flat, snapshots):
    im = ax.imshow(s['phi'], origin='lower',
                   extent=[0, LX, 0, LY], aspect='auto',
                   cmap='RdBu_r', vmin=vmin, vmax=vmax,
                   interpolation='bilinear')

    
    levels = np.arange(np.floor(vmin*5)/5, np.ceil(vmax*5)/5 + 0.2, 0.2)
    if len(levels) > 1:
        cs = ax.contour(s['phi'], levels=levels,
                        extent=[0, LX, 0, LY], origin='lower',
                        colors='black', linewidths=0.5, alpha=0.4)
        ax.clabel(cs, inline=True, fontsize=7, fmt='%.1f')

    ax.set_title(f"t = {s['step']*DT:.1f} ω_pe⁻¹")
    ax.set_xlabel('x  [λ_De]')
    ax.set_ylabel('y  [λ_De]')
    plt.colorbar(im, ax=ax, label='φ [T_e/e]')

# Apagar subplots sobrantes
for ax in axes.flat[n:]:
    ax.set_visible(False)

fig.suptitle('Potencial φ(x,y) — Evolución del Plasma Sheath', fontsize=13)
fig.tight_layout()
fig.savefig('phi_2d.png', dpi=120, bbox_inches='tight')
print("Guardado: phi_2d.png")