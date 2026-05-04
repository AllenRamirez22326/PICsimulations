import numpy as np
import matplotlib.pyplot as plt
import glob, re

DT  = 0.01
M_E = 1.0
M_I = 1836.0

def get_steps(sp):
    fs = glob.glob(f"phase_{sp}_*.txt")
    return sorted(int(re.search(rf"phase_{sp}_(\d+)\.txt", f).group(1)) for f in fs)

def gaussian(v, mu, sigma):
    return np.exp(-(v - mu) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)

steps_e = get_steps("e")
steps_i = get_steps("i")
if not steps_e or not steps_i:
    raise SystemExit("No se encontraron archivos phase_e_*.txt / phase_i_*.txt.")

snaps = [steps_e[0], steps_e[len(steps_e)//2], steps_e[-1]]
comps = ["v_x", "v_y", "v_z"]

fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for sp_idx, sp in enumerate(["e", "i"]):
    for c in range(3):
        ax = axes[sp_idx, c]
        for step in snaps:
            d = np.loadtxt(f"phase_{sp}_{step}.txt", comments="#")
            v = d[:, 2 + c]
            mu, sg = v.mean(), v.std()
            ax.hist(v, bins=80, density=True, histtype="step",
                    label=fr"$t={step*DT:.1f}$: $\mu$={mu:.2f}, $\sigma$={sg:.2f}")
            vv = np.linspace(v.min(), v.max(), 300)
            ax.plot(vv, gaussian(vv, mu, sg), "--", alpha=0.6)
        ax.set_xlabel(f"${comps[c]}\\,[v_{{th}}]$")
        ax.set_ylabel(r"$f(v)$")
        ax.set_title(f"{'Electrones' if sp=='e' else 'Iones'}: ${comps[c]}$")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("maxwellian_snapshots.png", dpi=120)

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
for sp_idx, (sp, m) in enumerate([("e", M_E), ("i", M_I)]):
    steps = get_steps(sp)
    times = np.array(steps) * DT
    T = np.zeros((len(steps), 3))
    for j, step in enumerate(steps):
        d = np.loadtxt(f"phase_{sp}_{step}.txt", comments="#")
        for c in range(3):
            T[j, c] = m * np.var(d[:, 2 + c])
    ax = axes2[sp_idx]
    ax.plot(times, T[:, 0], label=r"$T_x$")
    ax.plot(times, T[:, 1], label=r"$T_y$")
    ax.plot(times, T[:, 2], label=r"$T_z$")
    ax.plot(times, T.mean(axis=1), "k--", label=r"$\bar{T}$")
    ax.set_xlabel(r"Tiempo  [$\omega_{pe}^{-1}$]")
    ax.set_ylabel(r"$T = m\,\langle(v-\bar v)^2\rangle\ \ [T_e]$")
    ax.set_title("Electrones" if sp == "e" else "Iones")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("temperature_evolution.png", dpi=120)
plt.show()
