import numpy as np
import matplotlib.pyplot as plt
import os

def plot_phase_space(step):
    """
    Lee los archivos de fase generados por C++ y grafica el 
    diagrama de fase X vs Vx para electrones e iones.
    """
    fname_e = f"phase_e_{step}.txt"
    fname_i = f"phase_i_{step}.txt"
    
    # Crear la figura con dos subgráficos 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- 1. Espacio de fase de Electrones ---
    if os.path.exists(fname_e):
        # Columnas: 0=X, 1=Y, 2=Vx, 3=Vy, 4=Vz
        data_e = np.loadtxt(fname_e, comments='#')
        x_e = data_e[:, 0]
        vx_e = data_e[:, 2]
        
    
        ax1.scatter(x_e, vx_e, s=1, alpha=0.1, color='blue')
        ax1.set_title(f'Espacio de Fase Electrónico (Paso {step})', fontsize=13)
        ax1.set_xlabel('Posición X [$\\lambda_{De}$]', fontsize=12)
        ax1.set_ylabel('Velocidad $V_x$', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.5)
    else:
        ax1.set_title(f'Archivo {fname_e} no encontrado')

    # --- 2. Espacio de fase de Iones ---
    if os.path.exists(fname_i):
        data_i = np.loadtxt(fname_i, comments='#')
        x_i = data_i[:, 0]
        vx_i = data_i[:, 2]
        
        ax2.scatter(x_i, vx_i, s=1, alpha=0.1, color='red')
        ax2.set_title(f'Espacio de Fase Iónico (Paso {step})', fontsize=13)
        ax2.set_xlabel('Posición X [$\\lambda_{De}$]', fontsize=12)
        ax2.set_ylabel('Velocidad $V_x$', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.5)
    else:
        ax2.set_title(f'Archivo {fname_i} no encontrado')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    PASO_A_VISUALIZAR = 3000
    
    plot_phase_space(PASO_A_VISUALIZAR)