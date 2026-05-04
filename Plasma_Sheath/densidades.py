import numpy as np
import matplotlib.pyplot as plt
import os

def plot_densities_y_slice(step, target_y):
    """
    Lee el archivo fields generado por C++ y grafica la densidad electrónica e iónica
    en un corte 1D para un valor de Y específico.
    """
    filename = f"fields_{step}.txt"
    
    if not os.path.exists(filename):
        print(f"Error: No se encontró el archivo '{filename}'.")
        return

    data = np.loadtxt(filename, comments='#')
    

    X_all = data[:, 0]
    Y_all = data[:, 1]
    rho_e_all = data[:, 6]  # Densidad electrónica
    rho_i_all = data[:, 7]  # Densidad iónica
    
    # Encontrar el valor de Y en la malla más cercano al solicitado
    y_unique = np.unique(Y_all)
    closest_y = y_unique[np.argmin(np.abs(y_unique - target_y))]
    print(f"Valor Y solicitado: {target_y} | Valor Y utilizado (en malla): {closest_y}")

    # Filtrar los datos para aislar solo el corte en Y
    mask = np.isclose(Y_all, closest_y)
    
    X_slice = X_all[mask]
    rho_e_slice = rho_e_all[mask]
    rho_i_slice = rho_i_all[mask]
    
    # Crear la gráfica
    plt.figure(figsize=(9, 6))
    
    # Graficar electrones e iones con diferentes estilos para distinguirlos bien
    plt.plot(X_slice, rho_e_slice, label='Electrones ($n_e$)', color='blue', linewidth=2)
    plt.plot(X_slice, rho_i_slice, label='Iones ($n_i$)', color='red', linestyle='--', linewidth=2)
    
    # Formato de la gráfica
    plt.title(f'Corte 1D de Densidades en Y = {closest_y:.3f} (Paso {step})', fontsize=14)
    plt.xlabel('X [$\\lambda_{De}$]', fontsize=12)
    plt.ylabel('$\\rho$', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12, loc='best')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
 
    PASO_A_VISUALIZAR = 3000 
    Y_OBJETIVO = 8
    
    plot_densities_y_slice(PASO_A_VISUALIZAR, Y_OBJETIVO)