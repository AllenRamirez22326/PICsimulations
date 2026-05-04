import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os

# --- Parámetros de la simulación ---
NX = 101
NY = 32
LX = 50.0

# Archivo que deseamos leer
paso = 1000
filename = f'fields_{paso}.txt'

# --- Definición de la función de ajuste (Modelo Exponencial) ---
def modelo_exponencial(x, A, L, C):
    """
    A: Amplitud
    L: Longitud de decaimiento (debería ser cercana a 1 lambda_De)
    C: Offset (potencial en el bulk)
    """
    return A * np.exp(-x / L) + C

def plot_potential_with_fit():
    if not os.path.exists(filename):
        print(f"Error: No se encontró el archivo '{filename}'.")
        return

    try:
        # 1. Cargar datos
        data = np.loadtxt(filename)
        phi_2d = data[:, 3].reshape(NX, NY)
        
        # 2. Extraer el corte (mitad de la caja en Y)
        y_index = NY // 2
        phi_cut = phi_2d[:, y_index]
        x_vals = np.linspace(0, LX, NX)

        # 3. Preparar el ajuste (Curve Fitting)
        x_fit_region = x_vals[0:25] 
        phi_fit_region = phi_cut[0:25]

        # p0 es una estimación inicial [A, L, C]
        p0 = [phi_cut[0], 1.0, 0.0]
        popt, pcov = curve_fit(modelo_exponencial, x_fit_region, phi_fit_region, p0=p0)
        
        A_fit, L_fit, C_fit = popt

        # --- Configuración del Gráfico ---
        plt.figure(figsize=(9, 6))
        
        # Datos de la simulación
        plt.plot(x_vals, phi_cut, 'o', markersize=4, alpha=0.5, color='purple', label='Simulación PIC')
        
        # Curva ajustada
        x_plot = np.linspace(0, 25, 100)
        plt.plot(x_plot, modelo_exponencial(x_plot, *popt), 'r-', linewidth=2, 
                 label=f'Ajuste: $L = {L_fit:.2f} \\lambda_{{De}}$')

        # Formato
        plt.title(f'Ajuste del Potencial $\phi$ (Paso {paso})', fontsize=14)
        plt.xlabel('Posición x [$\\lambda_{De}$]', fontsize=12)
        plt.ylabel('Potencial $\phi$ [$T_e/e$]', fontsize=12)
        
        # Mostrar parámetros en el gráfico
        texto_ajuste = f"Modelo: $A \\cdot e^{{-x/L}} + C$\n$L_{{ajustado}} = {L_fit:.3f} \\lambda_{{De}}$"
        plt.gca().text(0.5, 0.2, texto_ajuste, transform=plt.gca().transAxes, 
                       bbox=dict(facecolor='white', alpha=0.8))

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        plt.savefig(f'phi_fit_{paso}.png', dpi=120)
        print(f"Ajuste completado. L estimado: {L_fit:.4f}")
        plt.show()

    except Exception as e:
        print(f"Error al procesar: {e}")

if __name__ == '__main__':
    plot_potential_with_fit()