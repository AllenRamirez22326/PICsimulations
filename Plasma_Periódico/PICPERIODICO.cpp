/*
PIC2D - Simulador de Plasma
Autor: Allen Ramírez (Universidad del Valle de Guatemala)
Año: 2026
Descripción: Código Particle-In-Cell (PIC) 2.5D
*/

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <string>
#include <algorithm> 


// --- PARÁMETROS Y GEOMETRÍA DEL SISTEMA ---
const double L = 6.4;     // longitudes de debye  
const int N = 100000;      // particulas    
const int Ny= 64;           // celdas   y
const int Nx= 64;             // celdas x
const double DT = 0.01;        // tiempo (w^-1)
const int STEPS = 200;       // paso 
const double VB= 5.0;         //Velocidad del haz del two stream
const double B0 = 20.0; // campo magnético

const double DX = L / double(Nx); // delta x
const double DY=  L / double(Ny); // delta y

using Vector = std::vector<double>;
using Matrix= std::vector<std::vector<double>>;

std::mt19937 gen(std::random_device{}()); 
// Distribución para el Two-Stream
double distribution(double vb) {
    std::uniform_real_distribution<> dis(0.0, 1.0);
    double v, f, x;
    double fmax = 0.5 * (1.0 + std::exp(-2.0 * vb * vb));
    double vmin = -5.0 * vb;
    double vmax = +5.0 * vb;

    
    while (true) {
        v = vmin + (vmax - vmin) * dis(gen);
        
        f = 0.5 * (std::exp(-(v - vb)*(v - vb) / 2.0) + 
                   std::exp(-(v + vb)*(v + vb) / 2.0));
        x = fmax * dis(gen);
        
        if (x <= f) return v; 
    }
}       

// ESTRUCTURA DE DIAGNÓSTICOS 
struct Diagnostics {
    double kinetic_energy_e;
    double kinetic_energy_i;
    double field_energy;
    double total_energy;
};

// FUNCIÓN DE CÁLCULO DE ENERGÍA 
Diagnostics ComputeDiagnostics(const Vector& vx_e, const Vector& vy_e, const Vector& vz_e,
                               const Vector& vx_i, const Vector& vy_i, const Vector& vz_i,
                               const Matrix& Ex, const Matrix& Ey,
                               const Matrix &rho, const Matrix &phi,
                               double m_e, double m_i) {
    Diagnostics diag = {0.0, 0.0, 0.0, 0.0};
     // energia cinética de los electrones                           
    for (int i = 0; i < N; i++) {
        double v2 = vx_e[i]*vx_e[i] + vy_e[i]*vy_e[i] + vz_e[i]*vz_e[i];
        diag.kinetic_energy_e += 0.5 * m_e * v2;
    }
    // energía cinética de los iones
    for (int i = 0; i < N; i++) {
        double v2 = vx_i[i]*vx_i[i] + vy_i[i]*vy_i[i] + vz_i[i]*vz_i[i];
        diag.kinetic_energy_i += 0.5 * m_i * v2;
    }
    // energía del campo eléctrico
    for (int i = 0; i < Nx; i++) {
        for (int k = 0; k < Ny; k++) {
            double E2 = Ex[i][k]*Ex[i][k] + Ey[i][k]*Ey[i][k];
            diag.field_energy += 0.5 * E2;
        }
    }

    diag.total_energy = diag.kinetic_energy_e + diag.kinetic_energy_i + diag.field_energy;
    return diag;
}

// 2. DEPOSICIÓN DE CARGA 
void DepositSpecies(const Vector& rx, const Vector& ry, Matrix& rho_species) {
    //Limpiamos la matriz de densidad
    for (int i = 0; i < Nx; i++) {
        std::fill(rho_species[i].begin(), rho_species[i].end(), 0.0);
    }
    
    for (int i = 0; i < N; i++) {
        // Guardamos la posición en variables temporales
        double r_effx = rx[i];
        double r_effy = ry[i];

        if (r_effx<0.0) r_effx+=L;
        if (r_effx>=L) r_effx-=L;
        
        // Y: Seguridad para fronteras periódicas
        if (r_effy < 0.0) r_effy += L;
        if (r_effy >= L)  r_effy -= L;

        int j = int(r_effx / DX);
        int k = int(r_effy / DY);
        
        // Distancia fraccional de la partícula a la celda
        double dx_frac = (r_effx / DX) - double(j); 
        double dy_frac = (r_effy / DY) - double(k);
        
        int j_next = (j + 1)%Nx;
        int k_next = (k + 1) % Ny; 
        // Calculamos el peso por nodo
        rho_species[j][k]         += (1.0 - dx_frac) * (1.0 - dy_frac); 
        rho_species[j_next][k]    += (dx_frac)       * (1.0 - dy_frac); 
        rho_species[j][k_next]    += (1.0 - dx_frac) * (dy_frac); 
        rho_species[j_next][k_next] += (dx_frac)       * (dy_frac); 
    }
}

// 3. SOLUCIONADOR DE CAMPO 
void SolvePoisson(const Matrix& rho, Matrix& phi, Matrix& Ex, Matrix& Ey) {
    int MAX_ITER = 5000; 
    double dx2 = DX * DX;
    double dy2 = DY * DY;
    double denom = 2.0 * (dx2 + dy2);
    Matrix phi_new(Nx, std::vector<double>(Ny, 0.0));
    
    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < Nx ; i++) { 
            int i_prev=(i-1+Nx)%Nx;
            int i_next=(i+1)%Nx;
            for (int k = 0; k < Ny; k++) { // Y itera sobre toda la cuadrícula
                int k_up = (k + 1) % Ny;
                int k_down = (k - 1 + Ny) % Ny;
                
                phi_new[i][k] = (dy2 * (phi[i_next][k] + phi[i_prev][k]) +
                             dx2 * (phi[i][k_up] + phi[i][k_down]) +
                             dx2 * dy2 * rho[i][k]) / denom;

                phi[i][k]=phi[i][k]+1.4*(phi_new[i][k]-phi[i][k]);
            }
        }
    }
   
    // 3. Campo Eléctrico
for (int i = 0; i < Nx; i++) {
    int i_prev = (i - 1 + Nx) % Nx;
    int i_next = (i + 1) % Nx;
    for (int k = 0; k < Ny; k++) {
        int k_up   = (k + 1) % Ny;
        int k_down = (k - 1 + Ny) % Ny;
        Ex[i][k] = -(phi[i_next][k] - phi[i_prev][k]) / (2.0 * DX);
        Ey[i][k] = -(phi[i][k_up]   - phi[i][k_down]) / (2.0 * DY);
    }
}
}

// CAMPO MAGNÉTICO HEXAPOLAR 
void GetHexapoleB(double x, double y, double B0_mag, double domain_L, double &Bx, double &By, double &Bz) {
    double xc = x - (domain_L / 2.0);
    double yc = y - (domain_L / 2.0);
    double scale = 1.0 / (domain_L * domain_L); 
    
    Bx = B0_mag * (xc * xc - yc * yc) * scale;
    By = -B0_mag * (2.0 * xc * yc) * scale;
    Bz = 0.0;
}


// 4. ECUACIONES DE MOVIMIENTO 
void PushParticles(Vector& rx, Vector& ry, Vector& vx, Vector& vy, Vector& vz, 
                   const Matrix& Ex, const Matrix& Ey, 
                   double B0_mag, double q, double m) {

    double qtm = q / m;
    double qtm_dt_half = qtm * DT * 0.5;  

    for(int i=0; i<N; i++) {
        
        // Guardar posiciones en variables temporales
        double r_effx = rx[i];
        double r_effy = ry[i];
        // Aplicamos condiciones de frontera
        if (r_effx < 0.0) r_effx += L;
        if (r_effx >= L)  r_effx -= L;
        if (r_effy < 0.0) r_effy += L; // Y Periódico
        if (r_effy >= L)  r_effy -= L; // Y Periódico
        // Calculamos índices
        int j = int(r_effx / DX);
        int k_idx = int(r_effy / DY); 

        if (j >= Nx) j %= Nx;
        if (j < 0) j += Nx;
        
        if (k_idx < 0) k_idx += Ny;
        if (k_idx >= Ny) k_idx %= Ny;

        double dx_frac = (r_effx / DX) - double(j); 
        double dy_frac = (r_effy / DY) - double(k_idx);
        
        int j_next = (j + 1)%Nx;
        int k_next = (k_idx + 1) % Ny; // Y Periódico
        // Calculamos el peso
        double w00 = (1-dx_frac)*(1-dy_frac);
        double w10 = (dx_frac)*(1-dy_frac);
        double w01 = (1-dx_frac)*(dy_frac);
        double w11 = (dx_frac)*(dy_frac);
        // Calculamos el peso del campo eléctrico
        double E_partx = Ex[j][k_idx]*w00 + Ex[j_next][k_idx]*w10 + Ex[j][k_next]*w01 + Ex[j_next][k_next]*w11;
        double E_party = Ey[j][k_idx]*w00 + Ey[j_next][k_idx]*w10 + Ey[j][k_next]*w01 + Ey[j_next][k_next]*w11;
        double E_partz = 0.0; 
        
        // Calculamos el campo magnético (en este caso solo hexapolar)
        double Bx_local, By_local, Bz_local;
        GetHexapoleB(rx[i], ry[i], B0_mag, L, Bx_local, By_local, Bz_local);

        //Algoritmo de Boris
        double tx = qtm_dt_half * Bx_local;
        double ty = qtm_dt_half * By_local;
        double tz = qtm_dt_half * Bz_local;
        
        double t_sq = tx*tx + ty*ty + tz*tz;
        
        double s_factor = 2.0 / (1.0 + t_sq);
        double sx = tx * s_factor;
        double sy = ty * s_factor;
        double sz = tz * s_factor;

        double v_minus_x = vx[i] + E_partx * qtm_dt_half;
        double v_minus_y = vy[i] + E_party * qtm_dt_half;
        double v_minus_z = vz[i] + E_partz * qtm_dt_half;

        double v_prime_x = v_minus_x + (v_minus_y * tz - v_minus_z * ty);
        double v_prime_y = v_minus_y + (v_minus_z * tx - v_minus_x * tz);
        double v_prime_z = v_minus_z + (v_minus_x * ty - v_minus_y * tx);

        double v_plus_x = v_minus_x + (v_prime_y * sz - v_prime_z * sy);
        double v_plus_y = v_minus_y + (v_prime_z * sx - v_prime_x * sz);
        double v_plus_z = v_minus_z + (v_prime_x * sy - v_prime_y * sx);

        vx[i] = v_plus_x + E_partx * qtm_dt_half;
        vy[i] = v_plus_y + E_party * qtm_dt_half;
        vz[i] = v_plus_z + E_partz * qtm_dt_half;

        //  4. ACTUALIZACIÓN DE POSICIÓN 
        // Avance en X (absorbe y manda al infinito)
        rx[i] += vx[i] * DT;
        if (rx[i] < 0.0) {
            rx[i] +=L;
        } 
        else if (rx[i] >= L) {
            rx[i] -=L;    
        }

        // Avance en Y 
        ry[i] += vy[i] * DT;
        if (ry[i] < 0.0) {
            ry[i] += L; 
        } 
        else if (ry[i] >= L) {
            ry[i] -= L;
        }
    }
}

    //  5. GUARDADO DE DATOS 
void SaveData(int step, 
              const Vector& rx_e, const Vector& ry_e, 
              const Vector& vx_e, const Vector& vy_e, const Vector& vz_e,
              const Vector& rx_i, const Vector& ry_i, 
              const Vector& vx_i, const Vector& vy_i, const Vector& vz_i,
              const Matrix& rho, const Matrix& phi, 
              const Matrix& Ex, const Matrix& Ey) 
{
    std::string fname_phase_e = "phase_e_" + std::to_string(step) + ".txt";
    std::ofstream file_pe(fname_phase_e);
    file_pe << "# X Y Vx Vy Vz\n";
    for(int i = 0; i < N; i++) {
        file_pe << rx_e[i] << " " << ry_e[i] << " " 
                << vx_e[i] << " " << vy_e[i] << " " << vz_e[i] << "\n";
    }
    file_pe.close();

    std::string fname_phase_i = "phase_i_" + std::to_string(step) + ".txt";
    std::ofstream file_pi(fname_phase_i);
    file_pi << "# X Y Vx Vy Vz\n";
    for(int i = 0; i < N; i++) {
        file_pi << rx_i[i] << " " << ry_i[i] << " " 
                << vx_i[i] << " " << vy_i[i] << " " << vz_i[i] << "\n";
    }
    file_pi.close();

    std::string fname_field = "fields_" + std::to_string(step) + ".txt";
    std::ofstream file_f(fname_field);
    file_f << "# X Y Rho Phi Ex Ey\n";
    for (int i = 0; i < Nx; i++) {
        for (int k = 0; k < Ny; k++) {
            double x_pos = double(i) * DX;
            double y_pos = double(k) * DY;
            file_f << x_pos << " " << y_pos << " " 
                   << rho[i][k] << " " << phi[i][k] << " " 
                   << Ex[i][k] << " " << Ey[i][k] << "\n";
        }
    }
    file_f.close();

    std::cout << "Paso " << step << " guardado (Electrones, Iones y Campos).\n";
}

// --- MAIN  ---
int main() {
    std::cout << "Iniciando simulacion PIC 2.5D...\n";

    std::vector<double> rx(N), ry(N);
    std::vector<double> vx(N), vy(N), vz(N, 0.0);

    std::vector<double> rx_ion(N), ry_ion(N);
    std::vector<double> vx_ion(N), vy_ion(N), vz_ion(N, 0.0);

    Matrix rho_e(Nx, std::vector<double>(Ny, 0.0));
    Matrix rho_i(Nx, std::vector<double>(Ny, 0.0));
    Matrix rho(Nx, std::vector<double>(Ny, 0.0)); 
    Matrix phi(Nx, std::vector<double>(Ny, 0.0));
    Matrix Ex(Nx, std::vector<double>(Ny, 0.0));
    Matrix Ey(Nx, std::vector<double>(Ny, 0.0));

    const double q_e = -1.0;
    const double m_e = 1.0;
    const double q_i = 1.0;
    const double m_i = 1836.0; 
    const double B0 = 0.0;   

    std::uniform_real_distribution<> dis_pos( 0.2*L,  0.8*L);
    std::normal_distribution<> maxwellian_e(1, 1.0);
    
   
    std::normal_distribution<> maxwellian_i(0.0, 1);

    std::ofstream energy_file("energy_data.txt");
    energy_file << "# Time KinEnergy_e KinEnergy_i FieldEnergy TotalEnergy\n";
    // Inicializamos las partículas
    for (int i = 0; i < N; i++) {
        rx[i] = dis_pos(gen);
        ry[i] = dis_pos(gen);     
        vx[i] = maxwellian_e(gen); 
        vy[i] = maxwellian_e(gen);
        vz[i] = maxwellian_e(gen);

        rx_ion[i] = dis_pos(gen);
        ry_ion[i] = dis_pos(gen);
        vx_ion[i] = maxwellian_i(gen);
        vy_ion[i] = maxwellian_i(gen);
        vz_ion[i] = maxwellian_i(gen);
    }

    double factor = 1 / (DX * DY);

    for (int t = 0; t <= STEPS; t++) {
        // Algoritmo principal
        DepositSpecies(rx, ry, rho_e);
        DepositSpecies(rx_ion, ry_ion, rho_i);
        
        for (int i = 0; i < Nx; i++) {
            for (int k = 0; k < Ny; k++) {
                rho[i][k] = (rho_i[i][k] * q_i + rho_e[i][k] * q_e) * factor;
            }
        }
        
        SolvePoisson(rho, phi, Ex, Ey);
        
        PushParticles(rx, ry, vx, vy, vz, Ex, Ey, B0, q_e, m_e); 
        PushParticles(rx_ion, ry_ion, vx_ion, vy_ion, vz_ion, Ex, Ey, B0, q_i, m_i);


        if (t % 50 == 0) {
            SaveData(t, rx, ry, vx, vy, vz, 
                        rx_ion, ry_ion, vx_ion, vy_ion, vz_ion, 
                        rho, phi, Ex, Ey);
            
           
            Diagnostics diag = ComputeDiagnostics(vx, vy, vz, vx_ion, vy_ion, vz_ion, 
                                                  Ex, Ey,rho,phi, m_e, m_i);
            
            energy_file << t * DT << " " 
                        << diag.kinetic_energy_e << " " 
                        << diag.kinetic_energy_i << " " 
                        << diag.field_energy << " " 
                        << diag.total_energy << "\n";
        }
    }
    energy_file.close();
    
    std::cout << "Simulacion terminada. Presiona Enter para salir.\n";
    std::cin.get(); 
    return 0;
}