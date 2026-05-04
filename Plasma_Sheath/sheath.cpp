/*
PIC2D - Simulador de Plasma Sheath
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
const double Lx = 50.0;          // longitudes de Debye  (X: paredes absorbentes)
const double Ly = 16.0;          // longitudes de Debye  (Y: periódico)
const int N = 100000;            // partículas iniciales por especie
const int Ny = 32;               // nodos en Y (periódico)
const int Nx = 101;              // nodos en X (paredes en i=0 e i=Nx-1)
const double DT = 0.05;          // tiempo (omega_pe^-1)
const int STEPS = 3000;         // paso
const double VTH_E = 1.0;        // velocidad térmica de electrones
const double M_RATIO = 100.0;    // razón m_i/m_e (reducida)
const double T_RATIO = 0.1;      // razón T_i/T_e
const double VTH_I = std::sqrt(T_RATIO / M_RATIO); // velocidad térmica iónica
const double B0 = 20.0;           // campo magnético

const double DX = Lx / double(Nx - 1); // delta x
const double DY = Ly / double(Ny);     // delta y

// Potenciales en las paredes (Dirichlet)
const double PHI_LEFT  = 0.0;
const double PHI_RIGHT = 0.0;

using Vector = std::vector<double>;
using Matrix= std::vector<std::vector<double>>;

std::mt19937 gen(std::random_device{}()); 

// Distribución Maxwelliana 
double Maxwellian(double vth) {
    std::uniform_real_distribution<> dis(0.0, 1.0);
    double v, f, x;
    double fmax = 1.0;
    double vmin = -5.0 * vth;
    double vmax = +5.0 * vth;

    while (true) {
        v = vmin + (vmax - vmin) * dis(gen);
        f = std::exp(-v*v / (2.0*vth*vth));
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
    int    Ne_alive;
    int    Ni_alive;
};

// FUNCIÓN DE CÁLCULO DE ENERGÍA 
Diagnostics ComputeDiagnostics(const Vector& vx_e, const Vector& vy_e, const Vector& vz_e,
                               const Vector& vx_i, const Vector& vy_i, const Vector& vz_i,
                               const Matrix& Ex, const Matrix& Ey,
                               const Matrix &rho, const Matrix &phi,
                               double m_e, double m_i) {
    Diagnostics diag = {0.0, 0.0, 0.0, 0.0, 0, 0};
    int Ne = vx_e.size();
    int Ni = vx_i.size();

    // energia cinética de los electrones                           
    for (int i = 0; i < Ne; i++) {
        double v2 = vx_e[i]*vx_e[i] + vy_e[i]*vy_e[i] + vz_e[i]*vz_e[i];
        diag.kinetic_energy_e += 0.5 * m_e * v2;
    }
    // energía cinética de los iones
    for (int i = 0; i < Ni; i++) {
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
    
    diag.Ne_alive = Ne;
    diag.Ni_alive = Ni;
    diag.total_energy = diag.kinetic_energy_e + diag.kinetic_energy_i + diag.field_energy;
    return diag;
}

// 2. DEPOSICIÓN DE CARGA (X: pared, Y: periódico) 
void DepositSpecies(const Vector& rx, const Vector& ry, Matrix& rho_species) {
    int N_alive = rx.size();

    //Limpiamos la matriz de densidad
    for (int i = 0; i < Nx; i++) {
        std::fill(rho_species[i].begin(), rho_species[i].end(), 0.0);
    }
    
    for (int i = 0; i < N_alive; i++) {
        // Guardamos la posición en variables temporales
        double r_effx = rx[i];
        double r_effy = ry[i];

        // X: NO periódico 
        // Y: Seguridad para fronteras periódicas
        if (r_effy < 0.0) r_effy += Ly;
        if (r_effy >= Ly) r_effy -= Ly;

        int j = int(r_effx / DX);
        int k = int(r_effy / DY);

        // Clamp en X 
        if (j < 0)      j = 0;
        if (j > Nx - 2) j = Nx - 2;
        if (k >= Ny)    k = Ny - 1;
        
        // Distancia fraccional de la partícula a la celda
        double dx_frac = (r_effx / DX) - double(j); 
        double dy_frac = (r_effy / DY) - double(k);
        
        int j_next = j + 1;          // X NO periódico
        int k_next = (k + 1) % Ny;   // Y periódico

        // Calculamos el peso por nodo
        rho_species[j][k]           += (1.0 - dx_frac) * (1.0 - dy_frac); 
        rho_species[j_next][k]      += (dx_frac)       * (1.0 - dy_frac); 
        rho_species[j][k_next]      += (1.0 - dx_frac) * (dy_frac); 
        rho_species[j_next][k_next] += (dx_frac)       * (dy_frac); 
    }
}

// 3. SOLUCIONADOR DE CAMPO (Dirichlet en X, Periódico en Y)
void SolvePoisson(const Matrix& rho, Matrix& phi, Matrix& Ex, Matrix& Ey) {
    const int    MAX_ITER = 10000; 
    const double TOL      = 1e-5;
    const double OMEGA    = 1.7;
    double dx2 = DX * DX;
    double dy2 = DY * DY;
    double denom = 2.0 * (dx2 + dy2);

    // Fijar paredes (Dirichlet)
    for (int k = 0; k < Ny; k++) {
        phi[0][k]      = PHI_LEFT;
        phi[Nx - 1][k] = PHI_RIGHT;
    }
    
    for (int iter = 0; iter < MAX_ITER; iter++) {
        double max_res = 0.0;
        for (int i = 1; i < Nx - 1; i++) {       // Solo nodos interiores en X
            for (int k = 0; k < Ny; k++) {       // Y itera sobre toda la cuadrícula
                int k_up   = (k + 1) % Ny;
                int k_down = (k - 1 + Ny) % Ny;
                
                double phi_gs = (dy2 * (phi[i+1][k] + phi[i-1][k]) +
                                 dx2 * (phi[i][k_up] + phi[i][k_down]) +
                                 dx2 * dy2 * rho[i][k]) / denom;
                double dphi = phi_gs - phi[i][k];
                phi[i][k] += OMEGA * dphi;
                if (std::abs(dphi) > max_res) max_res = std::abs(dphi);
            }
        }
        if (max_res < TOL) break;
    }
   
    // 3. Campo Eléctrico
    for (int i = 0; i < Nx; i++) {
        for (int k = 0; k < Ny; k++) {
            int k_up   = (k + 1) % Ny;
            int k_down = (k - 1 + Ny) % Ny;
            
            if      (i == 0)        Ex[i][k] = -(phi[1][k]      - phi[0][k])      / DX;
            else if (i == Nx - 1)   Ex[i][k] = -(phi[Nx-1][k]   - phi[Nx-2][k])   / DX;
            else                    Ex[i][k] = -(phi[i+1][k]    - phi[i-1][k])    / (2.0 * DX);

            Ey[i][k] = -(phi[i][k_up]   - phi[i][k_down]) / (2.0 * DY);
        }
    }
}

// CAMPO MAGNÉTICO HEXAPOLAR 
void GetHexapoleB(double x, double y, double B0_mag,
                  double Lx_dom, double Ly_dom,
                  double &Bx, double &By, double &Bz) {
    double xc = x - (Lx_dom / 2.0);
    double yc = y - (Ly_dom / 2.0);
    double scale = 1.0 / (Lx_dom * Ly_dom);     
    
    Bx = B0_mag * (xc * xc - yc * yc) * scale;
    By = -B0_mag * (2.0 * xc * yc) * scale;
    Bz = 0.0;
}


inline void KillParticle(Vector& rx, Vector& ry, Vector& vx, Vector& vy, Vector& vz, int i) {
    int last = rx.size() - 1;
    rx[i] = rx[last]; ry[i] = ry[last];
    vx[i] = vx[last]; vy[i] = vy[last]; vz[i] = vz[last];
    rx.pop_back(); ry.pop_back();
    vx.pop_back(); vy.pop_back(); vz.pop_back();
}

inline void AddParticle(Vector& rx, Vector& ry, Vector& vx, Vector& vy, Vector& vz,
                        double x, double y, double u, double v, double w) {
    rx.push_back(x); ry.push_back(y);
    vx.push_back(u); vy.push_back(v); vz.push_back(w);
}

// 4. ECUACIONES DE MOVIMIENTO 
void PushParticles(Vector& rx, Vector& ry, Vector& vx, Vector& vy, Vector& vz, 
                   const Matrix& Ex, const Matrix& Ey, 
                   double B0_mag, double q, double m,
                   int& abs_left, int& abs_right) {

    double qtm = q / m;
    double qtm_dt_half = qtm * DT * 0.5;  

    int i = 0;
    while (i < (int)rx.size()) {
        
        // Guardar posiciones en variables temporales
        double r_effx = rx[i];
        double r_effy = ry[i];
        // Aplicamos condiciones de frontera (solo Y)
        if (r_effy < 0.0) r_effy += Ly;
        if (r_effy >= Ly) r_effy -= Ly;

        // Calculamos índices
        int j = int(r_effx / DX);
        int k_idx = int(r_effy / DY); 

        if (j < 0)      j = 0;
        if (j > Nx - 2) j = Nx - 2;
        if (k_idx < 0)   k_idx += Ny;
        if (k_idx >= Ny) k_idx %= Ny;

        double dx_frac = (r_effx / DX) - double(j); 
        double dy_frac = (r_effy / DY) - double(k_idx);
        
        int j_next = j + 1;             // X NO periódico
        int k_next = (k_idx + 1) % Ny;  // Y periódico

        // Calculamos el peso
        double w00 = (1-dx_frac)*(1-dy_frac);
        double w10 = (dx_frac)*(1-dy_frac);
        double w01 = (1-dx_frac)*(dy_frac);
        double w11 = (dx_frac)*(dy_frac);
        // Calculamos el peso del campo eléctrico
        double E_partx = Ex[j][k_idx]*w00 + Ex[j_next][k_idx]*w10 + Ex[j][k_next]*w01 + Ex[j_next][k_next]*w11;
        double E_party = Ey[j][k_idx]*w00 + Ey[j_next][k_idx]*w10 + Ey[j][k_next]*w01 + Ey[j_next][k_next]*w11;
        double E_partz = 0.0; 
        
        // Calculamos el campo magnético hexapolar
        double Bx_local, By_local, Bz_local;
        GetHexapoleB(rx[i], ry[i], B0_mag, Lx, Ly, Bx_local, By_local, Bz_local);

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
        
        rx[i] += vx[i] * DT;
        if (rx[i] <= 0.0) {
            abs_left++;
            KillParticle(rx, ry, vx, vy, vz, i);
            continue;        
        }
        else if (rx[i] >= Lx) {
            abs_right++;
            KillParticle(rx, ry, vx, vy, vz, i);
            continue;
        }

        // Avance en Y (periódico)
        ry[i] += vy[i] * DT;
        if (ry[i] < 0.0) {
            ry[i] += Ly; 
        } 
        else if (ry[i] >= Ly) {
            ry[i] -= Ly;
        }

        i++;
    }
}


void InjectPair(Vector& rx_e, Vector& ry_e, Vector& vx_e, Vector& vy_e, Vector& vz_e,
                Vector& rx_i, Vector& ry_i, Vector& vx_i, Vector& vy_i, Vector& vz_i,
                int n_pairs) {
    std::uniform_real_distribution<> dis_x(3*Lx/8, 5*Lx/8);
    std::uniform_real_distribution<> dis_y(3*Ly/8, 5*Ly/8);

    for (int i = 0; i < n_pairs; i++) {
        double x = dis_x(gen);
        double y = dis_y(gen);
        // Electrón
        AddParticle(rx_e, ry_e, vx_e, vy_e, vz_e, x, y,
                    Maxwellian(VTH_E), Maxwellian(VTH_E), Maxwellian(VTH_E));
        // Ion en la misma posición -> rho_inyectado = 0
        AddParticle(rx_i, ry_i, vx_i, vy_i, vz_i, x, y,
                    Maxwellian(VTH_I), Maxwellian(VTH_I), Maxwellian(VTH_I));
    }
}

    //  5. GUARDADO DE DATOS 
void SaveData(int step, 
              const Vector& rx_e, const Vector& ry_e, 
              const Vector& vx_e, const Vector& vy_e, const Vector& vz_e,
              const Vector& rx_i, const Vector& ry_i, 
              const Vector& vx_i, const Vector& vy_i, const Vector& vz_i,
              const Matrix& rho_e, const Matrix& rho_i,
              const Matrix& rho, const Matrix& phi, 
              const Matrix& Ex, const Matrix& Ey) 
{
    int Ne = rx_e.size();
    int Ni = rx_i.size();

    
    int stride_e = std::max(1, Ne / 20000);
    int stride_i = std::max(1, Ni / 20000);

    std::string fname_phase_e = "phase_e_" + std::to_string(step) + ".txt";
    std::ofstream file_pe(fname_phase_e);
    file_pe << "# X Y Vx Vy Vz\n";
    for(int i = 0; i < Ne; i += stride_e) {
        file_pe << rx_e[i] << " " << ry_e[i] << " " 
                << vx_e[i] << " " << vy_e[i] << " " << vz_e[i] << "\n";
    }
    file_pe.close();

    std::string fname_phase_i = "phase_i_" + std::to_string(step) + ".txt";
    std::ofstream file_pi(fname_phase_i);
    file_pi << "# X Y Vx Vy Vz\n";
    for(int i = 0; i < Ni; i += stride_i) {
        file_pi << rx_i[i] << " " << ry_i[i] << " " 
                << vx_i[i] << " " << vy_i[i] << " " << vz_i[i] << "\n";
    }
    file_pi.close();

   std::string fname_field = "fields_" + std::to_string(step) + ".txt";
    std::ofstream file_f(fname_field);
    
   
    file_f << "# X Y Rho Phi Ex Ey rho_e rho_i\n"; 
    
    for (int i = 0; i < Nx; i++) {
        for (int k = 0; k < Ny; k++) {
            double x_pos = double(i) * DX;
            double y_pos = double(k) * DY;
            
           
            file_f << x_pos << " " << y_pos << " " 
                   << rho[i][k] << " " << phi[i][k] << " " 
                   << Ex[i][k] << " " << Ey[i][k] << " "
                   << rho_e[i][k] << " " << rho_i[i][k] << "\n";
        }
    }
    file_f.close();

    
    std::string fname_profile = "profile_" + std::to_string(step) + ".txt";
    std::ofstream file_p(fname_profile);
    file_p << "# X ne ni rho_neto phi\n";
    for (int i = 0; i < Nx; i++) {
        double sne = 0, sni = 0, sphi = 0;
        for (int k = 0; k < Ny; k++) {
            sne  += rho_e[i][k];
            sni  += rho_i[i][k];
            sphi += phi[i][k];
        }
        sne  /= Ny;
        sni  /= Ny;
        sphi /= Ny;
        file_p << double(i)*DX << " " << sne << " " << sni << " "
               << (sni - sne) << " " << sphi << "\n";
    }
    file_p.close();

    std::cout << "Paso " << step << " guardado (Ne=" << Ne << ", Ni=" << Ni << ").\n";
}

// --- MAIN  ---
int main() {
    std::cout << "Iniciando simulacion PIC 2.5D - Plasma Sheath...\n";

    std::vector<double> rx(N), ry(N);
    std::vector<double> vx(N), vy(N), vz(N);

    std::vector<double> rx_ion(N), ry_ion(N);
    std::vector<double> vx_ion(N), vy_ion(N), vz_ion(N);

    Matrix rho_e(Nx, std::vector<double>(Ny, 0.0));
    Matrix rho_i(Nx, std::vector<double>(Ny, 0.0));
    Matrix rho(Nx, std::vector<double>(Ny, 0.0)); 
    Matrix phi(Nx, std::vector<double>(Ny, 0.0));
    Matrix Ex(Nx, std::vector<double>(Ny, 0.0));
    Matrix Ey(Nx, std::vector<double>(Ny, 0.0));

    const double q_e = -1.0;
    const double m_e = 1.0;
    const double q_i = 1.0;
    const double m_i = M_RATIO * m_e;

    std::uniform_real_distribution<> dis_posx(0.0, Lx);
    std::uniform_real_distribution<> dis_posy(0.0, Ly);

    std::ofstream energy_file("energy_data.txt");
    energy_file << "# Time KinEnergy_e KinEnergy_i FieldEnergy TotalEnergy Ne Ni\n";
    
    
    for (int i = 0; i < N; i++) {
        double x = dis_posx(gen);
        double y = dis_posy(gen);

        rx[i] = x;
        ry[i] = y;     
        vx[i] = Maxwellian(VTH_E); 
        vy[i] = Maxwellian(VTH_E);
        vz[i] = Maxwellian(VTH_E);

        rx_ion[i] = x;
        ry_ion[i] = y;
        vx_ion[i] = Maxwellian(VTH_I);
        vy_ion[i] = Maxwellian(VTH_I);
        vz_ion[i] = Maxwellian(VTH_I);
    }

    double n0 = double(N) / (double(Nx - 1) * double(Ny));

    for (int t = 0; t <= STEPS; t++) {
        // Algoritmo principal
        DepositSpecies(rx, ry, rho_e);
        DepositSpecies(rx_ion, ry_ion, rho_i);
        
        for (int i = 0; i < Nx; i++) {
            for (int k = 0; k < Ny; k++) {
                rho[i][k] = (rho_i[i][k] * q_i + rho_e[i][k] * q_e) / n0;
            }
        }
        
        SolvePoisson(rho, phi, Ex, Ey);
        
        int abs_e_L=0, abs_e_R=0, abs_i_L=0, abs_i_R=0;
        PushParticles(rx, ry, vx, vy, vz, Ex, Ey, B0, q_e, m_e, abs_e_L, abs_e_R); 
        PushParticles(rx_ion, ry_ion, vx_ion, vy_ion, vz_ion, Ex, Ey, B0, q_i, m_i, abs_i_L, abs_i_R);

        
        int n_inj = std::max(abs_e_L + abs_e_R, abs_i_L + abs_i_R);
        InjectPair(rx, ry, vx, vy, vz, rx_ion, ry_ion, vx_ion, vy_ion, vz_ion, n_inj);

        if (t % 500 == 0) {
            SaveData(t, rx, ry, vx, vy, vz, 
                        rx_ion, ry_ion, vx_ion, vy_ion, vz_ion, 
                        rho_e, rho_i, rho, phi, Ex, Ey);
            
            Diagnostics diag = ComputeDiagnostics(vx, vy, vz, vx_ion, vy_ion, vz_ion, 
                                                  Ex, Ey, rho, phi, m_e, m_i);
            
            energy_file << t * DT << " " 
                        << diag.kinetic_energy_e << " " 
                        << diag.kinetic_energy_i << " " 
                        << diag.field_energy << " " 
                        << diag.total_energy << " "
                        << diag.Ne_alive << " " << diag.Ni_alive << "\n";
        }
    }
    energy_file.close();
    
    std::cout << "Simulacion terminada. Presiona Enter para salir.\n";
    std::cin.get(); 
    return 0;
}
