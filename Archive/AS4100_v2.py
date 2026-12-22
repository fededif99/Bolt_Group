import numpy as np
import pandas as pd

def area_calculations(D, P):
    A_c = np.pi / 4 * (D - 1.226869 * P)**2  # Minor diameter of bolt as per AS 1275
    As = np.pi / 4 * (D - 0.93282 * P)**2  # Stress area of bolt as per AS 1275
    return A_c, As

def Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design):
    A_0 = np.pi / 4 * D**2  # Nominal plain shank area of bolt
    Vf = 0.62 * f_uf * k_r * (n_n * A_c + n_x * A_0)  # Nominal shear capacity
    phi_shear = 0.8  # Capacity Factor
    n_shear = phi_shear * Vf / Vf_design  # Safety Factor
    return Vf, n_shear

def Bolt_in_Tension(As, f_uf, Ntf_design):
    Ntf = As * f_uf
    phi_tension = 0.8 # Capacity Factor
    n_tension = phi_tension * Ntf / Ntf_design  # Safety Factor
    return Ntf, n_tension

def Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf):
    condition = (Vf_design / (0.8 * Vf))**2 + \
                (Ntf_design / (0.8 * Ntf))**2
    return np.where(condition <= 1, 'Pass', 'Fail')

if __name__ == "__main__":
    # Bolt parameters
    D = 2000  # Bolt nominal diameter
    P = 2  # Thread pitch
    f_uf = 830  # Minimum Tensile Strength of the bolt [N/mm²]
    
    # Shear parameters
    n_n = 1  # Number of shear planes with threads intercepting
    n_x = 0  # Number of shear planes with bolt shank intercepting
    k_r = 1  # Reduction Factor = 1 if bolt length < 300, = 1.075 - (l/4000) if bolt length is between 300 and 1300, = 0.75 if bolt length > 1300
    
    # Loads to verify
    Vf_design = 15000  # [N] Shear force to verify
    Ntf_design = 10000  # [N] Tension force to verify

    # Calling functions and storing results
    A_c, As = area_calculations(D, P)
    Vf, n_shear = Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design)
    Ntf, n_tension = Bolt_in_Tension(As, f_uf, Ntf_design)

    # Combined load check
    combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)

    # Print results
    print(f"Shear Safety Factor: {n_shear}")
    print(f"Tension Safety Factor: {n_tension}")
    print(f"Combined Load Check: {combined_result}")
    print(f'A_c: {A_c}')
    print(f'As: {As}')
