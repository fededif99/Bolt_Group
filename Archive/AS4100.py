import numpy as np
import pandas as pd

capacity_factor_table = pd.DataFrame({
    'Design Capacity for' : ["Bolt in Shear", "Bolt in Tension", "Bolt Subject to Combined Shear and tension", "Ply in Bearing", "Bolt Group"],
    'Capacity Factor' : [0.8, 0.8, 0.8, 0.9, 0.8]
})
# Bolt parameters #
D = 16  # Bolt nominal diameter
P = 2  # Thread pitch
f_uf = 830  # Minimum Tensile Strength of the bolt [N/mm²]
# Shear paramenters #
n_n = 1  # Number of shear planes with threads intercepting
n_x = 0  # Number of shear planes with bolt shank intercepting
k_r = 1  # Reduction Factor = 1 if weld lenght < 300, = 1.075-(l/4000) if weld lenght is between 300 and 1300, = 0.75 if weld lenght > 1300
# Loads to verify # 
Vf_design = 15000  # [N] Shear force to verify
Ntf_design = 110000  # [N] Tension force to verify

def Bolt_in_Shear(D, P, f_uf, n_n, n_x, k_r, Vf_design):
    A_c = np.pi/4 * (D - 1.226869 * P)**2  # Minor diameter of bolt as per AS 1275
    A_0 = D  # Nominal plain shank area of bolt
    Vf = 0.62 * f_uf * k_r * (n_n * A_c + n_x * A_0)  # Nominal shear capacity
    phi_shear = capacity_factor_table['Capacity Factor'].values[0]  # Capacity Factor
    n_shear = phi_shear * Vf / Vf_design  # Safety Factor
    return Vf, n_shear

def Bolt_in_Tension(D, P, f_uf, Ntf_design):
    As = np.pi/4 * (D - 0.93282 * P)**2  # Stress area of bolt as per AS 1275
    Ntf = As * f_uf
    phi_tension = capacity_factor_table['Capacity Factor'].values[1]  # Capacity Factor
    n_tension = phi_tension * Ntf / Ntf_design  # Safety Factor
    return Ntf, n_tension

def Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf):
    condition = (Vf_design / (capacity_factor_table['Capacity Factor'].values[2] * Vf))**2 + (Ntf_design / (capacity_factor_table['Capacity Factor'].values[2] * Ntf))**2
    if condition <= 1:
        return 'Pass'
    else:
        return 'Fail'

# Calling functions and storing results
Vf, n_shear = Bolt_in_Shear(D, P, f_uf, n_n, n_x, k_r, Vf_design)
Ntf, n_tension = Bolt_in_Tension(D, P, f_uf, Ntf_design)

# Combined load check
combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)

#print(capacity_factor_table)
print(f"Shear Safety Factor: {n_shear}")
print(f"Tension Safety Factor: {n_tension}")
print(f"Combined Load Check: {combined_result}")
