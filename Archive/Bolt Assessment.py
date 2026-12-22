import numpy as np
import pandas as pd
from generate_pattern_v3 import generate_and_plot_pattern

# Capacity factor table
capacity_factor_table = pd.DataFrame({
    'Design Capacity for': [
        "Bolt in Shear", 
        "Bolt in Tension", 
        "Bolt Subject to Combined Shear and Tension", 
        "Ply in Bearing", 
        "Bolt Group"
    ],
    'Capacity Factor': [0.8, 0.8, 0.8, 0.9, 0.8]
})

def area_calculations(D, P):
    A_c = np.pi / 4 * (D - 1.226869 * P)**2  # Minor diameter of bolt as per AS 1275
    As = np.pi / 4 * (D - 0.93282 * P)**2  # Stress area of bolt as per AS 1275
    return A_c, As

def Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design):
    A_0 = np.pi / 4 * D**2  # Nominal plain shank area of bolt
    Vf = 0.62 * f_uf * k_r * (n_n * A_c + n_x * A_0)  # Nominal shear capacity
    phi_shear = capacity_factor_table['Capacity Factor'].values[0]  # Capacity Factor
    n_shear = phi_shear * Vf / Vf_design  # Safety Factor
    return Vf, n_shear

def Bolt_in_Tension(As, f_uf, Ntf_design):
    Ntf = As * f_uf
    phi_tension = capacity_factor_table['Capacity Factor'].values[1]  # Capacity Factor
    n_tension = phi_tension * Ntf / Ntf_design  # Safety Factor
    return Ntf, n_tension

def Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf):
    condition = (Vf_design / (capacity_factor_table['Capacity Factor'].values[2] * Vf))**2 + \
                (Ntf_design / (capacity_factor_table['Capacity Factor'].values[2] * Ntf))**2
    return 'Pass' if condition <= 1 else 'Fail'

def calculate_cg(x_coords, y_coords, D, P):
    num_bolts = len(x_coords)
    A_s = np.pi / 4 * (D - 0.93282 * P)**2
    if num_bolts > 0:
        X_cg = np.sum(x_coords * A_s) / (num_bolts * A_s)
        Y_cg = np.sum(y_coords * A_s) / (num_bolts * A_s)
    else:
        X_cg, Y_cg = 0, 0  # Default CG if no bolts
    return X_cg, Y_cg, A_s

def shift_coordinates(x_coords, y_coords, X_cg, Y_cg):
    x_i = x_coords - X_cg
    y_i = y_coords - Y_cg
    return x_i, y_i

def calculate_inertia(x_i, y_i, A_s):
    I_x = A_s * y_i**2 
    I_y = A_s * x_i**2  
    return I_x, I_y  

def calculate_bending_moment_resistances(I_x, I_y, x_i, y_i):
    B_mx = np.where(y_i != 0, I_y / y_i, 0)  
    B_my = np.where(x_i != 0, I_x / x_i, 0)  
    return B_mx, B_my

def calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my):
    M_x = F_y * h
    M_y = F_x * h
    R_x = F_x / num_bolts
    R_y = F_y / num_bolts
    R_z_uniform = F_z / num_bolts
    R_z_mx = M_x / B_mx
    R_z_my = M_y / B_my
    R_z = R_z_uniform + R_z_mx + R_z_my
    R_z = np.nan_to_num(R_z)  
    return M_x, M_y, R_x, R_y, R_z

def build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, R_x, R_y, R_z):
    bolt_table = pd.DataFrame({
        'x_i': x_i,
        'y_i': y_i,
        'I_x': I_x,
        'I_y': I_y,
        'B_mx': B_mx,
        'B_my': B_my,
        'R_x': R_x,
        'R_y': R_y,
        'R_z': R_z,
    }, index=pd.Index(range(1, len(x_i) + 1), name='Bolt'))
    return bolt_table

if __name__ == "__main__":
    # Constants
    D = 16  # Bolt nominal diameter
    P = 2   # Thread pitch
    F_x = 10000
    F_y = 15000
    F_z = 0
    h = 150
    
    ## Generate bolt coordinates with a circular pattern ##
    # Uncomment and modify the following lines for different patterns
    # diameter = 400  # Example diameter of the bolt circle
    # num_bolts = 48   # Number of bolts in the pattern
    # offset_angle = 0  # Offset angle in degrees
    # x_0, y_0 = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, plot=True)
    
    ## Generate bolt coordinates with a rectangular pattern ##
    # num_bolts_x = 2
    # num_bolts_y = 2
    # pitch_x = 200
    # pitch_y = 200
    # x_0, y_0 = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, plot=False)
    
    ## Generate bolt coordinates with custom pattern ##
    custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]])  
    x_0, y_0 = generate_and_plot_pattern('custom', custom_coordinates, plot=True)
    
    # Calculate center of gravity and bolt stress area
    X_cg, Y_cg, A_s = calculate_cg(x_0, y_0, D, P)

    # Shift coordinates to CG
    x_i, y_i = shift_coordinates(x_0, y_0, X_cg, Y_cg)

    # Calculate inertia for each bolt 
    I_x, I_y = calculate_inertia(x_i, y_i, A_s)

    # Calculate bending moment resistances
    B_mx, B_my = calculate_bending_moment_resistances(I_x, I_y, x_i, y_i)

    # Calculate safety factors for each bolt
    n_shear_list = []
    n_tension_list = []

    # Loads to verify
    Vf_design = 15000  # [N] Shear force to verify
    Ntf_design = 10000  # [N] Tension force to verify
    
    for i in range(len(x_0)):
        A_c, As = area_calculations(D, P)
        Vf, n_shear = Bolt_in_Shear(A_c, D, 830, 1, 0, 1, Vf_design)  # Use f_uf = 830 for each bolt
        Ntf, n_tension = Bolt_in_Tension(As, 830, Ntf_design)  # Use f_uf = 830 for each bolt
        n_shear_list.append(n_shear)
        n_tension_list.append(n_tension)

    # Combined load check
    combined_results = []
    for n_shear, n_tension in zip(n_shear_list, n_tension_list):
        combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)
        combined_results.append(combined_result)

    # Build the bolt table
    bolt_table = build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, np.array(n_shear_list), np.array(n_tension_list), np.array(combined_results))

    print(bolt_table)
