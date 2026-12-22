import numpy as np
import pandas as pd
from Pattern_Generator_v3 import generate_and_plot_pattern
from AS4100_v2 import area_calculations, Bolt_in_Shear, Bolt_in_Tension, Bolt_Combined_Loads

def calculate_inertia(x_i, y_i):
    """
    Calculate the inertia of the bolt pattern.

    Parameters:
    x_i (np.ndarray): X coordinates of bolts shifted to center of gravity.
    y_i (np.ndarray): Y coordinates of bolts shifted to center of gravity.
    A_s (float): Bolt stress area.

    Returns:
    tuple: (I_x, I_y) - Inertia about the X and Y axes 
    """
    I_x = np.sum(y_i ** 2)
    I_y = np.sum(x_i ** 2)
    return I_x, I_y

def calculate_bending_moment_resistances(I_x, I_y, x_i, y_i):
    """
    Calculate the bending moment resistances for each bolt.

    Parameters:
    I_x (np.ndarray): Moment of inertia about the X axis.
    I_y (np.ndarray): Moment of inertia about the Y axis.
    x_i (np.ndarray): X coordinates of bolts shifted to center of gravity.
    y_i (np.ndarray): Y coordinates of bolts shifted to center of gravity.

    Returns:
    tuple: (B_mx, B_my) - Bending moments of resistance about the X and Y axes.
    """
    B_mx = np.where(y_i != 0, I_y / x_i, np.nan)
    B_my = np.where(x_i != 0, I_x / y_i, np.nan)
    return B_mx, B_my

def calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my):
    """
    Calculate the forces and moments acting on each bolts.

    Parameters:
    F_x (float): Force in the X direction.
    F_y (float): Force in the Y direction.
    F_z (float): Force in the Z direction.
    h (float): Distance from the point of application to the bolts.
    num_bolts (int): Number of bolts.
    B_mx (np.ndarray): Bending moment resistances about the X axis.
    B_my (np.ndarray): Bending moment resistances about the Y axis.

    Returns:
    tuple: (M_x, M_y, R_x, R_y, R_z) - Moments and reactions in X, Y, and Z directions.
    """
    M_x = F_y * h
    M_y = F_x * h
    R_x = F_x / num_bolts
    R_y = F_y / num_bolts
    R_z = (F_z / num_bolts) + (M_x / B_mx) + (M_y / B_my)
    return M_x, M_y, R_x, R_y, R_z

def AS4100_check(D, P, R_x, R_y, R_z, f_uf, n_n, n_x, k_r):
    A_c, As = area_calculations(D, P)
    Vf_design = np.sqrt(R_x**2 + R_y**2)
    Ntf_design = R_z

    Vf, n_shear = Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design)
    Ntf, n_tension = Bolt_in_Tension(As, f_uf, Ntf_design)
    combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)

    return Vf, n_shear, Ntf, n_tension, combined_result

def build_bolt_table(x_i, y_i, B_mx, B_my, R_x, R_y, R_z, Vf, n_shear, Ntf, n_tension, combined_result):
    """
    Build a Pandads DataFrame summarizing the bolt properties and calculations.
    """
    bolt_table = pd.DataFrame({
        'x_i': x_i,
        'y_i': y_i,
        'B_mx': B_mx,
        'B_my': B_my,
        'R_x': R_x,
        'R_y': R_y,
        'R_z': R_z,
        'Vf': Vf,
        'n_shear': n_shear,
        'Ntf': Ntf,
        'n_tension': n_tension,
        'combined_result': combined_result
    }, index=pd.Index(range(1, len(x_i) + 1), name='Bolt'))
    return bolt_table

def exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r):
    """
    Ecexutes all the functions needed to perform the calculaitons and return the summary table
    """
    I_x, I_y = calculate_inertia(x_i, y_i)
    B_mx, B_my = calculate_bending_moment_resistances(I_x, I_y, x_i, y_i)
    M_x, M_y, R_x, R_y, R_z = calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my)

    Vf, n_shear, Ntf, n_tension, combined_result = AS4100_check(D, P, R_x, R_y, R_z, f_uf, n_n, n_x, k_r)
    bolt_table = build_bolt_table(x_i, y_i, B_mx, B_my, R_x, R_y, R_z, Vf, n_shear, Ntf, n_tension, combined_result)

    return bolt_table

if __name__ == "__main__":
    D = 16
    P = 2
    F_x = 10000
    F_y = 15000
    F_z = 10000
    h = 150
    n_n = 1
    n_x = 0
    k_r = 1
    f_uf = 830

## Circular Pattern ##
    # diameter = 2000
    # num_bolts = 10
    # offset_angle = 0.00000001
    # _coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, D, plot=False)

## Rectangular Pattern ##
    num_bolts_x = 2
    num_bolts_y = 2
    pitch_x = 100
    pitch_y = 200
    x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, D, plot=False)
    
## Custom Pattern ##
    # custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]])  # Custom coordinates
    # _coords, y_coords, X_cg, Y_cg, x_i, y_i,num_bolts = generate_and_plot_pattern('custom', custom_coordinates, D, plot=False2)

    bolt_table = exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r)
    # print(bolt_table['B_my'])
    # print(bolt_table['I_x'])
    # print(bolt_table['I_y'])
    # print(bolt_table.loc[1])
    print(bolt_table)
    
