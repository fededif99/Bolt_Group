import numpy as np
import pandas as pd
from Pattern_Generator_v2 import generate_and_plot_pattern
from AS4100_v2 import area_calculations, Bolt_in_Shear, Bolt_in_Tension, Bolt_Combined_Loads

def shift_coordinates(x_coords, y_coords, X_cg, Y_cg):
    """
    Shift bolt coordinates to the center of gravity.

    Parameters:
    x_coords (np.ndarray): Original X coordinates of the bolts.
    y_coords (np.ndarray): Original Y coordinates of the bolts.
    X_cg (float): X coordinate of the center of gravity.
    Y_cg (float): Y coordinate of the center of gravity.

    Returns:
    tuple: (x_i, y_i) - Shifted X and Y coordinates.
    """
    x_i = x_coords - X_cg
    y_i = y_coords - Y_cg
    return x_i, y_i

def calculate_inertia(x_i, y_i):
    """
    Calculate the inertia for each bolt.

    Parameters:
    x_i (np.ndarray): X coordinates of bolts shifted to center of gravity.
    y_i (np.ndarray): Y coordinates of bolts shifted to center of gravity.
    A_s (float): Bolt stress area.

    Returns:
    tuple: (I_x, I_y) - Inertia about the X and Y axes 
    """
    I_x = y_i**2 
    I_y = x_i**2  
    return I_x, I_y  

def calculate_bending_moment_resistances(I_x, I_y, x_i, y_i):
    """
    Calculate the bending moment resistances for each bolt.

    Parameters:
    I_x (np.ndarray): Inertia about the X axis.
    I_y (np.ndarray): Inertia about the Y axis.
    x_i (np.ndarray): X coordinates of bolts shifted to center of gravity.
    y_i (np.ndarray): Y coordinates of bolts shifted to center of gravity.

    Returns:
    tuple: (B_mx, B_my) - Bending moments about the X and Y axes.
    """
    B_mx = np.where(y_i != 0, I_y / x_i, np.nan)  
    B_my = np.where(x_i != 0, I_x / y_i, np.nan) 
    #B_mz = B_mx + B_my ## To fix. Getting 0 s, understand better ##
    return B_mx, B_my, #B_mz

def calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my):
    """
    Calculate the forces and moments acting on the bolts.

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

def build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, R_x, R_y, R_z):
    """
    Build a DataFrame summarizing the bolt properties and calculations.

    Parameters:
    x_i (np.ndarray): Shifted X coordinates of bolts.
    y_i (np.ndarray): Shifted Y coordinates of bolts.
    I_x (np.ndarray): Inertia about the X axis.
    I_y (np.ndarray): Inertia about the Y axis.
    B_mx (np.ndarray): Bending moment resistances about the X axis.
    B_my (np.ndarray): Bending moment resistances about the Y axis.
    R_x (np.ndarray): Reaction forces in the X direction.
    R_y (np.ndarray): Reaction forces in the Y direction.
    R_z (np.ndarray): Reaction forces in the Z direction.

    Returns:
    pd.DataFrame: DataFrame containing the bolt properties.
    """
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

def AS4100_check(D, P, R_x, R_y, R_z, bolt_table, f_uf, n_n, n_x, k_r):
    A_c, As = area_calculations(D, P)
    Vf_design = np.sqrt(R_x**2 + R_y**2)
    Ntf_design = R_z 
    
    results = [] 
    for index, row in bolt_table.iterrows():
        Vf, n_shear = Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design) 
        Ntf, n_tension = Bolt_in_Tension(As, f_uf, Ntf_design)
        combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)
        
        results.append({
            'Bolt':index,
            'Vf' : Vf,
            'n_shear' : n_shear,
            'Ntf' : Ntf,
            'n_tension' : n_tension,
            'combined_result' : combined_result
        })
            
                  
    return pd.DataFrame(results)

def exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r):
    """
    Execute the main calculations.
    """
    # Shift coordinates to CG
    x_i, y_i = shift_coordinates(x_coords, y_coords, X_cg, Y_cg)

    # Calculate inertia for each bolt 
    I_x, I_y = calculate_inertia(x_i, y_i)

    # Calculate bending moment resistances
    B_mx, B_my = calculate_bending_moment_resistances(I_x, I_y, x_i, y_i)

    # Calculate force components and moments
    M_x, M_y, R_x, R_y, R_z = calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my)

    # Build the bolt table
    bolt_table = build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, R_x, R_y, R_z)
    
    bolt_check_results = AS4100_check(D, P, R_x, R_y, R_z, bolt_table, f_uf, n_n, n_x, k_r)
    
    bolt_table = bolt_table.join(bolt_check_results.set_index('Bolt'), on='Bolt')
    
    return bolt_table


    
    
if __name__ == "__main__":
    # Constants
    D = 16  # Bolt nominal diameter
    P = 2 # Thread Pitch
    F_x = 10000
    F_y = 15000
    F_z = 10000
    h = 150
    # Shear parameters
    n_n = 1  # Number of shear planes with threads intercepting
    n_x = 0  # Number of shear planes with bolt shank intercepting
    k_r = 1  # Reduction Factor = 1 if weld length < 300, = 1.075 - (l/4000) if weld length is between 300 and 1300, = 0.75 if weld length > 1300
   
    f_uf = 830
   
   
    ## Generate bolt coordinates with a circular pattern ##
    
    diameter = 400  # Example diameter of the bolt circle
    num_bolts = 5   # Number of bolts in the pattern
    offset_angle = 0  # Offset angle in degrees
    x_coords, y_coords, X_cg, Y_cg, num_bolts = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, D, plot=False)
    
    ## Generate bolt coordinates with a rectangular pattern ##
    
    # num_bolts_x = 2
    # num_bolts_y = 2
    # pitch_x = 200
    # pitch_y = 200
    # x_coords, y_coords, X_cg, Y_cg, num_bolts = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, D, plot=True)
    
    ## Generate bolt coordinates with custom pattern ##
    
    # custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]]) 
    # x_coords, y_coords, X_cg, Y_cg, num_bolts = generate_and_plot_pattern('custom', custom_coordinates, D, plot=True)
    
    bolt_table = exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r)
   
    print(bolt_table)  