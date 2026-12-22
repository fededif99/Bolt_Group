import numpy as np
import pandas as pd
from generate_pattern_v3 import generate_and_plot_pattern

def calculate_cg(x_coords, y_coords, D, P):
    """
    Calculate the center of gravity (CG) and the bolt stress area for the given bolt coordinates.

    Parameters:
    x_coords (np.ndarray): X coordinates of the bolts.
    y_coords (np.ndarray): Y coordinates of the bolts.
    D (float): Bolt nominal diameter.
    P (float): Thread pitch.

    Returns:
    tuple: (X_cg, Y_cg, A_s) - X and Y coordinates of the center of gravity and bolt stress area.
    """
    num_bolts = len(x_coords)
    
    # Calculate the bolt stress area (Tensile) ## CHECK WITH RICCARDO ##
    A_s = np.pi / 4 * (D - 0.93282 * P)**2
    
    if num_bolts > 0:
        X_cg = np.sum(x_coords * A_s) / (num_bolts * A_s)
        Y_cg = np.sum(y_coords * A_s) / (num_bolts * A_s)
    else:
        X_cg, Y_cg = 0, 0  # Default CG if no bolts
        
    return X_cg, Y_cg, A_s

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

def calculate_inertia(x_i, y_i, A_s):
    """
    Calculate the inertia for each bolt.

    Parameters:
    x_i (np.ndarray): X coordinates of bolts shifted to center of gravity.
    y_i (np.ndarray): Y coordinates of bolts shifted to center of gravity.
    A_s (float): Bolt stress area.

    Returns:
    tuple: (I_x, I_y) - Inertia about the X and Y axes 
    """
    I_x = A_s * y_i**2 
    I_y = A_s * x_i**2  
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
    B_mx = np.where(y_i != 0, I_y / y_i, 0)  
    B_my = np.where(x_i != 0, I_x / x_i, 0)  
    return B_mx, B_my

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
    R_z_uniform = F_z / num_bolts
    R_z_mx = M_x / B_mx
    R_z_my = M_y / B_my
    R_z = R_z_uniform + R_z_mx + R_z_my
    R_z = np.nan_to_num(R_z)  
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

if __name__ == "__main__":
    # Constants
    D = 16  # Bolt nominal diameter
    P = 2   # Thread pitch
    F_x = 10000
    F_y = 15000
    F_z = 0
    h = 150
    
    ## Generate bolt coordinates with a circular pattern ##
    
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

    # Calculate force components and moments
    M_x, M_y, R_x, R_y, R_z = calculate_forces_and_moments(F_x, F_y, F_z, h, len(x_0), B_mx, B_my)

    # Build the bolt table
    bolt_table = build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, R_x, R_y, R_z)

    print(bolt_table)