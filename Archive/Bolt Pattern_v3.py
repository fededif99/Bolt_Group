import numpy as np
import pandas as pd
from generate_pattern import generate_and_plot_pattern

# Constants
D = 16  # Bolt nominal diameter
P = 2   # Thread pitch
F_x = 10000
F_y = 15000
F_z = 0
h = 150
As = np.pi / 4 * (D - 0.93282 * P)**2  # Bolt stress area (Tensile)

def calculate_cg(x_coords, y_coords, area):
    num_bolts = len(x_coords)
    X_cg = np.sum(x_coords * area) / (num_bolts * area)
    Y_cg = np.sum(y_coords * area) / (num_bolts * area)
    return X_cg, Y_cg

def shift_coordinates(x_coords, y_coords, X_cg, Y_cg):
    x_i = x_coords - X_cg
    y_i = y_coords - Y_cg
    return x_i, y_i

def calculate_inertia(x_i, y_i, area):
    I_x = y_i**2 * area
    I_y = x_i**2 * area
    return I_x, I_y

def calculate_bending_moment_resistances(I_x, I_y, x_i, y_i):
    B_mx = np.where(y_i != 0, I_y / y_i, 0)  # Avoid division by zero
    B_my = np.where(x_i != 0, I_x / x_i, 0)  # Avoid division by zero
    return B_mx, B_my

def calculate_forces(F_z, M_x, M_y, B_mx, B_my, num_bolts):
    R_z_uniform = F_z / num_bolts
    R_z_mx = M_x / B_mx
    R_z_my = M_y / B_my
    R_z = R_z_uniform + R_z_mx + R_z_my
    R_z = np.nan_to_num(R_z)  # Handle any NaNs caused by division by zero
    return R_z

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
    # Generate bolt coordinates for a circular pattern
    diameter = 400  # Example diameter of the bolt circle
    num_bolts = 4   # Number of bolts in the pattern
    offset_angle = 30  # Offset angle in degrees
    x_0, y_0 = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, plot=True)

    # Calculate center of gravity
    X_cg, Y_cg = calculate_cg(x_0, y_0, As)

    # Shift coordinates to CG
    x_i, y_i = shift_coordinates(x_0, y_0, X_cg, Y_cg)

    # Calculate inertia for each bolt
    I_x, I_y = calculate_inertia(x_i, y_i, As)

    # Calculate bending moment resistances
    B_mx, B_my = calculate_bending_moment_resistances(I_x, I_y, x_i, y_i)

    # Calculate moments due to applied forces
    M_x = F_y * h
    M_y = F_x * h

    # Calculate force components for each bolt
    R_x = F_x / len(x_0)
    R_y = F_y / len(x_0)

    # Calculate resulting R_z forces
    R_z = calculate_forces(F_z, M_x, M_y, B_mx, B_my, len(x_0))

    # Build the bolt table
    bolt_table = build_bolt_table(x_i, y_i, I_x, I_y, B_mx, B_my, R_x, R_y, R_z)

    print(bolt_table)
