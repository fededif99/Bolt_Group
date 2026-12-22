import numpy as np
import pandas as pd
from Pattern_Generator_v5 import generate_and_plot_pattern, shift_coordinates
from AS4100_v3 import area_calculations, Bolt_in_Shear, Bolt_in_Tension, Bolt_Combined_Loads

def calculate_inertia(x_i: np.ndarray, y_i: np.ndarray) -> tuple[float, float]:
    """
    Calculate the inertia of the bolt pattern around the X and Y axes.

    Parameters:
    - x_i (np.ndarray): X coordinates of bolts centered on CG.
    - y_i (np.ndarray): Y coordinates of bolts centered on CG.

    Returns:
    - tuple[float, float]: Inertia values about the X and Y axes.
    """
    I_x, I_y = np.sum(y_i ** 2), np.sum(x_i ** 2)
    return I_x, I_y

def calculate_bending_moment_resistances(I_x: float, I_y: float, x_i: np.ndarray, y_i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate bending moment resistances for each bolt.

    Parameters:
    - I_x (float): Moment of inertia about the X axis.
    - I_y (float): Moment of inertia about the Y axis.
    - x_i (np.ndarray): X coordinates of bolts centered on CG.
    - y_i (np.ndarray): Y coordinates of bolts centered on CG.

    Returns:
    - tuple[np.ndarray, np.ndarray]: Bending moments (B_mx, B_my) about X and Y axes.
    """
    B_mx = np.divide(I_y, x_i, where=x_i!=0, out=np.full_like(x_i, np.nan))
    B_my = np.divide(I_x, y_i, where=y_i!=0, out=np.full_like(y_i, np.nan))
    return B_mx, B_my

def calculate_forces_and_moments(F_x: float, F_y: float, F_z: float, h: float, num_bolts: int, B_mx: np.ndarray, B_my: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """
    Calculate forces and moments acting on each bolt.

    Parameters:
    - F_x (float): Force in the X direction.
    - F_y (float): Force in the Y direction.
    - F_z (float): Force in the Z direction.
    - h (float): Distance from load point to bolts.
    - num_bolts (int): Total number of bolts.
    - B_mx (np.ndarray): Bending moment resistances about the X axis.
    - B_my (np.ndarray): Bending moment resistances about the Y axis.

    Returns:
    - tuple[float, float, float, float, np.ndarray]: Moments M_x, M_y and reactions R_x, R_y, R_z.
    """
    M_x, M_y = F_y * h, F_x * h
    R_x, R_y = F_x / num_bolts, F_y / num_bolts
    R_z = (F_z / num_bolts) + (M_x / B_mx) + (M_y / B_my)
    return M_x, M_y, R_x, R_y, R_z

def AS4100_check(D: float, P: float, R_x: float, R_y: float, R_z: np.ndarray, f_uf: float, n_n: int, n_x: int, k_r: float) -> tuple[float, float, float, float, np.ndarray]:
    """
    Run shear, tension, and combined checks according to AS4100.

    Returns shear and tension safety factors, and combined load check.
    """
    A_c, As = area_calculations(D, P)
    Vf_design = np.sqrt(R_x**2 + R_y**2)
    Ntf_design = R_z

    Vf, n_shear = Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design)
    Ntf, n_tension = Bolt_in_Tension(As, f_uf, Ntf_design)
    combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)

    return Vf, n_shear, Ntf, n_tension, combined_result

def build_bolt_table(x_i, y_i, B_mx, B_my, R_x, R_y, R_z, Vf_design, n_shear, Ntf_design, n_tension, combined_result) -> pd.DataFrame:
    """
    Build a DataFrame summarizing bolt properties.

    Parameters:
    - x_i (np.ndarray): X coordinates centered at CG.
    - y_i (np.ndarray): Y coordinates centered at CG.
    - B_mx (np.ndarray): Bending moment resistances about the X axis.
    - B_my (np.ndarray): Bending moment resistances about the Y axis.
    - R_x, R_y, R_z (np.ndarray): Reactions in X, Y, Z directions.
    - Vf (float): Shear capacity.
    - n_shear (float): Shear safety factor.
    - Ntf (float): Tensile capacity.
    - n_tension (float): Tension safety factor.
    - combined_result (str): Combined load check result.

    Returns:
    - pd.DataFrame: DataFrame with bolt calculation results.
    """
    return pd.DataFrame({
        'x_i': x_i, 'y_i': y_i, 'B_mx': B_mx, 'B_my': B_my, 'R_x': R_x, 'R_y': R_y, 'R_z': R_z, 
        'Vf_design': Vf_design, 'n_shear': n_shear, 'Ntf': Ntf_design, 'n_tension': n_tension, 'combined_result': combined_result
    }, index=pd.Index(range(1, len(x_i) + 1), name='Bolt'))

def execute_analysis(x_coords: np.ndarray, y_coords: np.ndarray, X_cg: float, Y_cg: float, F_x: float, F_y: float, F_z: float, h: float, num_bolts: int, D: float, P: float, f_uf: float, n_n: int, n_x: int, k_r: float,x_na: float = None, y_na: float = None) -> pd.DataFrame:
    """
    Runs the full analysis on the bolt pattern and returns a table of results.

    Parameters:
    - x_coords, y_coords (np.ndarray): Original X and Y coordinates of the bolts.
    - X_cg, Y_cg (float): X and Y coordinates of the center of gravity.
    - F_x, F_y, F_z (float): Forces in X, Y, and Z directions.
    - h (float): Distance from load point to bolts.
    - num_bolts (int): Total number of bolts.
    - D, P (float): Bolt nominal diameter and pitch.
    - f_uf (float): Bolt ultimate tensile strength.
    - n_n, n_x (int): Shear planes with threads intercepting and bolt shank intercepting.
    - k_r (float): Reduction factor based on bolt length.

    Returns:
    - pd.DataFrame: DataFrame with bolt calculation results.
    """
    x_i, y_i = shift_coordinates(x_coords, y_coords, X_cg, Y_cg, x_na, y_na)
    I_x, I_y = calculate_inertia(x_i, y_i)
    B_mx, B_my = calculate_bending_moment_resistances(I_x, I_y, x_i, y_i)
    M_x, M_y, R_x, R_y, R_z = calculate_forces_and_moments(F_x, F_y, F_z, h, num_bolts, B_mx, B_my)

    Vf, n_shear, Ntf, n_tension, combined_result = AS4100_check(D, P, R_x, R_y, R_z, f_uf, n_n, n_x, k_r)
    return build_bolt_table(x_i, y_i, B_mx, B_my, R_x, R_y, R_z, Vf, n_shear, Ntf, n_tension, combined_result)

# Main test script
if __name__ == "__main__":
    D = 16
    P = 2
    x_na , y_na = 50, 200
    F_x, F_y, F_z = 10000, 15000, 10000
    h = 150
    n_n, n_x, k_r = 1, 0, 1
    f_uf = 830
    
    # diameter = 2000
    # num_bolts = 10
    # offset_angle = 0
    # x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, x_na, y_na, plot=False)
    
    num_bolts_x, num_bolts_y, pitch_x, pitch_y = 2, 2, 100, 200
    x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern(
        'rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, x_na=x_na, y_na=y_na, plot=True
    )
 
    bolt_table = execute_analysis(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r)
    print(bolt_table)
