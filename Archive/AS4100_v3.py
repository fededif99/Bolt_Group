import numpy as np
import pandas as pd
from numba import njit

@njit
def area_calculations(D: float, P: float) -> tuple[float, float]:
    """
    Calculates minor and stress areas of a bolt based on nominal diameter and pitch.

    Parameters:
    - D (float): Nominal diameter of the bolt.
    - P (float): Thread pitch of the bolt.

    Returns:
    - tuple[float, float]: Minor diameter area (A_c) and stress area (As).
    """
    A_c = np.pi / 4 * (D - 1.226869 * P) ** 2
    As = np.pi / 4 * (D - 0.93282 * P) ** 2
    return A_c, As

@njit
def Bolt_in_Shear(A_c: float, D: float, f_uf: float, n_n: int, n_x: int, k_r: float, Vf_design: float) -> tuple[float, float]:
    """
    Calculates nominal shear capacity and safety factor for bolts in shear.

    Parameters:
    - A_c (float): Minor diameter area of bolt.
    - D (float): Nominal diameter of the bolt.
    - f_uf (float): Ultimate tensile strength of the bolt.
    - n_n (int): Number of shear planes with threads intercepting.
    - n_x (int): Number of shear planes with bolt shank intercepting.
    - k_r (float): Reduction factor based on bolt length.
    - Vf_design (float): Design shear force.

    Returns:
    - tuple[float, float]: Nominal shear capacity (Vf) and shear safety factor (n_shear).
    """
    A_0 = np.pi / 4 * D ** 2
    Vf = 0.62 * f_uf * k_r * (n_n * A_c + n_x * A_0)
    phi_shear = 0.8
    n_shear = phi_shear * Vf / Vf_design
    return Vf, n_shear

@njit
def Bolt_in_Tension(As: float, f_uf: float, Ntf_design: float) -> tuple[float, float]:
    """
    Calculates nominal tensile capacity and safety factor for bolts in tension.

    Parameters:
    - As (float): Stress area of the bolt.
    - f_uf (float): Ultimate tensile strength of the bolt.
    - Ntf_design (float): Design tensile force.

    Returns:
    - tuple[float, float]: Nominal tensile capacity (Ntf) and tension safety factor (n_tension).
    """
    Ntf = As * f_uf
    phi_tension = 0.8
    n_tension = phi_tension * Ntf / Ntf_design
    return Ntf, n_tension


def Bolt_Combined_Loads(Vf_design: float, Ntf_design: float, Vf: float, Ntf: float) -> str:
    """
    Checks combined shear and tension loads on the bolt.

    Parameters:
    - Vf_design (float): Design shear force.
    - Ntf_design (float): Design tensile force.
    - Vf (float): Nominal shear capacity.
    - Ntf (float): Nominal tensile capacity.

    Returns:
    - str: 'Pass' if combined load condition is met, 'Fail' otherwise.
    """
    condition = (Vf_design / (0.8 * Vf)) ** 2 + (Ntf_design / (0.8 * Ntf)) ** 2
    return np.where(condition <= 1, 'Pass', 'Fail')

# Test script if executed directly

if __name__ == "__main__":
    D = 16
    P = 2
    f_uf = 830
    n_n, n_x, k_r = 1, 0, 1
    Vf_design, Ntf_design = 15000, 10000
    

    A_c, As = area_calculations(D, P)
    Vf, n_shear = Bolt_in_Shear(A_c, D, f_uf, n_n, n_x, k_r, Vf_design)
    Ntf, n_tension = Bolt_in_Tension(As, f_uf, Ntf_design)
    combined_result = Bolt_Combined_Loads(Vf_design, Ntf_design, Vf, Ntf)

    print(f"Shear Safety Factor: {n_shear}")
    print(f"Tension Safety Factor: {n_tension}")
    print(f"Combined Load Check: {combined_result}")