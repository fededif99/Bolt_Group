import numpy as np
import matplotlib.pyplot as plt
from numba import njit

@njit
def generate_circular_pattern(diameter: float, num_bolts: int, offset_angle: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate coordinates for a circular bolt pattern with an optional offset angle.

    Parameters:
    - diameter (float): Diameter of the circular pattern.
    - num_bolts (int): Number of bolts around the circle.
    - offset_angle (float): Offset angle in degrees (default is 0).

    Returns:
    - tuple[np.ndarray, np.ndarray]: Arrays of x and y coordinates of the bolts.
    """
    radius = diameter / 2
    angles = np.linspace(0, 2 * np.pi, num_bolts, endpoint=False) + np.radians(offset_angle)
    x_coords = radius * np.cos(angles)
    y_coords = radius * np.sin(angles)
    return x_coords, y_coords


def generate_rectangular_pattern(num_bolts_x: int, num_bolts_y: int, pitch_x: float, pitch_y: float) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Generate coordinates for a rectangular bolt pattern.

    Parameters:
    - num_bolts_x (int): Bolts along the x direction.
    - num_bolts_y (int): Bolts along the y direction.
    - pitch_x (float): Spacing between bolts in the x direction.
    - pitch_y (float): Spacing between bolts in the y direction.

    Returns:
    - tuple[np.ndarray, np.ndarray, int]: Arrays of x and y coordinates, and number of bolts.
    """
    x_coords = np.linspace(0, (num_bolts_x - 1) * pitch_x, num_bolts_x)
    y_coords = np.linspace(0, (num_bolts_y - 1) * pitch_y, num_bolts_y)
    x_coords, y_coords = np.meshgrid(x_coords, y_coords)
    return x_coords.flatten(), y_coords.flatten(), num_bolts_x * num_bolts_y

def generate_custom_pattern(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Generate coordinates for a custom bolt pattern.

    Parameters:
    - coordinates (np.ndarray): Array of shape (N, 2) for N bolts.

    Returns:
    - tuple[np.ndarray, np.ndarray, int]: x and y coordinates of the bolts and number of bolts.
    """
    return coordinates[:, 0], coordinates[:, 1], len(coordinates)

@njit
def calculate_cg(x_coords: np.ndarray, y_coords: np.ndarray, num_bolts: int) -> tuple[float, float]:
    """
    Calculate the center of gravity (CG) of the bolt pattern.

    Parameters:
    - x_coords (np.ndarray): X coordinates of the bolts.
    - y_coords (np.ndarray): Y coordinates of the bolts.
    - num_bolts (int): Number of bolts in the pattern.

    Returns:
    - tuple[float, float]: X and Y coordinates of the center of gravity.
    """
    X_cg = np.mean(x_coords)
    Y_cg = np.mean(y_coords)
    return X_cg, Y_cg 

@njit
def shift_coordinates(x_coords: np.ndarray, y_coords: np.ndarray, X_cg: float, Y_cg: float, x_na: float, y_na: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Shift coordinates of each bolt relative to the center of gravity.

    Parameters:
    - x_coords (np.ndarray): X coordinates of the bolts.
    - y_coords (np.ndarray): Y coordinates of the bolts.
    - x_na (np.ndarray): X coordinates of neutral axis.
    - y_na (np.ndarray): Y coordinates of the neutral axis.
    - X_cg (float): X coordinate of the CG.
    - Y_cg (float): Y coordinate of the CG.

    Returns:
    - tuple[np.ndarray, np.ndarray]: X and Y coordinates shifted to the CG.
    """
    if x_na is not None and y_na is not None:
        return x_coords - x_na, y_coords - y_na
    else:
        return x_coords - X_cg, y_coords - Y_cg

def plot_bolt_pattern(x_coords: np.ndarray, y_coords: np.ndarray, X_cg: float, Y_cg: float, x_na: float, y_na: float, num_bolts: int, title: str):
    """
    Plot the bolt pattern, mark the CG, and label bolts.

    Parameters:
    - x_coords (np.ndarray): X coordinates of the bolts.
    - y_coords (np.ndarray): Y coordinates of the bolts.
    - X_cg (float): X coordinate of the center of gravity.
    - Y_cg (float): Y coordinate of the center of gravity.
    - num_bolts (int): Number of bolts in the pattern.
    - title (str): Title of the plot.
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(x_coords, y_coords, marker='o', color='blue', label='Bolts')
    
    for i in range(num_bolts):
        plt.annotate(f'{i + 1}', (x_coords[i], y_coords[i]), textcoords="offset points", xytext=(0, 5), ha='center', fontsize=9, color='red')
   
    plt.scatter(X_cg, Y_cg, color='magenta', s=100, marker='x', label='CG')
    plt.annotate('CG', (X_cg, Y_cg), textcoords="offset points", xytext=(15, -15), ha='center', fontsize=12, color='magenta')
        
    if x_na is None and y_na is None:
        plt.axhline(Y_cg, color='black', linewidth=1, linestyle='dashed')
        plt.axvline(X_cg, color='black', linewidth=1, linestyle='dashed')
    else:
        plt.scatter(X_cg, Y_cg, color='magenta', s=100, marker='x', label='CG')
        plt.annotate('CG', (X_cg, Y_cg), textcoords="offset points", xytext=(15, -15), ha='center', fontsize=12, color='magenta')
        plt.scatter(x_na, y_na, color='magenta', s=100, marker='x', label='NA')
        plt.annotate('NA', (x_na, y_na), textcoords="offset points", xytext=(15, -15), ha='center', fontsize=12, color='magenta')
        plt.axhline(y_na, color='black', linewidth=1, linestyle='dashed')
        plt.axvline(x_na, color='black', linewidth=1, linestyle='dashed')   
        
    plt.title(title)
    plt.xlabel('X Coordinates (mm)')
    plt.ylabel('Y Coordinates (mm)')
    plt.grid()
    plt.axis('equal')
    plt.show()

def generate_and_plot_pattern(pattern_type: str, *args, x_na: float = None, y_na: float = None, plot: bool = False) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, int]:
    """
    Generate and optionally plot bolt patterns based on specified type.

    Parameters:
    - pattern_type (str): Type of pattern ('circular', 'rectangular', or 'custom').
    - *args: Arguments specific to each pattern type:
      - 'circular': (diameter, num_bolts, offset_angle)
      - 'rectangular': (num_bolts_x, num_bolts_y, pitch_x, pitch_y)
      - 'custom': (coordinates)
    - x_na (float, optional): X coordinate of neutral axis.
    - y_na (float, optional): Y coordinate of neutral axis.  
    - plot (bool): If True, plot the generated pattern.

    Returns:
    - tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, int]: x, y coordinates, CG, shifted coordinates, and bolt count.
    """
    if pattern_type == 'circular':
        diameter, num_bolts, offset_angle = args  
        x_coords, y_coords = generate_circular_pattern(diameter, num_bolts, offset_angle)
        title = 'Circular Bolt Pattern'
        
    elif pattern_type == 'rectangular':
        num_bolts_x, num_bolts_y, pitch_x, pitch_y = args  
        x_coords, y_coords, num_bolts = generate_rectangular_pattern(num_bolts_x, num_bolts_y, pitch_x, pitch_y)
        title = 'Rectangular Bolt Pattern'
        
    elif pattern_type == 'custom':
        coordinates, = args  
        x_coords, y_coords, num_bolts = generate_custom_pattern(coordinates)
        title = 'Custom Bolt Pattern'
    
    else:
        raise ValueError("Invalid pattern type. Use 'circular', 'rectangular', or 'custom'.")
    
    X_cg, Y_cg = calculate_cg(x_coords, y_coords, num_bolts)
    x_i, y_i = shift_coordinates(x_coords, y_coords, X_cg, Y_cg, x_na, y_na)
    
    if plot:
        plot_bolt_pattern(x_coords, y_coords, X_cg, Y_cg, x_na, y_na, num_bolts, title)
    
    return x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts

if __name__ == "__main__":
    # Define neutral axis coordinates (optional)
    x_na, y_na = 50, 200
    # x_na, y_na = None, None

# # Example usage for a circular pattern
    # print("\nGenerating Circular Pattern:\n")
    # diameter = 200
    # num_bolts = 20
    # offset_angle = 0
    # x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern(
    #     'circular', diameter, num_bolts, offset_angle, x_na=x_na, y_na=y_na, plot=True
    # )
    # print(f"CG: ({X_cg}, {Y_cg})")
    # print(f"NA: ({x_na}, {y_na})")
    # print(f"Shifted Coordinates:\n{x_i}\n{y_i}\n")

# # Example usage for a rectangular pattern
    print("\nGenerating Rectangular Pattern:\n")
    num_bolts_x, num_bolts_y = 2, 2
    pitch_x, pitch_y = 100, 200
    x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern(
        'rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, x_na=x_na, y_na=y_na, plot=True
    )
    print(f"CG: ({X_cg}, {Y_cg})")
    print(f"NA: ({x_na}, {y_na})")
    print(f"Shifted Coordinates:\n{x_i}\n{y_i}\n")

# # Example usage for a custom pattern
    # print("\nGenerating Custom Pattern:\n")
    # custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]])
    # x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern(
    #     'custom', custom_coordinates, x_na=x_na, y_na=y_na, plot=True
    # )
    # print(f"CG: ({X_cg}, {Y_cg})")
    # print(f"NA: ({x_na}, {y_na})")
    # print(f"Shifted Coordinates:\n{x_i}\n{y_i}\n")
