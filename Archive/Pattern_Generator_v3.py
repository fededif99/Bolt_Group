import numpy as np
import matplotlib.pyplot as plt

def generate_circular_pattern(diameter, num_bolts, offset_angle=0):
    """
    Generate the coordinates for a circular bolt pattern with an optional offset angle.

    Parameters:
    diameter (float): Diameter of the circular pattern.
    num_bolts (int): Number of bolts to be placed around the circle.
    offset_angle (float, optional): Offset angle in degrees for the pattern (default is 0).

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    radius = diameter / 2
    angles = np.linspace(0, 2 * np.pi, num_bolts, endpoint=False) + np.radians(offset_angle)  # Add offset angle
    x_coords = radius * np.cos(angles)  # X coordinates
    y_coords = radius * np.sin(angles)  # Y coordinates
    return x_coords, y_coords

def generate_rectangular_pattern(num_bolts_x, num_bolts_y, pitch_x, pitch_y):
    """
    Generate the coordinates for a rectangular bolt pattern.

    Parameters:
    num_bolts_x (int): Number of bolts along the x direction.
    num_bolts_y (int): Number of bolts along the y direction.
    pitch_x (float): Pitch (spacing) between bolts in the x direction.
    pitch_y (float): Pitch (spacing) between bolts in the y direction.

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    x_coords = np.linspace(0, (num_bolts_x - 1) * pitch_x, num_bolts_x)
    y_coords = np.linspace(0, (num_bolts_y - 1) * pitch_y, num_bolts_y)
    x_coords, y_coords = np.meshgrid(x_coords, y_coords)
    num_bolts = num_bolts_x * num_bolts_y
    return x_coords.flatten(), y_coords.flatten(), num_bolts

def generate_custom_pattern(coordinates):
    """
    Generate coordinates for a custom bolt pattern.

    Parameters:
    coordinates (np.ndarray): 2D array of shape (N, 2), where N is the number of bolts.

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    num_bolts = len(coordinates)
    return coordinates[:, 0], coordinates[:, 1], num_bolts

def calculate_cg(x_coords, y_coords, num_bolts):
    """
    Calculate the center of gravity (CG) of the bolt pattern and the number of bolts for the given bolt coordinates.

    Parameters:
    x_coords (np.ndarray): X coordinates of the bolts.
    y_coords (np.ndarray): Y coordinates of the bolts.
    num_bolts (int): Number of bolts in the pattern.

    Returns:
    tuple: (X_cg, Y_cg, num_bolts) - X and Y coordinates of the center of gravity and number of bolts.
    """
    X_cg = np.sum(x_coords) / (num_bolts)
    Y_cg = np.sum(y_coords) / (num_bolts)
    return X_cg, Y_cg

def shift_coordinates(x_coords, y_coords, X_cg, Y_cg):
    """ 
    Calculates the coordinates of each bolt from the bolt pattern center of gravity.

    Args:
        x_coords (np.array): X coordinates of the bolts.
        y_coords (np.array): Y coordinates of the bolts.
        X_cg (float): X coordinates of center of gravity
        Y_cg (float): Y coordinates of center of gravity.

    Returns:
        tuple: X and Y coordinates of each bolt from the center of gravity.
    """    
    x_i = x_coords - X_cg
    y_i = y_coords - Y_cg
    return x_i, y_i

def plot_bolt_pattern(x_coords, y_coords, X_cg, Y_cg, num_bolts, title):
    """
    Plot the bolt pattern with numbering and mark the center of gravity (CG).

    Parameters:
    x_coords (np.ndarray): X coordinates of the bolts.
    y_coords (np.ndarray): Y coordinates of the bolts.
    X_cg (float): X coordinate of the center of gravity.
    Y_cg (float): Y coordinate of the center of gravity.
    num_bolts (int): Number of bolts.
    title (str): Title of the plot.
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(x_coords, y_coords, marker='o', color='blue', label='Bolts')
    
    for i in range(num_bolts):
        plt.annotate(f'{i + 1}', (x_coords[i], y_coords[i]), textcoords="offset points", 
                     xytext=(0, 5), ha='center', fontsize=9, color='red')
    
    plt.scatter(X_cg, Y_cg, color='magenta', s=100, marker='x', label='CG')
    plt.annotate('CG', (X_cg, Y_cg), textcoords="offset points", 
                 xytext=(15, -15), ha='center', fontsize=12, color='magenta')
        
    plt.title(title)
    plt.xlabel('X Coordinates (mm)')
    plt.ylabel('Y Coordinates (mm)')
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    plt.grid()
    plt.axis('equal')
    plt.show()

def generate_and_plot_pattern(pattern_type, *args, plot=False):
    """
    Generate and optionally plot bolt patterns based on the specified type.

    Parameters:
    pattern_type (str): Type of pattern to generate ('circular', 'rectangular', or 'custom').
    *args: Variable length argument list depending on the pattern type.
           - For 'circular': (diameter, num_bolts, offset_angle, D)
           - For 'rectangular': (num_bolts_x, num_bolts_y, pitch_x, pitch_y, D)
           - For 'custom': (coordinates, D) where coordinates is a 2D array of shape (N, 2).
    plot (bool): Whether to plot the generated pattern (default is False).

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts, and the CG coordinates (X_cg, Y_cg).
    """
    if pattern_type == 'circular':
        diameter, num_bolts, offset_angle, D = args  
        x_coords, y_coords = generate_circular_pattern(diameter, num_bolts, offset_angle)
        title = 'Circular Bolt Pattern'
        
    elif pattern_type == 'rectangular':
        num_bolts_x, num_bolts_y, pitch_x, pitch_y, D = args  
        x_coords, y_coords, num_bolts = generate_rectangular_pattern(num_bolts_x, num_bolts_y, pitch_x, pitch_y)
        title = 'Rectangular Bolt Pattern'
        
    elif pattern_type == 'custom':
        coordinates, D = args  
        x_coords, y_coords ,num_bolts= generate_custom_pattern(coordinates)
        title = 'Custom Bolt Pattern'
    
    else:
        raise ValueError("Invalid pattern type. Use 'circular', 'rectangular', or 'custom'.")
    
    X_cg, Y_cg = calculate_cg(x_coords, y_coords, num_bolts)
    x_i, y_i = shift_coordinates(x_coords, y_coords, X_cg, Y_cg)
    
    if plot:
        plot_bolt_pattern(x_coords, y_coords, X_cg, Y_cg, num_bolts, title)
    
    return x_coords, y_coords, X_cg, Y_cg, x_i, y_i,num_bolts
   
if __name__ == "__main__":
    
    D = 16
    # Example usage circular pattern
    # diameter = 200  # Example diameter of the bolt circle
    # num_bolts = 20   # Number of bolts in the pattern
    # offset_angle = 0  # Offset angle in degrees
    
    # x_coords, y_coords, X_cg, Y_cg, num_bolts = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, D, plot=True)
        
    # Example usage rectangular pattern
    num_bolts_x = 2
    num_bolts_y = 2
    pitch_x = 100
    pitch_y = 200

    x_coords, y_coords, X_cg, Y_cg, x_i, y_i,num_bolts = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, D, plot=False)
 
    ## Example usage for custom pattern ##
    # custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]])  # Custom coordinates
    # x_coords, y_coords, X_cg, Y_cg, num_bolts = generate_and_plot_pattern('custom', custom_coordinates, D, plot=True)
       
    print(f'x = {x_coords}')
    print(f'y = {y_coords}')
    print(f'X_cg = {X_cg}')
    print(f'Y_cg = {Y_cg}')
    print(f'x_i = {x_i}')
    print(f'y_i = {y_i}')
