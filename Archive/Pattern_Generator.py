import numpy as np 
import matplotlib.pyplot as plt

def generate_circular_pattern(diameter, num_bolts, offset_angle=0):
    """
    Generate the coordinates for a circular bolt pattern with an optional offset angle.

    Parameters:
    diameter (float): Diameter of the circular pattern.
    num_bolts (int): Number of bolts to be placed around the circle.
    offset_angle (float): Offset angle in degrees for the pattern.

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    radius = diameter / 2
    angles = np.linspace(0, 2 * np.pi, num_bolts, endpoint=False) + np.radians(offset_angle)
    x_coords = radius * np.cos(angles)  
    y_coords = radius * np.sin(angles)  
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
    return x_coords.flatten(), y_coords.flatten()

def generate_custom_pattern(coordinates):
    """
    Generate custom coordinates for a bolt pattern.

    Parameters:
    coordinates (np.ndarray): 2D array of shape (N, 2) where N is the number of bolts.

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    return coordinates[:, 0], coordinates[:, 1]

def calculate_cg(x_coords, y_coords, D):
    """
    Calculate the center of gravity (CG) and the bolt stress area for the given bolt coordinates.

    Parameters:
    x_coords (np.ndarray): X coordinates of the bolts.
    y_coords (np.ndarray): Y coordinates of the bolts.
    D (float): Bolt nominal diameter.
    P (float): Thread pitch.

    Returns:
    tuple: (X_cg, Y_cg, num_bolts) - X and Y coordinates of the center of gravity and number of bolts. 
    """
    num_bolts = len(x_coords)
    
    A = np.pi / 4 * D **2
    
    if num_bolts > 0:
        X_cg = np.sum(x_coords * A) / (num_bolts * A)
        Y_cg = np.sum(y_coords * A) / (num_bolts * A)
    else:
        X_cg, Y_cg = 0, 0  # Default CG if no bolts
        
    return X_cg, Y_cg, num_bolts

def plot_bolt_pattern(x_coords, y_coords, X_cg, Y_cg, num_bolts, title):
    """
    Plot the bolt pattern with numbering.

    Parameters:
    x_coords (np.ndarray): X coordinates of the bolts.
    y_coords (np.ndarray): Y coordinates of the bolts.
    title (str): Title of the plot.
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(x_coords, y_coords, marker='o', color='blue', label= 'Bolts')
    
    for i in range(num_bolts):
        plt.annotate(f'{i + 1}', (x_coords[i], y_coords[i]), textcoords="offset points", 
                     xytext=(0, 5), ha='center', fontsize=9, color='red')
    
    plt.scatter(X_cg, Y_cg, color='green', s=100, marker='x', label='CG')
    plt.annotate('CG', (X_cg, Y_cg), textcoords="offset points", 
                 xytext=(10, -10), ha='center', fontsize=12, color='green')
        
    plt.title(title)
    plt.xlabel('X Coordinates (mm)')
    plt.ylabel('Y Coordinates (mm)')
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    plt.grid()
    plt.axis('equal')
    plt.show()
    
def generate_and_plot_pattern(pattern_type,num_bolts, *args, plot=False):
    """
    Generate and optionally plot bolt patterns based on the specified type.

    Parameters:
    pattern_type (str): Type of pattern to generate ('circular', 'rectangular', or 'custom').
    *args: Variable length argument list depending on the pattern type.
           - For 'circular': (diameter, num_bolts, offset_angle)
           - For 'rectangular': (num_bolts_x, num_bolts_y, pitch_x, pitch_y)
           - For 'custom': (coordinates) where coordinates is a 2D array of shape (N, 2).
    plot (bool): Whether to plot the generated pattern (default is False).

    Returns:
    tuple: Two numpy arrays containing the x and y coordinates of the bolts.
    """
    if pattern_type == 'circular':
        diameter, num_bolts, offset_angle = args  
        x_coords, y_coords = generate_circular_pattern(diameter, num_bolts, offset_angle)
        title = 'Circular Bolt Pattern'
        
    elif pattern_type == 'rectangular':
        num_bolts_x, num_bolts_y, pitch_x, pitch_y = args
        x_coords, y_coords = generate_rectangular_pattern(num_bolts_x, num_bolts_y, pitch_x, pitch_y)
        title = 'Rectangular Bolt Pattern'
        
    elif pattern_type == 'custom':
        coordinates = args[0]  
        x_coords, y_coords = generate_custom_pattern(coordinates)
        title = 'Custom Bolt Pattern'
    
    else:
        raise ValueError("Invalid pattern type. Use 'circular', 'rectangular', or 'custom'.")
    
    X_cg, Y_cg = calculate_cg(x_coords, y_coords, D)
    
    if plot:
        plot_bolt_pattern(x_coords, y_coords, title)
    
    return x_coords, y_coords, X_cg, Y_cg
   
if __name__ == "__main__":
    
    D = 16
    # Example usage circular pattern
    # diameter = 200  # Example diameter of the bolt circle
    # num_bolts = 20   # Number of bolts in the pattern
    # offset_angle = 0  # Offset angle in degrees
    
    # x_coords, y_coords, X_cg, Y_cg = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, plot=True)
        
    # Example usage rectangular pattern
    num_bolts_x = 3
    num_bolts_y = 2
    pitch_x = 200
    pitch_y = 200

    x_coords, y_coords, X_cg, Y_cg = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, plot=True)
 
    ## Example usage for custom pattern ##
    # custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]])  # Custom coordinates
    # x_coords, y_coords, X_cg, Y_cg = generate_and_plot_pattern('custom', custom_coordinates, plot=True)
       
    print(f'x = {x_coords}')
    print(f'y = {y_coords}')
    print(f'X_cg = {X_cg}')
    print(f'Y_cg = {Y_cg}')