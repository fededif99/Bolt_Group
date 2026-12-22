import timeit

setup_code = '''
import numpy as np
import pandas as pd
from Functions_v3 import generate_and_plot_pattern, exec

# Constants and input parameters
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
# diameter = 2000  # Example diameter of the bolt circle
# num_bolts = 50   # Number of bolts in the pattern
# offset_angle = 0  # Offset angle in degrees
# x_coords, y_coords, X_cg, Y_cg, x_i, y_i,num_bolts = generate_and_plot_pattern('circular', diameter, num_bolts, offset_angle, D, plot=False)

## Rectangular Pattern ##
num_bolts_x = 2
num_bolts_y = 2
pitch_x = 200
pitch_y = 200
x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, D, plot=False)

## Custom Pattern ##
# custom_coordinates = np.array([[100, 100], [200, 200], [300, 100], [100, 300]]) 
# x_coords, y_coords, X_cg, Y_cg, x_i, y_i,num_bolts = generate_and_plot_pattern('custom', custom_coordinates, D, plot=False)

'''

test_code = '''
bolt_table = exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r)

'''

# Run the timing test
execution_time = timeit.timeit(setup=setup_code, stmt=test_code, number=10)  # Run it 10 times
print(f"Average Execution Time over 10 runs: {execution_time / 10:.6f} seconds")
