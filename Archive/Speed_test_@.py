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

# Rectangular Pattern
num_bolts_x = 2
num_bolts_y = 2
pitch_x = 200
pitch_y = 200
x_coords, y_coords, X_cg, Y_cg, x_i, y_i, num_bolts = generate_and_plot_pattern('rectangular', num_bolts_x, num_bolts_y, pitch_x, pitch_y, D, plot=False)

# Measure execution time manually
import time

start_time = time.time()
bolt_table = exec(x_coords, y_coords, X_cg, Y_cg, F_x, F_y, F_z, h, num_bolts, D, P, f_uf, n_n, n_x, k_r)
end_time = time.time()

print(f"Execution Time: {end_time - start_time:.6f} seconds")
# print(bolt_table)
