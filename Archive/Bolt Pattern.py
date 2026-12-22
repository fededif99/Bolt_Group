import numpy as np
import pandas as pd

D = 16 # Bolt nominal diameter
P = 2 # Thread pitch
F_x = 10000
F_y = 15000
h = 150
M_x = F_y * h
M_y = F_x * h
As = np.pi/4 * (D - 0.93282 * P)**2 # Bolt stress area (Tensile)

# Coordinate set on one of the bolt (bottom right for example) and ccw counting
x_0 = np.array([0, 350, 350, 0]) 
y_0 = np.array([0, 0, 235, 235])
num_bolts = len(x_0)

X_cg = sum(x_0 * As) / (num_bolts * As)
Y_cg = sum(y_0 * As) / (num_bolts * As)

x_i = x_0 - X_cg
y_i = y_0 - Y_cg

bolt_table = pd.DataFrame({
    'x_i': x_i,
    'y_i': y_i,
}, index=pd.Index(range(1, len(x_i) + 1), name='Bolt'))

x2_i= x_i**2
y2_i= y_i**2
bolt_table['x2_i'] = x2_i
bolt_table['y2_i'] = y2_i

I_x = y2_i * As
I_y = x2_i * As
bolt_table['I_x'] = I_x
bolt_table['I_y'] = I_y

B_mx = I_y / y_i
B_my = I_x / x_i
bolt_table['B_mx'] = B_mx
bolt_table['B_my'] = B_my

F_z = (M_x / B_mx) + (M_y / B_my)
bolt_table['F_z'] = F_z

R_x = F_x / num_bolts
R_y = F_y / num_bolts
bolt_table['R_x'] = R_x
bolt_table['R_y'] = R_y
# print(f"{}")
print(f"{bolt_table}")