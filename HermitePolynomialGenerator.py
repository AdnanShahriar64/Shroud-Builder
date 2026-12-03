# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 12:03:05 2026

@author: adnan.shahriar
"""

import numpy as np
import matplotlib.pyplot as plt


def hermite_curve_3d(P0,P1,M0,M1,num_points = 100):
    
    
    P0 = np.array(P0, dtype=float)
    P1 = np.array(P1, dtype=float)
    M0 = np.array(M0, dtype=float)
    M1 = np.array(M1, dtype=float)
    
    t_values = np.linspace(0.0, 1.0, num_points)
    
    curve = np.zeros((num_points, 3))
    
    for i, t in enumerate(t_values):
        h00 = 2*t**3 - 3*t**2 + 1
        h10 = t**3 - 2*t**2 + t
        h01 = -2*t**3 + 3*t**2
        h11 = t**3 - t**2
    
        point = h00 * P0 + h10 * M0 + h01 * P1 + h11 * M1
        curve[i, :] = point
        
    return curve 


if __name__ == "__main__":
           
    P0 = [0, 0, 0]
    P1 = [5, 3, 2]
    
    M0 = [-4, 0, 0]
    M1 = [2, 3, 0] 
    
    
    P0 = [0.        , 0.20102874, 0.        ]
    P1 = [0, 0.16921999999999998, 0.06227097]
    M0 = [0, 0.1, 0.25]
    M1 = [0, 0, -0.08333333333333333]
    
    curve = hermite_curve_3d(P0,P1,M0,M1)
    
    # Plot
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(curve[:, 0], curve[:, 1], curve[:, 2], label="Hermite Curve")
    ax.scatter(*P0, label="P0")
    ax.scatter(*P1, label="P1")
    
    # Plot tangent arrows
    ax.quiver(P0[0], P0[1], P0[2], M0[0], M0[1], M0[2], length=0.2, normalize=False)
    ax.quiver(P1[0], P1[1], P1[2], M1[0], M1[1], M1[2], length=0.2, normalize=False)
    
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Cubic Hermite Curve")
    ax.legend()
    
    plt.show()
        
    
    
    