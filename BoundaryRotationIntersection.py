# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 09:38:08 2026

@author: adnan.shahriar
"""
import numpy as np
import matplotlib.pyplot as plt
from RotationForAll import counter_clockwise_rotation_z

def intersection_finder(Boundary_corners, Connectivity):
    
    Boundary_corners = np.asarray(Boundary_corners, dtype=float)
    Connectivity = np.asarray(Connectivity, dtype=int)
            
    for i in range(Connectivity.shape[0]):
    
        P1 = Boundary_corners[Connectivity[i,0],:]
        P2 = Boundary_corners[Connectivity[i,1],:]
    
        if (P1[0] <= 0 and P2[0] >= 0) or (P1[0] >= 0 and P2[0] <= 0):
            
            t = -P1[0] / (P2[0]-P1[0])
            
            if t <=1 and t>=0:
                
                Y_intersect = P1[1] + t * (P2[1]-P1[1])
                Z_intersect = P1[2] + t * (P2[2]-P1[2])
                
                if Y_intersect > 0:
                    Boundary_point_intersect = np.array([0.0, Y_intersect, Z_intersect])
                    break
            
    return Boundary_point_intersect





def plot_results(Boundary_corners, Boundary_corners_rotated, Connectivity, intersection_point):
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # --- Original boundary (blue)
    for edge in Connectivity:
        P1 = Boundary_corners[edge[0]]
        P2 = Boundary_corners[edge[1]]
        ax.plot([P1[0], P2[0]],
                [P1[1], P2[1]],
                [P1[2], P2[2]],
                'b-', label='Original' if edge[0] == 0 else "")

    # --- Rotated boundary (red)
    for edge in Connectivity:
        P1 = Boundary_corners_rotated[edge[0]]
        P2 = Boundary_corners_rotated[edge[1]]
        ax.plot([P1[0], P2[0]],
                [P1[1], P2[1]],
                [P1[2], P2[2]],
                'r--', label='Rotated' if edge[0] == 0 else "")

    # --- Intersection point (green)
    if intersection_point is not None:
        ax.scatter(intersection_point[0],
                   intersection_point[1],
                   intersection_point[2],
                   color='g', s=80, label='Intersection')

    # --- Optional: x=0 plane
    y = np.linspace(-2, 2, 10)
    z = np.linspace(-2, 2, 10)
    Y, Z = np.meshgrid(y, z)
    X = np.zeros_like(Y)
    ax.plot_surface(X, Y, Z, alpha=0.1)

    # labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    ax.legend()
    ax.set_title("Boundary Rotation and Intersection")

    plt.show()



if __name__ == "__main__":

    Boundary_corners = np.array([
        [ 2, -1,  0],
        [ 2,  1,  0],
        [-1,  1, -0],
        [-1, -1,  0]
    ], dtype=float)
    
    Connectivity = np.array([
        [0,1],[1,2],[2,3],[3,0]
    ])
    
    theta = 45*np.pi/180
    
    
    Boundary_corners_rotated = counter_clockwise_rotation_z(Boundary_corners, theta)    
    

    intersection_point = intersection_finder(
        Boundary_corners_rotated, Connectivity
    )

    plot_results(Boundary_corners, Boundary_corners_rotated, Connectivity, intersection_point)