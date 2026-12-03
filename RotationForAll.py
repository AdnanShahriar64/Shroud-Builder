# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 09:46:32 2026

@author: adnan.shahriar
"""

import numpy as np


def counter_clockwise_rotation_z(Boundary_corners, theta):

    Boundary_corners = np.asarray(Boundary_corners, dtype=float)
    
    if Boundary_corners.ndim ==1:
        Boundary_corners = Boundary_corners.reshape(1, 3)         
    
    
    Rotation_matrix = np.array([[np.cos(-theta), -np.sin(-theta),0],
                                [np.sin(-theta), np.cos(-theta), 0],
                                [0,              0,              1]],dtype = float)

    Boundary_corners_rotated = np.zeros_like(Boundary_corners)
    
    for i in range(Boundary_corners.shape[0]):
        Boundary_corners_rotated[i, :] = (Rotation_matrix @ Boundary_corners[i, :].reshape(-1,1)).reshape(1,-1)

    return Boundary_corners_rotated


def clockwise_rotation_z(Boundary_corners, theta):

    Boundary_corners = np.asarray(Boundary_corners, dtype=float)
    
    if Boundary_corners.ndim ==1:
        Boundary_corners = Boundary_corners.reshape(1, 3)     
    
    
    Rotation_matrix = np.array([[np.cos(theta), -np.sin(theta),0],
                                [np.sin(theta), np.cos(theta), 0],
                                [0,             0,             1]],dtype = float)

    Boundary_corners_rotated = np.zeros_like(Boundary_corners)
    
    for i in range(Boundary_corners.shape[0]):
        Boundary_corners_rotated[i, :] = (Rotation_matrix @ Boundary_corners[i, :].reshape(-1,1)).reshape(1,-1)

    return Boundary_corners_rotated


def clockwise_rotation_y(Boundary_corners, theta):

    Boundary_corners = np.asarray(Boundary_corners, dtype=float)
    
    if Boundary_corners.ndim ==1:
        Boundary_corners = Boundary_corners.reshape(1, 3)     
        
    Rotation_matrix = np.array([[np.cos(theta) , 0            , np.sin(theta)],
                                [0             , 1            , 0            ],
                                [-np.sin(theta), 0            , np.cos(theta)]], dtype = float)

    Boundary_corners_rotated = np.zeros_like(Boundary_corners)
    
    
    for i in range(Boundary_corners.shape[0]):
        Boundary_corners_rotated[i, :] = (Rotation_matrix @ Boundary_corners[i, :].reshape(-1,1)).reshape(1,-1)

    return Boundary_corners_rotated


def counter_clockwise_rotation_y(Boundary_corners, theta):

    Boundary_corners = np.asarray(Boundary_corners, dtype=float)
 
    
    if Boundary_corners.ndim ==1:
        Boundary_corners = Boundary_corners.reshape(1, 3)    
    
    
    
    Rotation_matrix = np.array([[np.cos(-theta) , 0            , np.sin(-theta)],
                                [0             , 1            , 0            ],
                                [-np.sin(-theta), 0            , np.cos(-theta)]], dtype = float)

    Boundary_corners_rotated = np.zeros_like(Boundary_corners)
    
    for i in range(Boundary_corners.shape[0]):
        Boundary_corners_rotated[i, :] = (Rotation_matrix @ Boundary_corners[i, :].reshape(-1,1)).reshape(1,-1)

    return Boundary_corners_rotated







import numpy as np

def offset_curve_yz(curve, offset):
    """
    Offset a 3D curve that lies in the y-z plane.
    x is kept unchanged.
    
    Parameters
    ----------
    curve : (N,3) array
        3D points, assumed to lie approximately in y-z plane
    offset : float
        offset distance

    Returns
    -------
    curve_off : (N,3) array
        offset curve
    """
    curve = np.asarray(curve, dtype=float)
    n = curve.shape[0]

    curve_off = curve.copy()

    yz = curve[:, 1:3]   # only y,z

    tangents = np.zeros_like(yz)

    # central difference inside
    tangents[1:-1] = yz[2:] - yz[:-2]

    # forward/backward difference at ends
    tangents[0] = yz[1] - yz[0]
    tangents[-1] = yz[-1] - yz[-2]

    # normalize tangents
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms[norms < 1e-14] = 1.0
    tangents = tangents / norms

    # normal in yz plane: [ty, tz] -> [-tz, ty]
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    # offset only y,z
    curve_off[:, 1:3] = yz + offset * normals

    return curve_off



import numpy as np

def offset_curve_xy(curve, offset):
    """
    Offset a 3D curve that lies in the x-y plane.
    z is kept unchanged.

    Parameters
    ----------
    curve : (N,3) array
        3D points, assumed to lie approximately in x-y plane
    offset : float
        offset distance

    Returns
    -------
    curve_off : (N,3) array
        offset curve
    """
    curve = np.asarray(curve, dtype=float)
    n = curve.shape[0]

    curve_off = curve.copy()

    xy = curve[:, 0:2]   # only x,y

    tangents = np.zeros_like(xy)

    # central difference inside
    tangents[1:-1] = xy[2:] - xy[:-2]

    # forward/backward difference at ends
    tangents[0] = xy[1] - xy[0]
    tangents[-1] = xy[-1] - xy[-2]

    # normalize tangents
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms[norms < 1e-14] = 1.0
    tangents = tangents / norms

    # normal in xy plane: [tx, ty] -> [-ty, tx]
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    # offset only x,y
    curve_off[:, 0:2] = xy + offset * normals

    return curve_off





import numpy as np

def circular_fillet_yz(P1, P2, radius, npts=20):
    """
    Create a circular arc in the y-z plane between P1 and P2.
    Assumes x is constant / irrelevant.
    Returns points including P1 and P2.
    """
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)

    y1, z1 = P1[1], P1[2]
    y2, z2 = P2[1], P2[2]

    chord = np.array([y2 - y1, z2 - z1], dtype=float)
    d = np.linalg.norm(chord)

    if d < 1e-12:
        return np.vstack([P1, P2])

    if d > 2 * radius:
        raise ValueError("Fillet radius too small for the given endpoints.")

    mid = np.array([(y1 + y2) / 2, (z1 + z2) / 2], dtype=float)

    # perpendicular direction in yz-plane
    perp = np.array([-chord[1], chord[0]], dtype=float)
    perp /= np.linalg.norm(perp)

    # distance from chord midpoint to circle center
    h = np.sqrt(radius**2 - (d / 2)**2)

    # choose one side of the perpendicular
    center_yz = mid + h * perp

    # angles of endpoints around the center
    a1 = np.arctan2(z1 - center_yz[1], y1 - center_yz[0])
    a2 = np.arctan2(z2 - center_yz[1], y2 - center_yz[0])

    # take shorter arc
    da = (a2 - a1) % (2 * np.pi)
    if da > np.pi:
        da -= 2 * np.pi

    angles = a1 + np.linspace(0, da, npts)

    x_const = P1[0]
    arc = np.zeros((npts, 3), dtype=float)
    arc[:, 0] = x_const
    arc[:, 1] = center_yz[0] + radius * np.cos(angles)
    arc[:, 2] = center_yz[1] + radius * np.sin(angles)

    return arc




# ============================================================================
# BASIC GEOMETRY HELPERS
# ============================================================================

def circular_pattern(points, n, center=(0.0, 0.0), start_angle=0.0):
    """
    Create n circular-pattern copies of a 2D point set.

    Returns
    -------
    patterned : (m, 2, n) array
        m = number of points in one segment
        n = number of repeated segments
    """
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)

    m = points.shape[0]
    patterned = np.zeros((m, 2, n), dtype=float)

    for i in range(n):
        theta = start_angle + 2 * np.pi * i / n

        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        rotated = (points - center) @ R.T + center
        patterned[:, :, i] = rotated

    return patterned


def circle_points(center, radius, n=80):
    """
    Sample points on a 2D circle.
    """
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = center[0] + radius * np.cos(ang)
    y = center[1] + radius * np.sin(ang)
    return np.column_stack([x, y])


