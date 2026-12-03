# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:08:58 2026

@author: adnan.shahriar
"""

# -*- coding: utf-8 -*-
"""
Created on Fri May  1 16:27:00 2026

@author: adnan.shahriar
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 13:22:03 2026

@author: adnan.shahriar
"""

import numpy as np
import cadquery as cq

from BoundaryRotationIntersection import intersection_finder
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *
from Plotter import *


# ============================================================================
# GLOBAL GEOMETRY / INPUT DATA
# ============================================================================

Boundary_corners = np.array([
    [ 0.2667    , -0.18505523,  0.        ],
    [ 0.2667    ,  0.20102477,  0.        ],
    [-0.2667    ,  0.20102477,  0.        ],
    [-0.2667    , -0.18505523,  0.        ]
], dtype=float)




fan_radius = 0.16795
fan_minimum_clerance = 0.00254/2
intersection_point_fan_lip = fan_radius + fan_minimum_clerance





# ============================================================================
# MAIN DIMENSIONS / PARAMETERS
# ============================================================================

Motor_mount_radius = 0.06348949
Motor_back_hole_radius = 0.05149949
Mount_screw_radius = 0.00305193
Plastic_thickness = 0.00254

Number_of_supporting_arms_inside_circle = 8

Screw_surrounding_region_radius = Motor_mount_radius - Motor_back_hole_radius  # 0.0125

Bottom_support_locations = np.array([-0.02125, -0.0113], dtype=float)
# Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness
Bottom_support_locations[1] = Bottom_support_locations[0]*-1 - Plastic_thickness*1.15


Top_support_locations = np.array([-0.01124, 0 - Plastic_thickness / 2], dtype=float)
Top_support_locations[1] = -Top_support_locations[0]

offset_amount = Plastic_thickness

Screw_surrounding_region_radius_offset = Screw_surrounding_region_radius - offset_amount
Mount_screw_radius_offset = Mount_screw_radius + offset_amount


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


def closed_wire_from_pts(pts):
    """
    Convert a 2D closed polygon point set to a CadQuery wire in XY plane.
    """
    pts = np.asarray(pts, dtype=float)

    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    return cq.Wire.makePolygon([
        cq.Vector(float(x), float(y), 0.0) for x, y in pts
    ])





# ============================================================================
# MOTOR / SCREW CENTER LOCATIONS
# ============================================================================

angles4 = np.deg2rad([45, 135, 225, 315])
centers = np.column_stack([
    Motor_mount_radius * np.cos(angles4),
    Motor_mount_radius * np.sin(angles4)
])


# ============================================================================
# CONNECTION LINK BASE SHAPE
# ============================================================================

# 1) screw surrounding circle, then offset
r1_for_link = Screw_surrounding_region_radius - offset_amount / 2

# 2) motor back hole circle, then offset
r2_for_link = Mount_screw_radius + offset_amount / 2

One_link = np.array([
    [r2_for_link,  offset_amount / 2],
    [r1_for_link,  offset_amount / 2],
    [r1_for_link, -offset_amount / 2],
    [r2_for_link, -offset_amount / 2]
], dtype=float)

n = Number_of_supporting_arms_inside_circle

Connection_zone_Q1 = circular_pattern(One_link, n) + centers[0, :][None, :, None]
Connection_zone_Q2 = circular_pattern(One_link, n) + centers[1, :][None, :, None]
Connection_zone_Q3 = circular_pattern(One_link, n) + centers[2, :][None, :, None]
Connection_zone_Q4 = circular_pattern(One_link, n) + centers[3, :][None, :, None]


# ============================================================================
# SCREW REGION BUILDER
# ============================================================================

def build_screw_region(
    C,
    Pt,
    theta_deg,
    radius,
    plastic_thickness,
    offset_amount,
    start_tangent_sign,
    start_tangent_weight,
    end_tangent_weight_y,
    end_tangent_weight_x =0,
    npts=50
):
    """
    Build one screw support region made of:
      - outer Hermite curve
      - inner offset curve
      - region band
      - centerline ('middle')
      - centerline tangents

    Notes
    -----
    Logic is unchanged from your original implementation.
    """

    theta = np.deg2rad(theta_deg)

    # Start point on circle
    P0 = C + (radius - plastic_thickness) * np.array([np.cos(theta), np.sin(theta)])

    # Tangent based on circle tangency
    r = (P0 - C) / np.linalg.norm(P0 - C)
    T0 = np.array([-r[1], r[0]]) * start_tangent_weight

    # Convert to 3D
    P03d = np.array([P0[0], P0[1], 0.0], dtype=float)
    Pt3d = np.array([Pt[0], Pt[1], 0.0], dtype=float)

    # Outer curve
    outer = hermite_curve_3d(
        P03d,
        Pt3d,
        [start_tangent_sign * T0[0], start_tangent_sign * T0[1], 0.0],
        [end_tangent_weight_x, end_tangent_weight_y, 0.0],
        npts
    )

    # Inner offset curve
    inner = offset_curve_xy(outer, offset_amount)

    # Region band
    region = np.vstack([
        outer,
        inner[::-1]
    ])

    # Middle line
    middle = (outer + inner) / 2
    middle = middle[np.argsort(-middle[:, 1])]

    def curve_tangent_fdm(curve):
        """
        Finite-difference tangent for an Nx3 curve.
        Returns unit tangents.
        """
        curve = np.asarray(curve, dtype=float)
        tangents = np.zeros_like(curve)

        tangents[1:-1] = curve[2:] - curve[:-2]
        tangents[0] = curve[1] - curve[0]
        tangents[-1] = curve[-1] - curve[-2]

        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        norms[norms < 1e-14] = 1.0
        tangents = tangents / norms

        return tangents

    middle_tangent = curve_tangent_fdm(middle)

    return outer, inner, region, middle, middle_tangent


# ============================================================================
# TRUSS POINT BUILDER
# ============================================================================

def build_point_truss(
    middle_1,
    middle_2,
    theta_1_min_deg,
    theta_1_max_deg,
    theta_2_min_deg,
    theta_2_max_deg,
    tol=1e-12,
    max_iter=None,
):
    """
    Build zig-zag / truss connection points between two middle curves.

    Parameters
    ----------
    middle_1, middle_2 : (N, 3) arrays
        Centerline point clouds.

    theta_inside_min_deg, theta_inside_max_deg : float
        Inside angle range in degrees.

    theta_1_min_deg, theta_outside_max_deg : float
        Outside angle range in degrees.

    tol : float
        Small tolerance to avoid divide-by-zero.

    max_iter : int or None
        Maximum number of zig-zag steps. If None, uses number of points.

    Returns
    -------
    Point_truss : (M, 3) array
        Zig-zag truss points.
    """

    # ------------------------------------------------------------
    # Copy inputs
    # ------------------------------------------------------------
    idx1 = np.asarray(middle_1, dtype=float).copy()
    idx2 = np.asarray(middle_2, dtype=float).copy()

    Point_truss = []

    # ------------------------------------------------------------
    # Linear angle variation based on y-location
    # ------------------------------------------------------------
    ymax = np.max(idx1[:, 1])
    ymin = np.min(idx1[:, 1])

    if abs(ymax - ymin) < tol:
        raise ValueError("middle_1 has almost zero y-range. Cannot define angle variation.")

    m_outside = (theta_1_max_deg - theta_1_min_deg) / (ymax - ymin)
    c_outside = theta_1_max_deg - m_outside * ymax

    m_inside = (theta_2_max_deg - theta_2_min_deg) / (ymax - ymin)
    c_inside = theta_2_max_deg - m_inside * ymax

    # ------------------------------------------------------------
    # Zig-zag search
    # ------------------------------------------------------------
    c = 0
    FP = 0

    if max_iter is None:
        max_iter = idx1.shape[0]

    FP_history = []

    while FP < idx1.shape[0] - 1 and c < max_iter:

        # --------------------------------------------------------
        # Alternate source curve
        # --------------------------------------------------------
        if c % 2 == 0:
            P = idx1[FP, :]
            theta_target = np.deg2rad(c_outside + m_outside * P[1])
            CV = idx2
        else:
            P = idx2[FP, :]
            theta_target = np.deg2rad(c_inside + m_inside * P[1])
            CV = idx1

        # --------------------------------------------------------
        # Find closest point on opposite curve
        # --------------------------------------------------------
        vectors = CV - P
        distances = np.linalg.norm(vectors, axis=1)

        distances[distances < tol] = np.inf

        index = np.argmin(distances)

        if not np.isfinite(distances[index]):
            print("No valid closest point found.")
            break

        # Reference direction from P to closest point
        normal_vector = CV[index, :] - P
        normal_norm = np.linalg.norm(normal_vector)

        if normal_norm < tol:
            print("Reference vector too small.")
            break

        normal_vector_n = normal_vector / normal_norm

        # --------------------------------------------------------
        # Move along candidate curve until angle sign changes
        # --------------------------------------------------------
        prev_sign = None
        selected_index = index

        for jj in range(index, CV.shape[0]):

            vector = CV[jj, :] - P
            nrm = np.linalg.norm(vector)

            if nrm < tol:
                continue

            vector_n = vector / nrm

            dp = np.dot(vector_n, normal_vector_n)
            dp = np.clip(dp, -1.0, 1.0)

            angle_diff = np.arccos(dp) - theta_target
            current_sign = np.sign(angle_diff)

            if (
                prev_sign is not None
                and current_sign != 0
                and prev_sign != 0
                and current_sign != prev_sign
            ):
                selected_index = jj
                break

            prev_sign = current_sign
            selected_index = jj

        # --------------------------------------------------------
        # Store connection
        # --------------------------------------------------------
        P2S = CV[selected_index]

        Point_truss.append(P.copy())
        Point_truss.append(P2S.copy())

        # Update forward point index
        FP = selected_index
        FP_history.append(FP)

        # --------------------------------------------------------
        # Infinite-loop protection
        # --------------------------------------------------------
        if len(FP_history) >= 3:
            if FP_history[-1] == FP_history[-2] == FP_history[-3]:
                print("Infinite loop detected. Change theta requirements.")
                break

        c += 1

    Point_truss = np.array(Point_truss, dtype=float)

    return Point_truss


# ============================================================================
# TOP BUILDER
# ============================================================================

# --------------------------------------------------------------------------
# Top main beam segments
# --------------------------------------------------------------------------
C = centers[1, :]
Pt01 = np.array([Top_support_locations[0], Boundary_corners[1, 1]], dtype=float)

etw = Pt01 / np.linalg.norm(Pt01) *0.4

(_, _, Screw_region_from_outside_to_top, middle_1_top, middle_tangent_1_top) = build_screw_region(
    C=C,
    Pt=Pt01,
    theta_deg=135,
    radius=Screw_surrounding_region_radius,
    plastic_thickness=Plastic_thickness,
    offset_amount=offset_amount,
    start_tangent_sign=-1.0,
    start_tangent_weight=0.15,
    end_tangent_weight_y=etw[1],
    end_tangent_weight_x=etw[0],
    npts=50
)

Pt02 = np.array([Top_support_locations[1], Boundary_corners[1, 1]], dtype=float)

(_, _, Screw_region_from_inside_to_top, middle_2_top, middle_tangent_2_top) = build_screw_region(
    C=C,
    Pt=Pt02,
    theta_deg=-45,
    radius=Screw_surrounding_region_radius - 2 * Plastic_thickness,
    plastic_thickness=-Plastic_thickness,
    offset_amount=-offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight=0.15,
    end_tangent_weight_y=etw[1],
    end_tangent_weight_x=-etw[0],
    npts=50
)

# --------------------------------------------------------------------------
# Top truss reinforcement
# --------------------------------------------------------------------------



# --------------------------------------------------------------------------
# Up to x == 0
# Middle 2's another arm is after x=0. I am taking only up to x=0 segment

mask = middle_2_top[:, 0] < 0
middle_2_top_clipped = middle_2_top[mask]
middle_1_top_clipped = middle_1_top[mask]

Point_truss_top_1= build_point_truss(
    middle_1_top_clipped,
    middle_2_top_clipped,
    theta_1_min_deg=45,
    theta_1_max_deg=45,
    theta_2_min_deg=45,
    theta_2_max_deg=45,
)



Point_truss_top_2= build_point_truss(
    middle_1_top_clipped[::-1],
    middle_2_top_clipped[::-1],
    theta_1_min_deg=45,
    theta_1_max_deg=45,
    theta_2_min_deg=45,
    theta_2_max_deg=45,
)


# --------------------------------------------------------------------------
# For the mirrored section

mask = (middle_2_top[:, 0] > 0) & (middle_2_top[:, 1] < (intersection_point_fan_lip))

middle_1_top_clipped_to_P = middle_1_top[mask]

middle_1_top_clipped_to_P_mirrored = middle_1_top_clipped_to_P.copy()
middle_1_top_clipped_to_P_mirrored[:,0] = -middle_1_top_clipped_to_P_mirrored[:,0]


Point_truss_top_3= build_point_truss(
    middle_1_top_clipped_to_P[::-1],
    middle_1_top_clipped_to_P_mirrored[::-1],
    theta_1_min_deg=55,
    theta_1_max_deg=55,
    theta_2_min_deg=55,
    theta_2_max_deg=55,
)



# --------------------------------------------------------------------------
# Combine all and create offset

Point_truss_top = np.vstack([
    Point_truss_top_1,
    Point_truss_top_2,
    # Point_truss_top_3
    ])



n_seg = Point_truss_top.shape[0] // 2
Point_truss_segments_top_half = np.zeros((4, 3, n_seg), dtype=float)

for k in range(n_seg):
    seg = Point_truss_top[2*k:2*k+2, :]

    Point_truss_inner_segments = offset_curve_xy(seg, offset_amount / 2)
    Point_truss_outer_segments = offset_curve_xy(seg, -offset_amount / 2)

    Point_truss_band = np.vstack([
        Point_truss_inner_segments,
        Point_truss_outer_segments[::-1]
    ])

    Point_truss_segments_top_half[:, :, k] = Point_truss_band





# ------------------------------------------------------------
# Adjustment for stupid 0 thickness geometry


distance_old = np.inf
distance_hold = np.inf

i0 = None
j0 = None

i0_hold = None
j0_hold = None

for i in range(middle_1_top.shape[0]):
    for j in range(middle_2_top.shape[0]):

        # flip x component of middle_2_top point
        p2 = np.array([
            -middle_2_top[j, 0],
             middle_2_top[j, 1],
             middle_2_top[j, 2]
        ], dtype=float)

        distance = np.linalg.norm(middle_1_top[i, :] - p2)

        # absolute closest pair
        if distance < distance_old:
            distance_old = distance
            i0 = i
            j0 = j

        # closest pair that is larger than Plastic_thickness
        if distance > Plastic_thickness*2 and distance < distance_hold:
            distance_hold = distance
            i0_hold = i
            j0_hold = j


if i0 is None or j0 is None:
    raise RuntimeError("Could not find minimum distance pair.")

if i0_hold is None or j0_hold is None:
    raise RuntimeError("Could not find pair with distance greater than Plastic_thickness.")


# ------------------------------------------------------------
# Center point for absolute minimum
# ------------------------------------------------------------
p20 = middle_2_top[j0, :].copy()
p20[0] *= -1

central_point_0 = (middle_1_top[i0, :] + p20) / 2


# ------------------------------------------------------------
# Center point for closest distance above Plastic_thickness
# ------------------------------------------------------------
p2 = middle_2_top[j0_hold, :].copy()
p2[0] *= -1

central_point_1 = (middle_1_top[i0_hold, :] + p2) / 2


# ------------------------------------------------------------
# Create filler/fillet region between both center points
# ------------------------------------------------------------
t = Plastic_thickness / 2 + distance_old/2

Filler_point_top = np.array([
    [central_point_0[0] - t, central_point_0[1] , central_point_0[2]],
    [central_point_0[0] + t, central_point_0[1] , central_point_0[2]],
    [central_point_1[0] + t, central_point_1[1] , central_point_1[2]],
    [central_point_1[0] - t, central_point_1[1] , central_point_1[2]],
], dtype=float)









# ============================================================================
# MID CONNECTOR
# ============================================================================    
    
# n_seg = Point_truss_top.shape[0] // 4 -1

# Mid_support_range = np.array([
#     np.min(Point_truss_top[:, 1]) * 1.25,
#     np.max(Point_truss_top[:, 1]) * 0.5
# ], dtype=float)

# # maximum possible number of accepted segments = n_seg
# Mid_truss = np.zeros((4, 3, n_seg), dtype=float)

# c = 0
# for k in range(n_seg):
#     point0 = Point_truss_top[4*k-4, :]

#     if point0[1] < Mid_support_range[1] and point0[1] > Mid_support_range[0]:
#         pointmid = point0.copy()
#         pointmid[0] = 0
        
#         if np.abs(point0[0])<Plastic_thickness/4: 
#             break

#         seg = np.array([
#             point0,
#             pointmid
#         ], dtype=float)

#         inner_segments = offset_curve_xy(seg,  offset_amount / 2)
#         outer_segments = offset_curve_xy(seg, -offset_amount / 2)

#         Mid_truss_band = np.vstack([
#             inner_segments,
#             outer_segments[::-1]
#         ])

#         Mid_truss[:, :, c] = Mid_truss_band
#         c = c + 1

# # keep only filled entries
# Mid_truss = Mid_truss[:, :, :c]


# Combine all into one
# Point_truss_segments_top_half = np.concatenate((Point_truss_segments_top_half, Mid_truss), axis=2)
    

# 
# Filling for stupid 0 thickness geometry



            
            
# ============================================================================
# BOTTOM BUILDER
# ============================================================================

# --------------------------------------------------------------------------
# Bottom main beam segments
# --------------------------------------------------------------------------



C = centers[2, :]
Pt1 = np.array([Bottom_support_locations[0], Boundary_corners[0, 1]], dtype=float)

etw = Pt1 / np.linalg.norm(Pt1) *0.3

(_, _, Screw_region_from_outside_to_bottom, middle_1_bottom, middle_tangent_1_bottom) = build_screw_region(
    C=C,
    Pt=Pt1,
    theta_deg=210,
    radius=Screw_surrounding_region_radius,
    plastic_thickness=Plastic_thickness,
    offset_amount=-offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight=0.1,
    end_tangent_weight_y=etw[1], # -0.3,
    end_tangent_weight_x=etw[0],
    npts=50
)

Pt2 = np.array([Bottom_support_locations[1], Boundary_corners[0, 1]], dtype=float)

# etw = Pt1 / np.linalg.norm(Pt1) *0.3

(_, _, Screw_region_from_inside_to_bottom, middle_2_bottom, middle_tangent_2_bottom) = build_screw_region(
    C=C,
    Pt=Pt2,
    theta_deg=30,
    radius=Screw_surrounding_region_radius,
    plastic_thickness=Plastic_thickness,
    offset_amount=offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight=-0.1,
    end_tangent_weight_y=etw[1],
    end_tangent_weight_x=-etw[0],
    npts=50
)

# --------------------------------------------------------------------------
# Bottom truss reinforcement
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Up to x == 0

mask = middle_2_bottom[:, 0] < 0
middle_2_bottom_clipped = middle_2_bottom[mask]
middle_1_bottom_clipped = middle_1_bottom[mask]

Point_truss_bottom_1= build_point_truss(
    middle_1_bottom_clipped,
    middle_2_bottom_clipped,
    theta_1_min_deg=35,
    theta_1_max_deg=10,
    theta_2_min_deg=35,
    theta_2_max_deg=10,
)



# Point_truss_bottom_2_1= build_point_truss(
#     middle_1_bottom_clipped,
#     middle_2_bottom_clipped,
#     theta_1_min_deg=75,
#     theta_1_max_deg=75,
#     theta_2_min_deg=75,
#     theta_2_max_deg=75,
# )

Point_truss_bottom_2_2= build_point_truss(
    middle_2_bottom_clipped,
    middle_1_bottom_clipped,
    theta_1_min_deg=75,
    theta_1_max_deg=75,
    theta_2_min_deg=75,
    theta_2_max_deg=75,
)





# --------------------------------------------------------------------------
# For the mirrored section

# mask = middle_2_bottom[:, 0] > 0

mask = (middle_2_bottom[:, 0] > 0) & (middle_2_bottom[:, 1] > -(intersection_point_fan_lip))


middle_1_bottom_clipped_to_P = middle_1_bottom[mask]

middle_1_bottom_clipped_to_P_mirrored = middle_1_bottom_clipped_to_P.copy()
middle_1_bottom_clipped_to_P_mirrored[:,0] = -middle_1_bottom_clipped_to_P_mirrored[:,0]


Point_truss_bottom_3= build_point_truss(
    middle_1_bottom_clipped_to_P[::-1],
    middle_1_bottom_clipped_to_P_mirrored[::-1],
    theta_1_min_deg=25,
    theta_1_max_deg=75,
    theta_2_min_deg=25,
    theta_2_max_deg=75,
)



# --------------------------------------------------------------------------
# Combine all and create offset

Point_truss_bottom = np.vstack([
    Point_truss_bottom_1,
    # Point_truss_bottom_2_1,
    Point_truss_bottom_2_2,
    Point_truss_bottom_3
    ])



            




n_seg = Point_truss_bottom.shape[0] // 2
Point_truss_segments_bottom_half = np.zeros((4, 3, n_seg), dtype=float)

for k in range(n_seg):
    seg = Point_truss_bottom[2*k:2*k+2, :]

    Point_truss_inner_segments = offset_curve_xy(seg, offset_amount / 2)
    Point_truss_outer_segments = offset_curve_xy(seg, -offset_amount / 2)

    Point_truss_band = np.vstack([
        Point_truss_inner_segments,
        Point_truss_outer_segments[::-1]
    ])

    Point_truss_segments_bottom_half[:, :, k] = Point_truss_band
    



  
# # ============================================================================
# # MID CONNECTOR
# # ============================================================================    
    
# n_seg = Point_truss_bottom.shape[0] // 4 -1

# Mid_support_range = np.array([
#     np.min(Point_truss_bottom[:, 1]) * 0.75,
#     np.max(Point_truss_bottom[:, 1]) * 1.5
# ], dtype=float)

# # maximum possible number of accepted segments = n_seg
# Mid_truss = np.zeros((4, 3, n_seg), dtype=float)

# c = 0
# for k in range(n_seg):
#     point0 = Point_truss_bottom[4*k-2, :]

#     if point0[1] < Mid_support_range[1] and point0[1] > Mid_support_range[0]:
#         pointmid = point0.copy()
#         pointmid[0] = 0

#         seg = np.array([
#             point0,
#             pointmid
#         ], dtype=float)

#         inner_segments = offset_curve_xy(seg,  offset_amount / 2)
#         outer_segments = offset_curve_xy(seg, -offset_amount / 2)

#         Mid_truss_band = np.vstack([
#             inner_segments,
#             outer_segments[::-1]
#         ])

#         Mid_truss[:, :, c] = Mid_truss_band
#         c = c + 1

# # keep only filled entries
# Mid_truss = Mid_truss[:, :, :c]


# # Combine all into one
# Point_truss_segments_bottom_half = np.concatenate((Point_truss_segments_bottom_half, Mid_truss), axis=2)
    
    
    
    
    
    
    
# ------------------------------------------------------------
# Find:
# 1) absolute minimum distance pair
# 2) closest pair whose distance is greater than Plastic_thickness
# ------------------------------------------------------------
distance_old = np.inf
distance_hold = np.inf

i0 = None
j0 = None

i0_hold = None
j0_hold = None

for i in range(middle_1_bottom.shape[0]):
    for j in range(middle_2_bottom.shape[0]):

        # flip x component of middle_2_bottom point
        p2 = np.array([
            -middle_2_bottom[j, 0],
             middle_2_bottom[j, 1],
             middle_2_bottom[j, 2]
        ], dtype=float)

        distance = np.linalg.norm(middle_1_bottom[i, :] - p2)

        # absolute closest pair
        if distance < distance_old:
            distance_old = distance
            i0 = i
            j0 = j

        # closest pair that is larger than 2*Plastic_thickness
        if distance > Plastic_thickness*2 and distance < distance_hold:
            distance_hold = distance
            i0_hold = i
            j0_hold = j


if i0 is None or j0 is None:
    raise RuntimeError("Could not find minimum distance pair.")

if i0_hold is None or j0_hold is None:
    raise RuntimeError("Could not find pair with distance greater than Plastic_thickness.")


# ------------------------------------------------------------
# Center point for absolute minimum
# ------------------------------------------------------------
p20 = middle_2_bottom[j0, :].copy()
p20[0] *= -1

central_point_0 = (middle_1_bottom[i0, :] + p20) / 2


# ------------------------------------------------------------
# Center point for closest distance above Plastic_thickness
# ------------------------------------------------------------
p2 = middle_2_bottom[j0_hold, :].copy()
p2[0] *= -1

central_point_1 = (middle_1_bottom[i0_hold, :] + p2) / 2


# ------------------------------------------------------------
# Create filler/fillet region between both center points
# ------------------------------------------------------------
t = Plastic_thickness / 2 + distance_old/2

Filler_point_bottom = np.array([
    [central_point_0[0] - t, central_point_0[1] , central_point_0[2]],
    [central_point_0[0] + t, central_point_0[1] , central_point_0[2]],
    [central_point_1[0] + t, central_point_1[1] , central_point_1[2]],
    [central_point_1[0] - t, central_point_1[1] , central_point_1[2]],
], dtype=float)

    
    
    
    
    
    
    
    
# ============================================================================
# ADDITIONAL ARM
# ============================================================================       
    
arm1 = np.array([
    centers[1, :],
    centers[2, :],
], dtype=float)

arm1[:, 0] = arm1[:, 0] - Screw_surrounding_region_radius

arm2 = arm1.copy()
arm2[:, 0] = arm2[:, 0] + Plastic_thickness

arm = np.vstack([
    arm1,
    arm2[::-1]
])

# make it 3D: (m,2) -> (m,3)
arm_3d = np.column_stack([arm, np.zeros(arm.shape[0])])

# make it (m,3,1)
arm_3d = arm_3d[:, :, None]

# push into existing (n,3,k) array along 3rd axis
Point_truss_segments_bottom_half = np.concatenate(
    (Point_truss_segments_bottom_half, arm_3d),
    axis=2
) 
    
    






# ============================================================================
# Cut section
# ============================================================================ 




import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Helper functions
# ============================================================
def close_curve(arr):
    """Append first point to end for plotting a closed loop."""
    return np.vstack([arr, arr[0]])


def plot_closed(ax, arr, color=None, label=None, linestyle='-', marker='o',
                linewidth=1.5, markersize=3, mirror_x=False):
    """
    Plot a closed 2D/3D point cloud using x-y columns.
    If mirror_x=True, also plot its mirror about x=0.
    """
    closed = close_curve(arr)

    ax.plot(
        closed[:, 0], closed[:, 1],
        linestyle=linestyle,
        marker=marker,
        linewidth=linewidth,
        markersize=markersize,
        color=color,
        label=label
    )

    if mirror_x:
        ax.plot(
            -closed[:, 0], closed[:, 1],
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            color=color
        )


def plot_curve_array(ax, arr3d, color=None, label=None, linestyle='-', marker='o',
                     linewidth=1.5, markersize=3, mirror_x=False):
    """
    Plot all slices of an array with shape (npts, ndim, ncurves).
    Keeps same color for all curves in the loop.
    """
    ncurves = arr3d.shape[2]

    for k in range(ncurves):
        arr = arr3d[:, :, k]
        plot_closed(
            ax, arr,
            color=color,
            label=label if k == 0 else None,
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            mirror_x=mirror_x
        )


def plot_circle(ax, center, radius, color=None, label=None, linestyle='-',
                ntheta=500):
    """Plot a circle."""
    theta = np.linspace(0, 2 * np.pi, ntheta)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)

    ax.plot(x, y, linestyle=linestyle, color=color, label=label)


def plot_segments(ax, seg3d, color=None, label=None, linestyle='-', marker='o',
                  linewidth=1.5, markersize=3, mirror_x=False):
    """
    Plot each segment from array of shape (npts, ndim, nseg).
    """
    nseg = seg3d.shape[2]

    for k in range(nseg):
        seg = seg3d[:, :, k]
        ax.plot(
            seg[:, 0], seg[:, 1],
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            color=color,
            label=label if k == 0 else None
        )

        if mirror_x:
            ax.plot(
                -seg[:, 0], seg[:, 1],
                linestyle=linestyle,
                marker=marker,
                linewidth=linewidth,
                markersize=markersize,
                color=color
            )


# ============================================================
# Plot setup
# ============================================================
fig, ax = plt.subplots(figsize=(6, 6))

# Fixed colors so each family keeps same color inside loops
color_q1 = 'C0'
color_q2 = 'C1'
color_q3 = 'C2'
color_q4 = 'C3'

color_screw_top = 'C4'
color_screw_bottom = 'C5'

color_truss_top = 'C6'
color_truss_bottom = 'C7'

color_filler_top = 'k'
color_filler_bottom = 'gray'

color_annulus_1 = 'tab:purple'
color_annulus_2 = 'tab:brown'
color_motor = 'tab:green'


# ============================================================
# 1) Plot connection zones
# ============================================================
plot_curve_array(ax, Connection_zone_Q1, color=color_q1, label='Q1')
plot_curve_array(ax, Connection_zone_Q2, color=color_q2, label='Q2')
plot_curve_array(ax, Connection_zone_Q3, color=color_q3, label='Q3')
plot_curve_array(ax, Connection_zone_Q4, color=color_q4, label='Q4')


# ============================================================
# 2) Plot annular circle boundaries
# ============================================================
# At origin
plot_circle(ax, center=np.array([0.0, 0.0]), radius=Screw_surrounding_region_radius,
            color=color_annulus_1, linestyle='--', label='Screw region outer')
plot_circle(ax, center=np.array([0.0, 0.0]), radius=Screw_surrounding_region_radius_offset,
            color=color_annulus_1, linestyle='--', label='Screw region inner')

plot_circle(ax, center=np.array([0.0, 0.0]), radius=Mount_screw_radius_offset,
            color=color_annulus_2, linestyle=':', label='Mount screw outer')
plot_circle(ax, center=np.array([0.0, 0.0]), radius=Mount_screw_radius,
            color=color_annulus_2, linestyle=':', label='Mount screw inner')

plot_circle(ax, center=np.array([0.0, 0.0]), radius=Motor_back_hole_radius,
            color=color_motor, linestyle='-', label='Motor back hole')

# At centers[1] and centers[2]
plot_circle(ax, center=centers[1, :], radius=Screw_surrounding_region_radius,
            color=color_annulus_1, linestyle='--', label='Screw region outer @ c1')
plot_circle(ax, center=centers[2, :], radius=Screw_surrounding_region_radius,
            color=color_annulus_1, linestyle='--', label='Screw region outer @ c2')


# ============================================================
# 3) Plot screw regions (top + mirrored)
# ============================================================
plot_closed(ax, Screw_region_from_inside_to_top,
            color=color_screw_top, label='Inside to top', mirror_x=True)
plot_closed(ax, Screw_region_from_outside_to_top,
            color=color_screw_top, label='Outside to top', mirror_x=True)

# ============================================================
# 4) Plot screw regions (bottom + mirrored)
# ============================================================
plot_closed(ax, Screw_region_from_outside_to_bottom,
            color=color_screw_bottom, label='Outside to bottom', mirror_x=True)
plot_closed(ax, Screw_region_from_inside_to_bottom,
            color=color_screw_bottom, label='Inside to bottom', mirror_x=True)


# ============================================================
# 5) Plot filler regions
# ============================================================
plot_closed(ax, Filler_point_top,
            color=color_filler_top, label='Filler top', mirror_x=True)

plot_closed(ax, Filler_point_bottom,
            color=color_filler_bottom, label='Filler bottom', mirror_x=True)


# ============================================================
# 6) Plot truss segments (top + mirrored)
# ============================================================
plot_segments(ax, Point_truss_segments_top_half,
              color=color_truss_top, label='Top truss', mirror_x=True)

# ============================================================
# 7) Plot truss segments (bottom + mirrored)
# ============================================================
plot_segments(ax, Point_truss_segments_bottom_half,
              color=color_truss_bottom, label='Bottom truss', mirror_x=True)


# ============================================================
# Final formatting
# ============================================================
ax.set_aspect('equal')
ax.grid(True)
ax.legend()
plt.show()
    




import cadquery as cq
import numpy as np

Radius = intersection_point_fan_lip
Fillet_radius = intersection_point_fan_lip /5

# ------------------------------------------------------------
# Create revolved cutter profile in XZ plane
# x = radius direction
# z = vertical/depth direction
# Revolve about Z axis
# ------------------------------------------------------------

R = Radius
rf = Fillet_radius
z_bottom = - 1*R


pts = np.array([
    [0,0,0],
    [0, R - rf, 0],
    [0, R, -rf],
    [0, R, z_bottom],
    [0, 0, z_bottom],
    [0,0,0],   # close loop
], dtype=float)

# Quarter circle from p1 to p2
# center at [R-rf, -rf], midpoint at 45 degrees
arc_mid = cq.Vector(
    0,
    (R - rf) + rf * np.sin(np.pi / 4),
    -rf + rf * np.cos(np.pi / 4)
)

edges = [
    cq.Edge.makeLine(cq.Vector(*pts[0, :]), cq.Vector(*pts[1, :])),
    cq.Edge.makeThreePointArc(cq.Vector(*pts[1, :]), cq.Vector(*arc_mid), cq.Vector(*pts[2, :])),
    cq.Edge.makeLine(cq.Vector(*pts[2, :]), cq.Vector(*pts[3, :])),
    cq.Edge.makeLine(cq.Vector(*pts[3, :]), cq.Vector(*pts[4, :])),
    cq.Edge.makeLine(cq.Vector(*pts[4, :]), cq.Vector(*pts[0, :])),
]

wire = cq.Wire.assembleEdges(edges)
face = cq.Face.makeFromWires(wire)

revolve_cutter = cq.Solid.revolve(
    face,
    360,
    cq.Vector(0, 0, 0),
    cq.Vector(0, 0, 1)
)
# Example cut:
# result = result.cut(revolve_cutter)

# cq.exporters.export(revolve_cutter, "revolve_cutter.step")
# print("Exported revolve_cutter.step")



# ============================================================
# Settings
# ============================================================

z_move = -0.1  # change this distance

extrude_height = 0.031 - z_move
output_step = "fan_structure_full.step"


# ============================================================
# Helpers
# ============================================================
import cadquery as cq
import numpy as np


def special_region_wire_from_pts3d(pts, tol=1e-9):
    """
    Build a closed wire with special treatment:
      1) spline from 0 to (n-1)//2
      2) line from (n-1)//2 to (n-1)//2 + 1
      3) spline from (n-1)//2 + 1 to n-1
      4) line from n-1 to 0
    """
    pts = np.asarray(pts, dtype=float)

    # remove consecutive duplicate points
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]

    # if already closed, drop repeated last point
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]

    npts = pts.shape[0]
    if npts < 4:
        raise ValueError(f"Need at least 4 distinct points, got {npts}")

    i_mid = (npts - 1) // 2
    i_next = i_mid + 1

    # piece 1: spline from 0 to i_mid
    e1_pts = [cq.Vector(*p) for p in pts[0:i_mid + 1]]
    e1 = cq.Edge.makeSpline(e1_pts)

    # piece 2: line from i_mid to i_mid+1
    e2 = cq.Edge.makeLine(cq.Vector(*pts[i_mid]), cq.Vector(*pts[i_next]))

    # piece 3: spline from i_mid+1 to n-1
    e3_pts = [cq.Vector(*p) for p in pts[i_next:]]
    e3 = cq.Edge.makeSpline(e3_pts)

    # piece 4: closing line from n-1 to 0
    e4 = cq.Edge.makeLine(cq.Vector(*pts[-1]), cq.Vector(*pts[0]))

    return cq.Wire.assembleEdges([e1, e2, e3, e4])


def normal_closed_wire_from_pts3d(pts, tol=1e-9):
    """
    Normal closed polygon wire builder for all other profiles.
    """
    pts = np.asarray(pts, dtype=float)

    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]

    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]

    if len(pts) < 3:
        raise ValueError(f"Not enough distinct points to form a wire: {len(pts)}")

    pts = np.vstack([pts, pts[0]])
    return cq.Wire.makePolygon([cq.Vector(*p) for p in pts])


def extrude_profile_with_wire_builder(pts, height, special=False):
    """
    Extrude closed profile using either the special wire builder or normal polygon wire.
    """
    if special:
        wire = special_region_wire_from_pts3d(pts)
    else:
        wire = normal_closed_wire_from_pts3d(pts)

    face = cq.Face.makeFromWires(wire)
    solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, height))
    return solid



def closed_wire_from_pts3d(pts, tol=1e-9):
    pts = np.asarray(pts, dtype=float)

    # remove consecutive duplicate points
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]

    # remove duplicate last point if already closed
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]

    # need at least 3 distinct points
    if len(pts) < 3:
        raise ValueError(f"Not enough distinct points to form a closed wire: {len(pts)}")

    # now close exactly once
    pts = np.vstack([pts, pts[0]])

    return cq.Wire.makePolygon([cq.Vector(*p) for p in pts])

def extrude_closed_profile_pts(pts, height):
    """
    Make a solid by extruding a closed planar profile defined by 3D points.
    Assumes profile lies in a plane parallel to XY.
    """
    wire = closed_wire_from_pts3d(pts)
    face = cq.Face.makeFromWires(wire)
    solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, height))
    return solid


def extrude_closed_profile_pts_2d(pts2d, height):
    """
    Make a solid by extruding a closed planar profile defined by 2D points in XY.
    """
    pts2d = np.asarray(pts2d, dtype=float)
    pts3d = np.column_stack([pts2d, np.zeros(pts2d.shape[0])])
    return extrude_closed_profile_pts(pts3d, height)





# ============================================================
# Collect solids
# ============================================================
solids = []

segment_id = []

# Screw_region_from_outside_to_top
# Screw_region_from_inside_to_top
# Screw_region_from_outside_to_bottom
# Screw_region_from_inside_to_bottom



# ------------------------------------------------------------
# 2) Extrude each top truss segment
# ------------------------------------------------------------

for k in range(Point_truss_segments_top_half.shape[2]):
    seg = Point_truss_segments_top_half[:, :, k]
    solids.append(extrude_closed_profile_pts(seg, extrude_height))
    segment_id.append(1.1)
    

# ------------------------------------------------------------
# 3) Extrude each bottom truss segment
# ------------------------------------------------------------
for k in range(Point_truss_segments_bottom_half.shape[2]):
    seg = Point_truss_segments_bottom_half[:, :, k]
    solids.append(extrude_closed_profile_pts(seg, extrude_height))
    segment_id.append(2.1)



# ============================================================
# Cut holes early, as in your original sequence
# Apply cut to all solids collected so far
# ============================================================
for idx in [1, 2]:
    cx, cy = centers[idx, 0], centers[idx, 1]

    cut_cyl = (
        cq.Workplane("XY")
        .center(float(cx), float(cy))
        .circle(Screw_surrounding_region_radius)
        .extrude(extrude_height)
    ).val()

    new_solids = []

    for s_id, solid in enumerate(solids):
        print(f"Cutting solid {s_id} for screw region {idx}")

        try:
            cut_solid = solid.cut(cut_cyl)
            volume = cut_solid.Volume()

            if volume < 1e-8:
                print(f"  Removed solid {s_id}: volume too small = {volume}")
                
                segment_id.pop(s_id)
                continue

            new_solids.append(cut_solid)

        except Exception as e:
            print(f"  Cut failed for solid {s_id}: {e}. Keeping original.")
            new_solids.append(solid)

    solids = new_solids


# ------------------------------------------------------------
# 1) Extrude the 4 screw regions with special wire treatment
# ------------------------------------------------------------
solids.append(extrude_profile_with_wire_builder(Screw_region_from_outside_to_top,    extrude_height, special=True))
segment_id.append(1.2)

solids.append(extrude_profile_with_wire_builder(Screw_region_from_inside_to_top,     extrude_height, special=True))
segment_id.append(1.2)

solids.append(extrude_profile_with_wire_builder(Screw_region_from_outside_to_bottom, extrude_height, special=True))
segment_id.append(2.2)

solids.append(extrude_profile_with_wire_builder(Screw_region_from_inside_to_bottom,  extrude_height, special=True))
segment_id.append(2.2)



# ------------------------------------------------------------
# 4.1) Central thin annulus at origin
# ------------------------------------------------------------
a1 = np.deg2rad(135)
a2 = np.deg2rad(225)

r_in = Motor_back_hole_radius
r_out = Motor_back_hole_radius + Plastic_thickness

p1_out = (r_out * np.cos(a1), r_out * np.sin(a1))
p2_out = (r_out * np.cos(a2), r_out * np.sin(a2))
p1_in  = (r_in  * np.cos(a1), r_in  * np.sin(a1))
p2_in  = (r_in  * np.cos(a2), r_in  * np.sin(a2))

outer_arc = cq.Edge.makeThreePointArc(
    cq.Vector(*p1_out, 0),
    cq.Vector(-r_out, 0, 0),   # midpoint on 180 deg
    cq.Vector(*p2_out, 0)
)

inner_arc = cq.Edge.makeThreePointArc(
    cq.Vector(*p2_in, 0),
    cq.Vector(-r_in, 0, 0),    # reversed so loop closes properly
    cq.Vector(*p1_in, 0)
)

side1 = cq.Edge.makeLine(cq.Vector(*p1_in, 0), cq.Vector(*p1_out, 0))
side2 = cq.Edge.makeLine(cq.Vector(*p2_out, 0), cq.Vector(*p2_in, 0))

wire = cq.Wire.assembleEdges([side1, outer_arc, side2, inner_arc])
face = cq.Face.makeFromWires(wire)
central_annulus = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, extrude_height))

solids.append(central_annulus)
segment_id.append(0.1)

# # ------------------------------------------------------------
# # 4.2) Central thin annulus at origin
# # ------------------------------------------------------------

filler_solid = extrude_closed_profile_pts(Filler_point_top, extrude_height)
solids.append(filler_solid)
segment_id.append(1.2)

filler_solid = extrude_closed_profile_pts(Filler_point_bottom, extrude_height)
solids.append(filler_solid)
segment_id.append(2.2)





# ------------------------------------------------------------
# 5) Two screw-surrounding thin annuli at centers[1] and centers[2]
# ------------------------------------------------------------
for idx in [1, 2]:
    cx, cy = centers[idx, 0], centers[idx, 1]

    ring = (
        cq.Workplane("XY")
        .center(float(cx), float(cy))
        .circle(Screw_surrounding_region_radius)
        .circle(Screw_surrounding_region_radius - Plastic_thickness)
        .extrude(extrude_height)
    )
    solids.append(ring.val())
    if idx ==1:
        segment_id.append(1.4)
    else:
        segment_id.append(2.4)
    

# ------------------------------------------------------------
# 6) Two mount-screw thin annuli at centers[1] and centers[2]
# ------------------------------------------------------------
for idx in [1, 2]:
    cx, cy = centers[idx, 0], centers[idx, 1]

    ring = (
        cq.Workplane("XY")
        .center(float(cx), float(cy))
        .circle(Mount_screw_radius + Plastic_thickness)
        .circle(Mount_screw_radius)
        .extrude(extrude_height)
    )
    solids.append(ring.val())
    
    if idx ==1:
        segment_id.append(1.4)
    else:
        segment_id.append(2.4)    

# ------------------------------------------------------------
# 7) Extrude each connection zone in Q2
# ------------------------------------------------------------
for k in range(Connection_zone_Q2.shape[2]):
    poly2d = Connection_zone_Q2[:, :, k]
    solids.append(extrude_closed_profile_pts_2d(poly2d, extrude_height))
    segment_id.append(1.3)

# ------------------------------------------------------------
# 8) Extrude each connection zone in Q3
# ------------------------------------------------------------
for k in range(Connection_zone_Q3.shape[2]):
    poly2d = Connection_zone_Q3[:, :, k]
    solids.append(extrude_closed_profile_pts_2d(poly2d, extrude_height))
    segment_id.append(2.3)

# ============================================================
# Create result as compound only (no fuse)
# ============================================================
result = cq.Compound.makeCompound(solids)

# ============================================================
# Move compound/solids along z
# ============================================================


moved_solids = []
for s in solids:
    moved_solids.append(
        s.translate(cq.Vector(0, 0, z_move))
    )

# ============================================================
# Cut each moved solid with revolve_cutter
# ============================================================
cut_solids = []
for i, s in enumerate(moved_solids):
    print(f"Cutting solid {i+1} / {len(moved_solids)}")
    try:
        cut_solids.append(s.cut(revolve_cutter))
    except Exception as e:
        print(f"  Cut failed for solid {i}: {e}")
        cut_solids.append(s)

# ============================================================
# Rebuild compound after move + cut
# ============================================================
def merge_solids_by_segment_id(cut_solids, segment_id):
    """
    Merge solids only when their segment_id matches.

    Returns
    -------
    merged_solids : list
        One fused body per segment_id group.
    merged_segment_id : list
        Matching IDs for merged_solids.
    """
    if len(cut_solids) != len(segment_id):
        raise ValueError(
            f"cut_solids and segment_id must have same length. "
            f"Got {len(cut_solids)} and {len(segment_id)}."
        )

    merged_solids = []
    merged_segment_id = []

    unique_ids = sorted(set(segment_id))

    for sid in unique_ids:
        group = [
            solid for solid, this_id in zip(cut_solids, segment_id)
            if this_id == sid
        ]

        if len(group) == 0:
            continue

        print(f"Merging segment_id {sid}: {len(group)} solids")

        merged = group[0]

        for i, solid in enumerate(group[1:], start=1):
            print(f"  Fusing {i+1} / {len(group)}")
            merged = merged.fuse(solid)

        merged_solids.append(merged)
        merged_segment_id.append(sid)

    return merged_solids, merged_segment_id


# ============================================================
# Merge solids only when segment_id matches
# ============================================================

# ============================================================
# Mirror each solid individually
# This preserves one-to-one mapping with segment_id
# ============================================================




def keep_biggest_piece(shape, vol_tol=1e-10):
    """
    If shape contains multiple solids, keep only the biggest-volume solid.
    """
    pieces = shape.Solids()

    if len(pieces) == 0:
        return None

    valid_pieces = [p for p in pieces if p.Volume() > vol_tol]

    if len(valid_pieces) == 0:
        return None

    biggest = max(valid_pieces, key=lambda p: p.Volume())
    return biggest


def ordered_cut_by_segment_id(solids, segment_id, vol_tol=1e-10):
    """
    For each selected solid:
        cut it by all solids with higher segment_id.

    Then keep only the biggest leftover piece for that selected solid.

    Parameters
    ----------
    solids : list
        List of CadQuery solids.
    segment_id : list or array
        Same length as solids. Defines cut priority/order.
    vol_tol : float
        Minimum volume tolerance.

    Returns
    -------
    cut_solids : list
        Solids after ordered cutting.
    cut_segment_id : list
        Matching segment IDs for remaining solids.
    """

    if len(solids) != len(segment_id):
        raise ValueError(
            f"solids and segment_id must have same length. "
            f"Got {len(solids)} solids and {len(segment_id)} segment IDs."
        )

    segment_id = np.asarray(segment_id, dtype=float)

    cut_solids = []
    cut_segment_id = []

    for selected_id, selected_solid in enumerate(solids):

        print(f"\nProcessing selected solid {selected_id}, segment_id = {segment_id[selected_id]}")

        current_solid = selected_solid

        for i, cutter_solid in enumerate(solids):

            if i == selected_id:
                continue

            if segment_id[selected_id] < segment_id[i]:

                print(
                    f"  Cutting selected solid {selected_id} "
                    f"by solid {i}: {segment_id[selected_id]} < {segment_id[i]}"
                )

                try:
                    current_solid = current_solid.cut(cutter_solid)

                    biggest_piece = keep_biggest_piece(current_solid, vol_tol=vol_tol)

                    if biggest_piece is None:
                        print(f"    Selected solid {selected_id} fully removed.")
                        current_solid = None
                        break

                    current_solid = biggest_piece

                except Exception as e:
                    print(f"    Cut failed: selected {selected_id} by cutter {i}: {e}")
                    continue

        if current_solid is not None:
            volume = current_solid.Volume()

            if volume > vol_tol:
                cut_solids.append(current_solid)
                cut_segment_id.append(segment_id[selected_id])
            else:
                print(f"  Removed selected solid {selected_id}: volume too small = {volume}")

    return cut_solids, cut_segment_id





# segment_id_floor = np.floor(segment_id).astype(int)

# cut_solids, cut_segment_id = ordered_cut_by_segment_id(
#     solids,
#     segment_id,
#     vol_tol=1e-10
# )






def merge_solids_by_segment_id(solids, segment_id):
    """
    Merge solids that have the same segment_id.
    Returns one solid per segment_id group.
    """

    if len(solids) != len(segment_id):
        raise ValueError(
            f"solids and segment_id must have same length. "
            f"Got {len(solids)} solids and {len(segment_id)} segment IDs."
        )

    segment_id = np.asarray(segment_id)

    merged_solids = []
    merged_ids = []

    unique_ids = sorted(set(segment_id))

    for sid in unique_ids:
        group = [
            solid for solid, this_id in zip(solids, segment_id)
            if this_id == sid
        ]

        if len(group) == 0:
            continue

        print(f"Merging segment_id {sid}: {len(group)} bodies")

        merged = group[0]

        for i, solid in enumerate(group[1:], start=1):
            print(f"  Fusing body {i+1} / {len(group)}")
            merged = merged.fuse(solid)

        merged_solids.append(merged)
        merged_ids.append(sid)

    return merged_solids, merged_ids


# ============================================================
# 1) Mirror solids individually
# ============================================================

mirrored_solids = []
mirrored_segment_id = []

for s, sid in zip(cut_solids, segment_id):
    mirrored_solids.append(s.mirror("YZ"))
    mirrored_segment_id.append(sid)

all_solids = cut_solids + mirrored_solids
all_segment_id = list(segment_id) + mirrored_segment_id

if len(all_solids) != len(all_segment_id):
    raise ValueError("all_solids and all_segment_id length mismatch.")


# ============================================================
# 2) Cut after mirror
# ============================================================

cut_solids_2, cut_segment_id = ordered_cut_by_segment_id(
    all_solids,
    all_segment_id,
    vol_tol=1e-10
)


# ============================================================
# 3) Merge matching segment_id groups
# ============================================================

merged_solids, merged_segment_id = merge_solids_by_segment_id(
    cut_solids_2,
    cut_segment_id
)


# ============================================================
# 4) Final compound and export
# ============================================================

result = cq.Compound.makeCompound(merged_solids)

cq.exporters.export(result, output_step)
print(f"Exported {output_step}")


sdgfsdg

def flatten_solids_with_ids(solids, segment_id):
    """
    Make sure every actual solid body has one matching segment_id.
    If one item contains multiple Solid bodies, duplicate its ID for each body.
    """
    flat_solids = []
    flat_ids = []

    if len(solids) != len(segment_id):
        raise ValueError(
            f"Before flattening: solids and segment_id length mismatch: "
            f"{len(solids)} vs {len(segment_id)}"
        )

    for s, sid in zip(solids, segment_id):
        pieces = s.Solids()

        if len(pieces) == 0:
            continue

        for p in pieces:
            flat_solids.append(p)
            flat_ids.append(sid)

    return flat_solids, flat_ids



# ------------------------------------------------------------
# Flatten before making compound / mirroring
# ------------------------------------------------------------
solids, segment_id = flatten_solids_with_ids(cut_solids, segment_id)

print("After flatten:")
print("solids:", len(solids))
print("segment_id:", len(segment_id))

# ------------------------------------------------------------
# Mirror first
# ------------------------------------------------------------
result_original = cq.Compound.makeCompound(solids)
result_mirrored = result_original.mirror("YZ")

original_solids = result_original.Solids()
mirrored_solids = result_mirrored.Solids()

# ------------------------------------------------------------
# Extend segment_id one-to-one
# ------------------------------------------------------------
all_solids = original_solids + mirrored_solids
all_segment_id = list(segment_id) + list(segment_id)

print("Original solids:", len(original_solids))
print("Mirrored solids:", len(mirrored_solids))
print("All solids:", len(all_solids))
print("All segment IDs:", len(all_segment_id))

if len(all_solids) != len(all_segment_id):
    raise ValueError("all_solids and all_segment_id length mismatch.")

# ------------------------------------------------------------
# Cut after mirror
# ------------------------------------------------------------
cut_solids, cut_segment_id = ordered_cut_by_segment_id(
    all_solids,
    all_segment_id,
    vol_tol=1e-10
)

# ------------------------------------------------------------
# Merge after cutting using cut_segment_id
# ------------------------------------------------------------
merged_solids, merged_segment_id = merge_solids_by_segment_id(
    cut_solids,
    cut_segment_id
)

# ------------------------------------------------------------
# Final compound
# ------------------------------------------------------------
result = cq.Compound.makeCompound(merged_solids)

cq.exporters.export(result, output_step)
print(f"Exported {output_step}")

asdas

# Optional: if you want 1.1, 1.3, 1.5 grouped as 1
# segment_id = np.floor(segment_id).astype(int)

# Step 1: merge only matching segment_id groups
# merged_solids, merged_segment_id = merge_solids_by_segment_id(
#     cut_solids,
#     segment_id
# )

# Step 2: create compound from merged groups
result = cq.Compound.makeCompound(merged_solids)

# Step 3: mirror
mirrored = result.mirror("YZ")

# Step 4A: keep original + mirrored together
result = cq.Compound.makeCompound([
    result,
    mirrored
])

cq.exporters.export(result, output_step)
print(f"Exported {output_step}")

asdasd

# ============================================================
# Merge all solids in the combined result
# ============================================================
all_solids = result.Solids()

if len(all_solids) == 0:
    raise RuntimeError("No solids found to merge.")

merged = all_solids[0]

for i, solid in enumerate(all_solids[1:], start=1):
    print(f"Merging solid {i+1} / {len(all_solids)}")
    merged = merged.fuse(solid)

result = merged


# ============================================================
# Export STEP
# ============================================================
cq.exporters.export(result, output_step)
print(f"Exported {output_step}")
    






# # Merge/fuse all solids into one body
# all_solids = result.Solids()

# if len(all_solids) == 0:
#     raise RuntimeError("No solids found to merge.")

# merged = all_solids[0]

# for i, s in enumerate(all_solids[1:], start=1):
#     print(f"Merging body {i+1} / {len(all_solids)}")
#     merged = merged.fuse(s)

# result = merged

# cq.exporters.export(result, output_step)
# print(f"Exported {output_step}")
