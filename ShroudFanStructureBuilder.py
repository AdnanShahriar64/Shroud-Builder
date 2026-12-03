# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 10:41:07 2026

@author: adnan.shahriar
"""

import numpy as np
from BoundaryRotationIntersection import intersection_finder
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *

from Plotter import *
import cadquery as cq
import numpy as np


Boundary_corners = np.array([[ 0.2667    , -0.18505523,  0.        ],
       [ 0.2667    ,  0.20102477,  0.        ],
       [-0.2667    ,  0.20102477,  0.        ],
       [-0.2667    , -0.18505523,  0.        ]])


import numpy as np

def circular_pattern(points, n, center=(0.0, 0.0), start_angle=0.0):
    """
    Create n circular-pattern copies of a 2D point set.

    Returns shape: (m, 2, n)

    points: (m, 2) array
    n: number of repeated segments
    center: rotation center
    start_angle: initial angular offset in radians
    """
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)

    m = points.shape[0]
    patterned = np.zeros((m, 2, n), dtype=float)

    for i in range(n):
        theta = start_angle + 2*np.pi*i/n

        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        rotated = (points - center) @ R.T + center
        patterned[:, :, i] = rotated

    return patterned



Motor_mount_radius = 0.06348949

Motor_back_hole_radius = 0.05149949

Mount_screw_radius = 0.00305193


Plastic_thickness = 0.00254


Screw_surrounding_region_radius = Motor_mount_radius - Motor_back_hole_radius # 0.0125


Bottom_support_locations = np.array([-0.02125, -0.0113])
Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness


Top_support_locations = np.array([-0.01124, 0 - Plastic_thickness/2])



# 4 circles of radius Screw_surrounding_region_radius and center on Motor_mount_radius
# Offset them 
# 4 circles of radius Mount_screw_radius and center on Motor_mount_radius
# Offset them
# Make n links between these 2 offsetted circles and offset them
# Extrude all offsetedd regions


# -----------------------------
# helper
# -----------------------------
def circle_points(center, radius, n=80):
    ang = np.linspace(0, 2*np.pi, n, endpoint=False)
    x = center[0] + radius * np.cos(ang)
    y = center[1] + radius * np.sin(ang)
    return np.column_stack([x, y])

def closed_wire_from_pts(pts):
    pts = np.asarray(pts, dtype=float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    return cq.Wire.makePolygon([cq.Vector(float(x), float(y), 0.0) for x, y in pts])

# -----------------------------
# 4 centers equally spaced on circle of radius Motor_mount_radius
# -----------------------------
angles4 = np.deg2rad([45, 135, 225, 315])
centers = np.column_stack([
    Motor_mount_radius * np.cos(angles4),
    Motor_mount_radius * np.sin(angles4)
])


offset_amount = Plastic_thickness


Screw_surrounding_region_radius_offset = Screw_surrounding_region_radius - offset_amount

Mount_screw_radius_offset = Mount_screw_radius + offset_amount



# 1) screw surrounding circle, then offset
r1_for_link = Screw_surrounding_region_radius - offset_amount/2

# 2) motor back hole circle, then offset
r2_for_link = Mount_screw_radius + offset_amount/2

One_link = np.array([
                    [r2_for_link,  offset_amount/2],
                    [r1_for_link,  offset_amount/2],
                    [r1_for_link, -offset_amount/2],
                    [r2_for_link, -offset_amount/2]], 
                    dtype = float
                    )





n = 5

# All_links = circular_pattern(One_link, n)


Connection_zone_Q1 = circular_pattern(One_link, n) + centers[0, :][None, :, None]
Connection_zone_Q2 = circular_pattern(One_link, n) + centers[1, :][None, :, None]
Connection_zone_Q3 = circular_pattern(One_link, n) + centers[2, :][None, :, None]
Connection_zone_Q4 = circular_pattern(One_link, n) + centers[3, :][None, :, None]


def build_screw_region(C, Pt, theta_deg, radius, plastic_thickness, offset_amount,
                       start_tangent_sign, start_tangent_weight, end_tangent_weight, npts=50):
    theta = np.deg2rad(theta_deg)

    P0 = C + (radius - plastic_thickness) * np.array([np.cos(theta), np.sin(theta)])

    r = (P0 - C) / np.linalg.norm(P0 - C)
    T0 = np.array([-r[1], r[0]]) * start_tangent_weight

    P03d = np.array([P0[0], P0[1], 0.0], dtype=float)
    Pt3d = np.array([Pt[0], Pt[1], 0.0], dtype=float)

    outer = hermite_curve_3d(
        P03d,
        Pt3d,
        [start_tangent_sign * T0[0], start_tangent_sign * T0[1], 0.0],
        [0.0, end_tangent_weight, 0.0],
        npts
    )

    inner = offset_curve_xy(outer, offset_amount)

    region = np.vstack([
        outer,
        inner[::-1]
    ])

    middle = (outer + inner) / 2
    
    middle = middle[np.argsort(-middle[:, 1])]
    
    

    def curve_tangent_fdm(curve):
        """
        Finite-difference tangent for an Nx3 curve.
        Returns an Nx3 array of unit tangents.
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

    # angle of tangent in xy plane
    # middle_angle_rad = np.arctan2(middle_tangent[:, 1], middle_tangent[:, 0])
    # middle_angle_rad = np.mod(middle_angle_rad, 2*np.pi)
    # middle_angle_deg = np.rad2deg(middle_angle_rad)
    
    # middle_angle_deg = np.rad2deg(middle_angle_rad)
    
    

    return outer, inner, region, middle, middle_tangent






def build_point_truss(
    middle_1,
    middle_2,
    middle_tangent_1,
    middle_tangent_2,
    theta_inside_min_deg = 45,
    theta_inside_max_deg = 45,
    theta_outside_min_deg = 90.0,
    theta_outside_max_deg = 135.0
):
    """
    Build zig-zag/truss connection points between two middle curves.

    Inputs
    ------
    middle_1, middle_2 : (N,3) arrays
    middle_tangent_1, middle_tangent_2 : (N,3) arrays

    Returns
    -------
    Point_truss : list of ndarray shape (3,)
    idx1, idx2 : reversed point arrays
    idx1_tangent, idx2_tangent : reversed tangent arrays
    """

    # search order: top to bottom by y
    idx1 = middle_1[::-1].copy()
    idx1_tangent = middle_tangent_1[::-1].copy()

    idx2 = middle_2[::-1].copy()
    idx2_tangent = middle_tangent_2[::-1].copy()

    Point_truss = []

    if np.max(idx1_tangent[:, 1]) > 0:
        idx1_tangent[:, 1] = -idx1_tangent[:, 1]

    if np.max(idx2_tangent[:, 1]) > 0:
        idx2_tangent[:, 1] = -idx2_tangent[:, 1]

    ymax = np.max(middle_1[:, 1])
    ymin = np.min(middle_1[:, 1])


    m_outside = (theta_outside_max_deg - theta_outside_min_deg) / (ymax - ymin)
    c_outside = theta_outside_max_deg - m_outside * ymax
    
    
    m_inside = (theta_inside_max_deg - theta_inside_min_deg) / (ymax - ymin)
    c_inside = theta_inside_max_deg - m_inside * ymax    
        
    

    c = 0
    FP = 0

    while idx1[FP, 1] < np.max(idx1[:, 1]):

        if c % 2 == 0:
            P = idx1[FP, :]
            tangent_target = idx1_tangent[FP, :]
            theta_target = np.deg2rad(c_outside + m_outside * P[1])
            CV = middle_2.copy()

        else:
            P = idx2[FP, :]
            tangent_target = -idx2_tangent[FP, :]
            theta_target = np.deg2rad(c_inside + m_inside * P[1])
            CV = middle_1.copy()

        FP_previous = FP

        dp = np.zeros(CV.shape[0])

        for jj in range(CV.shape[0]):

            P2 = CV[jj, :]

            Vector = P2 - P
            nrm = np.linalg.norm(Vector)

            if nrm < 1e-12:
                dp[jj] = np.inf
                continue

            Vector = Vector / nrm

            dp[jj] = abs(np.dot(tangent_target, Vector) - np.cos(theta_target))

        index = np.argmin(dp)
        FP = CV.shape[0] - index - 1

        P2S = CV[index]
        Point_truss.append(P.copy())
        Point_truss.append(P2S.copy())

        c = c + 1

        if c > idx1.shape[0]:
            print("Unable to create. Change theta requirements")
            break
        
    Point_truss = np.array(Point_truss,dtype=float)

    return Point_truss, idx1, idx2, idx1_tangent, idx2_tangent




# -------------------------------------------------------------
# Top builder
# -------------------------------------------------------------

# -------------------------------------------------------------
# Get the main beam segments

C = centers[1, :]
Pt = np.array([Top_support_locations[0], Boundary_corners[1, 1]], dtype=float)

# Outside
(_,_,Screw_region_from_outside_to_top, middle_1_top, middle_tangent_1_top) = build_screw_region(
    C=C,
    Pt=Pt,
    theta_deg=135,
    radius=Screw_surrounding_region_radius,
    plastic_thickness=Plastic_thickness,
    offset_amount=offset_amount,
    start_tangent_sign=-1.0,
    start_tangent_weight =0.15,
    end_tangent_weight = 0.45,
    npts=50
)

# Inside
Pt = np.array([Top_support_locations[1], Boundary_corners[1, 1]], dtype=float)

(_,_,Screw_region_from_inside_to_top, middle_2_top, middle_tangent_2_top) = build_screw_region(
    C=C,
    Pt=Pt,
    theta_deg=-45,
    radius=Screw_surrounding_region_radius-2*Plastic_thickness,
    plastic_thickness=-Plastic_thickness,
    offset_amount=-offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight =0.15,
    end_tangent_weight =0.5,
    npts=50
)



# -------------------------------------------------------------
# Reinforce beam segments with braces
Point_truss_top, _, _, _, _ = build_point_truss(
    middle_2_top,
    middle_1_top,
    middle_tangent_2_top,
    middle_tangent_1_top,
    theta_inside_min_deg = 55,
    theta_inside_max_deg = 0,
    theta_outside_min_deg = 110.0,
    theta_outside_max_deg = 135.0
)

n_seg = Point_truss_top.shape[0] - 1
Point_truss_segments_top_half = np.zeros((4, 3, n_seg), dtype=float)

for k in range(n_seg):
    seg = Point_truss_top[k:k+2, :]   # point k to point k+1

    Point_truss_inner_segments = offset_curve_xy(seg,  offset_amount/2)
    Point_truss_outer_segments = offset_curve_xy(seg, -offset_amount/2)

    Point_truss_band = np.vstack([
        Point_truss_inner_segments,
        Point_truss_outer_segments[::-1]
    ])

    Point_truss_segments_top_half[:, :, k] = Point_truss_band

    
    
    
# -------------------------------------------------------------    
# Bottom builder    
# -------------------------------------------------------------
    
# -------------------------------------------------------------
# Get the main beam segments
C = centers[2, :]
Pt1 = np.array([Bottom_support_locations[0], Boundary_corners[0, 1]], dtype=float)
    

# Outside
(_,_,Screw_region_from_outside_to_bottom, middle_1_bottom, middle_tangent_1_bottom
) = build_screw_region(
    C=C,
    Pt=Pt1,
    theta_deg=210,
    radius=Screw_surrounding_region_radius,
    plastic_thickness= Plastic_thickness,
    offset_amount=-offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight =0.1,
    end_tangent_weight = -0.3,
    npts=50
)
    
    
Pt2 = np.array([Bottom_support_locations[1], Boundary_corners[0, 1]], dtype=float)
    

# Inside
(_,_,Screw_region_from_inside_to_bottom, middle_2_bottom, middle_tangent_2_bottom
) = build_screw_region(
    C=C,
    Pt=Pt2,
    theta_deg=30,
    radius=Screw_surrounding_region_radius,
    plastic_thickness= Plastic_thickness,
    offset_amount=offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight =-0.1,
    end_tangent_weight = -0.35,
    npts=50
)    
    

# -------------------------------------------------------------   
# Reinforce beam segments with braces
Point_truss_bottom, _, _, _, _ = build_point_truss(
    middle_1_bottom,
    middle_2_bottom,
    middle_tangent_1_bottom,
    middle_tangent_2_bottom,
    theta_inside_min_deg = 30,
    theta_inside_max_deg = 60,
    theta_outside_min_deg=135.0,
    theta_outside_max_deg=90   
)


n_seg = Point_truss_bottom.shape[0] - 1
Point_truss_segments_bottom_half = np.zeros((4, 3, n_seg), dtype=float)

for k in range(n_seg):
    seg = Point_truss_bottom[k:k+2, :]   # point k to point k+1

    Point_truss_inner_segments = offset_curve_xy(seg,  offset_amount/2)
    Point_truss_outer_segments = offset_curve_xy(seg, -offset_amount/2)

    Point_truss_band = np.vstack([
        Point_truss_inner_segments,
        Point_truss_outer_segments[::-1]
    ])

    Point_truss_segments_bottom_half[:, :, k] = Point_truss_band    
    


# Create mirror


# Screw_region_from_outside_to_top_mirrored = Screw_region_from_outside_to_top.copy()
# Screw_region_from_outside_to_top_mirrored[:,0] = -Screw_region_from_outside_to_top_mirrored[:,0]

# Screw_region_from_inside_to_top_mirrored = Screw_region_from_inside_to_top.copy()
# Screw_region_from_inside_to_top_mirrored[:,0] = -Screw_region_from_inside_to_top_mirrored[:,0]

# Point_truss_segments_top_half_mirrored = Point_truss_segments_top_half.copy()
# Point_truss_segments_top_half_mirrored[:, 0, :] = -Point_truss_segments_top_half_mirrored[:, 0, :] 



# Screw_region_from_outside_to_bottom_mirrored = Screw_region_from_outside_to_bottom.copy()
# Screw_region_from_outside_to_bottom_mirrored[:,0] = - Screw_region_from_outside_to_bottom_mirrored[:,0]

# Screw_region_from_inside_to_bottom_mirrored = Screw_region_from_inside_to_bottom.copy()
# Screw_region_from_inside_to_bottom_mirrored[:,0] = - Screw_region_from_inside_to_bottom_mirrored[:,0]

# Point_truss_segments_bottom_half_mirrored = Point_truss_segments_bottom_half.copy()
# Point_truss_segments_bottom_half_mirrored[:, 0, :] = -Point_truss_segments_bottom_half_mirrored[:, 0, :] 

    
   
    
# import numpy as np
# import matplotlib.pyplot as plt

# # Plot only Point_truss_top
# plt.figure(figsize=(7, 7))
# plt.plot(Point_truss_bottom[:, 0], Point_truss_bottom[:, 1], '-o', linewidth=2, markersize=4)

# plt.axis('equal')
# plt.grid(True)
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('Point_truss_top')
# plt.show()    
    
    
    
# dasdas
























import matplotlib.pyplot as plt

# -----------------------------
# Plot
# -----------------------------
theta = np.linspace(0, 2 * np.pi, 500)

plt.figure(figsize=(6, 6))

# # Plot all link segments
# for link in All_links:
#     closed = np.vstack([link, link[0]])
#     plt.plot(closed[:, 0], closed[:, 1])

for k in range(Connection_zone_Q1.shape[2]):
    arr = Connection_zone_Q1[:, :, k]
    closed = np.vstack([arr, arr[0]])
    plt.plot(closed[:, 0], closed[:, 1], '-o', linewidth=1.5, markersize=3, label='Q1' if k == 0 else "")

for k in range(Connection_zone_Q2.shape[2]):
    arr = Connection_zone_Q2[:, :, k]
    closed = np.vstack([arr, arr[0]])
    plt.plot(closed[:, 0], closed[:, 1], '-o', linewidth=1.5, markersize=3, label='Q2' if k == 0 else "")

for k in range(Connection_zone_Q3.shape[2]):
    arr = Connection_zone_Q3[:, :, k]
    closed = np.vstack([arr, arr[0]])
    plt.plot(closed[:, 0], closed[:, 1], '-o', linewidth=1.5, markersize=3, label='Q3' if k == 0 else "")

for k in range(Connection_zone_Q4.shape[2]):
    arr = Connection_zone_Q4[:, :, k]
    closed = np.vstack([arr, arr[0]])
    plt.plot(closed[:, 0], closed[:, 1], '-o', linewidth=1.5, markersize=3, label='Q4' if k == 0 else "")


# -----------------------------
# Plot annular circle boundaries
# -----------------------------

# Annulus 1:
# outer radius = Screw_surrounding_region_radius
# inner radius = Screw_surrounding_region_radius - offset_amount

plt.plot(Screw_surrounding_region_radius * np.cos(theta), Screw_surrounding_region_radius * np.sin(theta), linestyle="--", label="Screw region outer")
plt.plot(Screw_surrounding_region_radius_offset * np.cos(theta), Screw_surrounding_region_radius_offset * np.sin(theta), linestyle="--", label="Screw region inner")

# Annulus 2:
# outer radius = Mount_screw_radius + offset_amount
# inner radius = Mount_screw_radius

plt.plot(Mount_screw_radius_offset * np.cos(theta), Mount_screw_radius_offset * np.sin(theta), linestyle=":", label="Mount screw outer")
plt.plot(Mount_screw_radius * np.cos(theta), Mount_screw_radius * np.sin(theta), linestyle=":", label="Mount screw inner")



plt.plot(Screw_surrounding_region_radius * np.cos(theta) + centers[1,0], Screw_surrounding_region_radius * np.sin(theta) + centers[1,1], linestyle="--", label="Screw region outer")

plt.plot(Screw_surrounding_region_radius * np.cos(theta) + centers[2,0], Screw_surrounding_region_radius * np.sin(theta) + centers[2,1], linestyle="--", label="Screw region outer")


plt.plot(Motor_back_hole_radius * np.cos(theta), Motor_back_hole_radius * np.sin(theta))




closed_inside = np.vstack([
    Screw_region_from_inside_to_top,
    Screw_region_from_inside_to_top[0]
])

closed_outside = np.vstack([
    Screw_region_from_outside_to_top,
    Screw_region_from_outside_to_top[0]
])


plt.plot(closed_inside[:, 0], closed_inside[:, 1])
plt.plot(closed_outside[:, 0], closed_outside[:, 1])


closed_outside_b = np.vstack([
    Screw_region_from_outside_to_bottom,
    Screw_region_from_outside_to_bottom[0]
])

closed_inside_b = np.vstack([
    Screw_region_from_inside_to_bottom,
    Screw_region_from_inside_to_bottom[0]
])


plt.plot(closed_outside_b[:, 0], closed_outside_b[:, 1])
plt.plot(closed_inside_b[:, 0], closed_inside_b[:, 1])



# plt.plot(outer[:, 0], outer[:, 1])
# plt.plot(inner[:, 0], inner[:, 1])


#plt.plot(P0[0], P0[1], 'ro', markersize=10) # 'ro' = red, circle marker



# Point_truss_segments shape: (4, 3, n_seg)

n_seg = Point_truss_segments_top_half.shape[2]


for k in range(n_seg):
    seg = Point_truss_segments_top_half[:, :, k]
    plt.plot(seg[:, 0], seg[:, 1], '-o', linewidth=1.5, markersize=3)
    
    
    
# Point_truss_segments shape: (4, 3, n_seg)

n_seg = Point_truss_segments_bottom_half.shape[2]
for k in range(n_seg):
    seg = Point_truss_segments_bottom_half[:, :, k]
    plt.plot(seg[:, 0], seg[:, 1], '-o', linewidth=1.5, markersize=3)    



plt.axis("equal")
plt.grid(True)
plt.legend()
plt.show()













import cadquery as cq
import numpy as np


# ============================================================
# Settings
# ============================================================
extrude_height = Plastic_thickness
output_step = "fan_structure_full.step"


# ============================================================
# Helpers
# ============================================================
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

# ------------------------------------------------------------
# 1) Extrude the 4 screw regions
# ------------------------------------------------------------
solids.append(extrude_closed_profile_pts(Screw_region_from_outside_to_top, extrude_height))
solids.append(extrude_closed_profile_pts(Screw_region_from_inside_to_top, extrude_height))
solids.append(extrude_closed_profile_pts(Screw_region_from_outside_to_bottom, extrude_height))
solids.append(extrude_closed_profile_pts(Screw_region_from_inside_to_bottom, extrude_height))

# ------------------------------------------------------------
# 2) Extrude each top truss segment
# ------------------------------------------------------------
for k in range(Point_truss_segments_top_half.shape[2]):
    seg = Point_truss_segments_top_half[:, :, k]
    solids.append(extrude_closed_profile_pts(seg, extrude_height))

# ------------------------------------------------------------
# 3) Extrude each bottom truss segment
# ------------------------------------------------------------
for k in range(Point_truss_segments_bottom_half.shape[2]):
    seg = Point_truss_segments_bottom_half[:, :, k]
    solids.append(extrude_closed_profile_pts(seg, extrude_height))

# ------------------------------------------------------------
# 4) Central thin annulus at origin
#    inner radius = Motor_back_hole_radius
#    outer radius = Motor_back_hole_radius + Plastic_thickness
# ------------------------------------------------------------
central_annulus = (
    cq.Workplane("XY")
    .circle(Motor_back_hole_radius + Plastic_thickness)
    .circle(Motor_back_hole_radius)
    .extrude(extrude_height)
)
solids.append(central_annulus.val())

# ------------------------------------------------------------
# 5) Two screw-surrounding thin annuli at centers[1] and centers[2]
#    Assumption:
#      inner = Screw_surrounding_region_radius
#      outer = Screw_surrounding_region_radius + Plastic_thickness
# ------------------------------------------------------------
for idx in [1, 2]:
    cx, cy = centers[idx, 0], centers[idx, 1]

    ring = (
        cq.Workplane("XY")
        .center(float(cx), float(cy))
        .circle(Screw_surrounding_region_radius + Plastic_thickness)
        .circle(Screw_surrounding_region_radius)
        .extrude(extrude_height)
    )
    solids.append(ring.val())

# ------------------------------------------------------------
# 6) Two mount-screw thin annuli at centers[1] and centers[2]
#    outer = Mount_screw_radius + Plastic_thickness
#    inner = Mount_screw_radius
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

# ------------------------------------------------------------
# 7) Extrude each connection zone in Q2
# ------------------------------------------------------------
for k in range(Connection_zone_Q2.shape[2]):
    poly2d = Connection_zone_Q2[:, :, k]
    solids.append(extrude_closed_profile_pts_2d(poly2d, extrude_height))

# ------------------------------------------------------------
# 8) Extrude each connection zone in Q3
# ------------------------------------------------------------
for k in range(Connection_zone_Q3.shape[2]):
    poly2d = Connection_zone_Q3[:, :, k]
    solids.append(extrude_closed_profile_pts_2d(poly2d, extrude_height))


# ============================================================
# Merge all solids
# ============================================================
result = solids[0]
for i, s in enumerate(solids[1:], start=1):
    print(f"Fusing solid {i+1} / {len(solids)}")
    result = result.fuse(s)


# ============================================================
# Extrude cut holes of radius Screw_surrounding_region_radius
# at centers[1] and centers[2]
# ============================================================
for idx in [1, 2]:
    cx, cy = centers[idx, 0], centers[idx, 1]

    cut_cyl = (
        cq.Workplane("XY")
        .center(float(cx), float(cy))
        .circle(Screw_surrounding_region_radius)
        .extrude(extrude_height)
    )

    result = result.cut(cut_cyl.val())


# ============================================================
# Mirror with respect to x = 0 plane (YZ plane)
# Then fuse mirrored copy
# ============================================================
mirrored = result.mirror("YZ")
result = result.fuse(mirrored)


# ============================================================
# Export STEP
# ============================================================
cq.exporters.export(result, output_step)
print(f"Exported {output_step}")    
    







asdas

# -----------------------------
# user choices
# -----------------------------
n_links = 8
extrude_height = Plastic_thickness
output_step = "motor_mount_structure.step"

# how much to offset the base circles



# -----------------------------
# build regions
# -----------------------------
solids = []

for idx, c in enumerate(centers):
    print(f"Building pair of offset circles {idx}")

    # 1) screw surrounding circle, then offset
    r1 = Screw_surrounding_region_radius - offset_amount

    # 2) motor back hole circle, then offset
    r2 = Mount_screw_radius + offset_amount

    # create the two disks as faces then extrude
    outer_disk = cq.Workplane("XY").center(float(c[0]), float(c[1])).circle(r1).extrude(extrude_height)
    inner_disk = cq.Workplane("XY").center(float(c[0]), float(c[1])).circle(r2).extrude(extrude_height)

    solids.append(outer_disk.val())
    solids.append(inner_disk.val())

# -----------------------------
# make n links between the two offset circles
# interpreted as radial links from r2 to r1
# -----------------------------
for idx, c in enumerate(centers):
    print(f"Building links for center {idx}")

    theta0 = np.arctan2(c[1], c[0])

    # distribute links locally around this center direction
    local_span = np.deg2rad(360)
    local_angles = np.linspace(theta0 - local_span/2, theta0 + local_span/2, n_links)

    for j, th in enumerate(local_angles):
        # point on smaller offset circle
        p_inner = np.array([
            c[0] + (Mount_screw_radius + offset_amount) * np.cos(th),
            c[1] + (Mount_screw_radius + offset_amount) * np.sin(th)
        ])

        # point on larger offset circle
        p_outer = np.array([
            c[0] + (Screw_surrounding_region_radius - offset_amount) * np.cos(th),
            c[1] + (Screw_surrounding_region_radius - offset_amount) * np.sin(th)
        ])

        # make a rectangular link centered on the line p_inner -> p_outer
        v = p_outer - p_inner
        L = np.linalg.norm(v)
        if L < 1e-12:
            continue

        e = v / L
        nrm = np.array([-e[1], e[0]])

        half_w = Plastic_thickness / 2

        p1 = p_inner + half_w * nrm
        p2 = p_outer + half_w * nrm
        p3 = p_outer - half_w * nrm
        p4 = p_inner - half_w * nrm

        link_pts = np.array([p1, p2, p3, p4, p1])

        wire = closed_wire_from_pts(link_pts)
        face = cq.Face.makeFromWires(wire)
        link_solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, extrude_height))

        solids.append(link_solid)

# -----------------------------
# combine without fuse first
# -----------------------------
result = cq.Compound.makeCompound(solids)

cq.exporters.export(result, output_step)
print(f"Exported {output_step}")