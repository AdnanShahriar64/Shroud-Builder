# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:48:24 2026

@author: adnan.shahriar
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 10:58:12 2026

@author: adnan.shahriar
"""
"""
Fan Shroud Geometry Generator
=============================
Builds a 3D lofted shroud that transitions from a rectangular boundary
(sized like a coil / heat-exchanger face) down to a circular fan inlet lip.

Method overview:
  1. Sweep a ray around the fan axis (theta from 0 to 2*pi).
  2. At each theta, find where that ray hits the rectangular boundary.
  3. Connect that boundary point to the circular fan lip with a 3D Hermite
     curve (tunable tangent "powers" control how the surface flares).
  4. Offset the curve inward by the plastic thickness, join outer and inner
     curves with a fillet at the lip to form a closed cross-section loop.
  5. Stack all loops -> curve_set, ready for lofting into a solid (CadQuery).
  6. Finally, un-zip each closed loop back into two aligned open curves:
     the OUTER skin and the INNER skin of the plastic wall.

Coordinate convention:
  - Fan axis is z. The boundary rectangle lies (nominally) in the xy-plane.
  - Cross-section curves are built in a rotated frame where the sweep ray
    is aligned with +y, then rotated back into the global frame.
"""

import numpy as np

from Fan_STL_Processor import Fan_STL_Processor
from Coil_STL_Processor import Coil_STL_Processor


from BoundaryRotationIntersection import intersection_finder
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *
from Plotter import *
from CadQuery_CAD_File_generator import *

# %% Shroud builder

# =====================================================================
# Tunable parameters
# =====================================================================
GenerateStepFile = 0                # 1 = export a STEP file, 0 = skip
output_step = "Test.step"           # Output filename for the STEP export
Revolution_resolution = 1000        # Number of theta stations around the fan axis
Spline_resolution = 25             # Points per Hermite curve (per wall, per station)
plastic_thickness = 0.00254         # Shroud wall thickness [m] (0.1 in)
Unit_by_mm = 1000                   # Scale factor: meters -> millimeters for CAD export

def one_cycle_bump(theta, th_start, th_end, amp):
    """One full sine cycle inside [th_start, th_end], smoothly
    faded to zero value AND zero slope at both edges (C1)."""
    if theta <= th_start or theta >= th_end:
        return 0.0
    t = (theta - th_start) / (th_end - th_start)   # 0..1 across the window
    envelope = np.sin(np.pi * t)**2                # Hann window
    return amp * np.sin(2*np.pi * t) * envelope
# ---------------------------------------------------------------------
# Tangent-magnitude ("power") functions.
#
# These control the Hermite curve end tangents as a function of theta,
# i.e. how aggressively the shroud surface flares at the boundary end
# and at the fan-lip end. Making them theta-dependent lets the shroud
# behave differently on different sides (e.g. the bottom near the coil).
# ---------------------------------------------------------------------

def boundary_tangent_power(theta,theta_corners):
    """z-direction tangent magnitude at the BOUNDARY end of the curve.

    base:  minimum flare applied at every theta.
    Local: extra flare that peaks near theta = 0 and pi (cos(2*theta) > 0),
           clipped to be non-negative so it only ever ADDS to the base.
    """
    # boundary_tangent_power = 0.5/2/2      # (older value kept for reference)
    base = 0.5/2
    amp = base * 0

    # --- Experiments: locally boost flare on the bottom side (disabled) ---
    # if theta > np.pi - 14*np.pi/180 and theta < np.pi - 7*np.pi/180:
    #     amp = amp * 10
    # if theta > np.pi + 7*np.pi/180 and theta < np.pi + 14*np.pi/180:
    #     amp = amp * 10

    Local = amp * np.sin(theta/2)   # alternative: np.maximum(amp * np.sin(2*theta), 0)
    # Local = np.maximum(Local, 0)    # keep only the positive lobes
    
    power = base + Local*0
    
    return power


def shroud_lip_tangent_power(theta,theta_corners):
    
    """z-direction tangent magnitude at the FAN-LIP end of the curve.

    Negative values is tangent to lip outward.
    """
    base = -0.25/2/1.5
    amp = base*3

    # --- Experiment: stronger pull on the bottom side (disabled) ---
    # if theta > -7*np.pi/180 and theta < 7*np.pi/180:
    #     amp = amp * 10
    
    
    """This will add the cup for water suction"""
    Local2 = 0
    # if theta >theta_corners[1] and theta<theta_corners[2]:
    #     amp2 = amp*0.5
    #     phy2 = 10*np.pi/180
    #     Local2 = -amp2 * np.sin(4*theta+phy2)
    #     # Local2 = np.minimum(Local2, 0)
        
    Local2 = one_cycle_bump(theta, theta_corners[1], theta_corners[2], amp*0.5)
    
    if Local2>0:
        Local2 = 2*Local2
        
        
    """This will add the cup for water suction"""
    Local3 = 0
    if theta >(180+90)*np.pi/180 and theta<(180*2)*np.pi/180:
        amp3 = amp*0.5
        phy3 = -(180+90)*np.pi/180
        Local3 = -amp3 * np.sin(4*theta+phy3)
        Local3 = np.minimum(Local3, 0)        
        
        
        
    Local = np.minimum(amp * np.cos(2*theta), 0)  # keep only negative lobes
    # Local = amp * np.cos(2*theta)
    
    power = base + Local*0 +Local2*0 + Local3*0
    
    return power


def boundary_tangent_power_y(theta, theta_corners):

    """Add extra """
    
    base = 0.1

    if theta >= theta_corners[0] and theta <= theta_corners[1]:
        base = 0.1   
        
    return base


# zmax_assigned = shroud_lip_distance_from_coil_plate + 0.072   # (unused reference)


# =====================================================================
# Fan parameters
# =====================================================================

Name = "Fan_reconfigured.STL"
Results = Fan_STL_Processor(Name)
Scaled_results = [value /Unit_by_mm for value in Results[:-1]]
(Fan_blade_max_radius,
 Fan_depth_from_lesding_edge_upto_sling_ring_included,
 Fan_depth_from_sling_ring_to_trailing_edge,
 Fan_depth,
 Sling_ring_radius,
 Sling_ring_length,
 Vertices_from_STL) = Scaled_results
mesh = Results[-1]



fan_radius = Fan_blade_max_radius # 0.16795                        # Fan blade-tip radius [m]
fan_minimum_clerance = 0.00254/2            # Radial gap between blade tip and lip [m]
# shroud_lip_distance_from_coil_plate = Fan_depth_from_lesding_edge_upto_sling_ring_included + 0.06227097  # Axial (z) offset of lip from boundary plane [m]
# Fan_minimum_distance_from_lip = 0.2830743     # Not used, kept as reference

shroud_lip_distance_from_coil_plate = 0

# --- Fan repositioning relative to the boundary ---
fan_angle_wrt_boundary = -20*np.pi/180*0                  # Tilt fan about y-axis [rad]

# Radius of the shroud inlet at the lip: fan tip + clearance.
# The Hermite curve at every theta terminates at this radius.
intersection_point_fan_lip = fan_radius + fan_minimum_clerance


# =====================================================================
# Boundary for the shroud's outer end (rectangle sized like the coil)
# =====================================================================
# coil_length = 0.5334        # Rectangle width  (x-extent) [m]
# coil_height = 0.381         # Rectangle height (y-extent) [m]


Name = "Outdoor_Coil.STL"
Coil_Results = Coil_STL_Processor(Name,shroud_lip_distance_from_coil_plate)
Scaled_results = [value /Unit_by_mm for value in Coil_Results[:-1]]
(coil_length,
 coil_height,
 coil_outdoor_z_location,
 coil_vertices
 ) = Scaled_results
coil_mesh = Coil_Results[-1]



Coil_offset = [50/1000*0, -0.00798477]    # Fan Center of rotation (C) distance from coil center 

# Rectangle corners, grown by the plastic thickness in y, CCW ordering.
Boundary_corners = np.array([
    [ coil_length/2, -coil_height/2, 0],
    [ coil_length/2,  coil_height/2 + plastic_thickness, 0],
    [-coil_length/2,  coil_height/2 + plastic_thickness, -0],
    [-coil_length/2, -coil_height/2, 0]
], dtype=float)

# Shift the rectangle vertically by the coil offset.
Boundary_corners[:, 0] = Boundary_corners[:, 0] - Coil_offset[0]
Boundary_corners[:, 1] = Boundary_corners[:, 1] - Coil_offset[1]


# Edge connectivity of the rectangle (corner index pairs), used by the
# ray/edge intersection finder.
Connectivity = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0]
])

# Work in the FAN's frame: translate boundary so the fan center is at
# the origin, then tilt it if the fan is not co-planar with the boundary.
Boundary_corners = Boundary_corners - [fan_center_offset_from_boundary]
Boundary_corners = clockwise_rotation_y(Boundary_corners, fan_angle_wrt_boundary)

# Optional structural port locations on the boundary (none for now).
Structure_boundaries = np.array([])


# =====================================================================
# Calculation start
# =====================================================================

# Bounding box of the boundary rectangle (informational / downstream use).
xmin, ymin, zmin = Boundary_corners.min(axis=0)
xmax, ymax, zmax = Boundary_corners.max(axis=0)

# --- Build the theta stations for the revolution sweep ---
# Uniform base distribution around the full circle (endpoint excluded so
# theta = 0 is not duplicated by theta = 2*pi).
theta_rev = np.linspace(0, 2*np.pi, Revolution_resolution, endpoint=False)

# Angle of each rectangle corner in the xy-plane, measured so that
# theta = 0 points along +y and increases clockwise (pi/2 - atan2 form).
# Corners are added as extra stations so the loft captures the sharp
# corners of the rectangle exactly instead of cutting across them.
theta_corners = np.pi/2 - np.arctan2(Boundary_corners[:, 1], Boundary_corners[:, 0])

# Same for any structural ports, if present.
if Structure_boundaries.shape[0] > 0:
    theta_structural_ports = np.pi/2 - np.arctan2(Structure_boundaries[:, 1],
                                                  Structure_boundaries[:, 0])
else:
    theta_structural_ports = np.array([])

# Wrap corner angles into [0, 2*pi) to match the base distribution.
theta_corners = np.mod(theta_corners, 2*np.pi)

theta_corners = np.sort(theta_corners)

# Merge base stations + corner angles + port angles, dedupe, and sort.
theta_rev = np.sort(np.unique(np.concatenate([theta_rev,
                                              theta_corners,
                                              theta_structural_ports])))
# theta_rev = theta_rev[0:-1]   # (disabled: would drop the last station)

# --- Allocate the cross-section container ---
# Each station's closed loop consists of:
#   outer curve (num_points) + fillet arc interior (extra_points)
#   + inner curve reversed (num_points)
# Layout: curve_set[point_index, xyz, theta_index]
num_points = Spline_resolution


fillet = 0
if fillet == 1:
    extra_points = 6
else:
    extra_points = 0
    
    
curve_set = np.zeros((num_points*2 + extra_points, 3, theta_rev.shape[0]), dtype=float)
# curve_structure = np.zeros((num_points*2+1, 3, theta_structural_ports.shape[0]), dtype=float)

kk = 0
for i, theta in enumerate(theta_rev):

    # Rotate the boundary so the current sweep ray aligns with +y.
    # All curve construction happens in this rotated frame.
    Boundary_corners_rotated = counter_clockwise_rotation_z(Boundary_corners, theta)

    # Where does the +y ray hit the (rotated) rectangle edge?
    # This is the outer endpoint of this station's cross-section.
    intersection_point_boundary = intersection_finder(
        Boundary_corners_rotated,
        Connectivity
    )

    # --- OUTER surface curve for this station ---
    # Hermite curve from the boundary hit point down to the fan lip:
    #   end point: [x=0, y=lip radius, z=lip height]
    #   start tangent: [0, radial power, axial power]  (theta-dependent)
    #   end tangent:   [0, 0, lip axial power]         (theta-dependent)
    
    p0 = intersection_point_boundary
    p1 = np.array([0, intersection_point_fan_lip, shroud_lip_distance_from_coil_plate])
    m0 = np.array([0, boundary_tangent_power_y(theta,theta_corners), boundary_tangent_power(theta,theta_corners)])
    m1 = np.array([0, 0, shroud_lip_tangent_power(theta,theta_corners)])
    
    curve_rotated_outer = hermite_curve_3d(
        p0, p1, m0, m1,num_points
    )

    # Flatten the curve to morph into the coil domain 
    # (large tangents can make the Hermite curve bulge outside the rectangle).
    for nn in range(curve_rotated_outer.shape[0]):
        if curve_rotated_outer[nn, 1] > intersection_point_boundary[1]:
            curve_rotated_outer[nn, 1] = intersection_point_boundary[1]
        if curve_rotated_outer[nn, 0] > intersection_point_boundary[0]:
            curve_rotated_outer[nn, 0] = intersection_point_boundary[0]

    # --- INNER surface curve: offset the outer curve by the wall thickness ---
    # Offset happens in the yz-plane (normal to the curve within the
    # cross-section plane).
    curve_rotated_inner = offset_curve_yz(curve_rotated_outer, plastic_thickness)

    # Pin the inner curve's first/last z to match the outer curve so both
    # walls start and end at the same axial heights (flush edges).
    curve_rotated_inner[0, 2] = curve_rotated_outer[0, 2]
    curve_rotated_inner[-1, 2] = curve_rotated_outer[-1, 2]

    # --- Fillet: round the free edge at the fan lip ---
    # Semicircular cap of radius = half the wall thickness connecting the
    # outer curve's end to the inner curve's end.

    fillet_radius = plastic_thickness / 2
    fillet_pts = circular_fillet_yz(
            curve_rotated_outer[-1],
            curve_rotated_inner[-1],
            radius=fillet_radius,
            npts=extra_points + 2
    )     

    if fillet == 1:
        # --- Assemble the closed cross-section loop ---
        # Path: down the outer wall -> around the lip fillet -> back up the
        # inner wall (reversed so the loop is continuous).
        complete_loop = np.vstack([
            curve_rotated_outer,
            fillet_pts[1:-1],           # drop endpoints already on the two curves
            curve_rotated_inner[::-1],
        ])
    else:
        # --- Assemble the closed cross-section loop ---
        # Path: down the outer wall -> around the lip fillet -> back up the
        # inner wall (reversed so the loop is continuous).
        complete_loop = np.vstack([
            curve_rotated_outer,
            curve_rotated_inner[::-1],
        ])
    
    

    # --- Rotate the section back into the global frame ---
    # Undo the sweep rotation, undo the fan tilt, restore the fan offset.
    curve = clockwise_rotation_z(complete_loop, theta)
    curve = clockwise_rotation_y(curve, -fan_angle_wrt_boundary) + [fan_center_offset_from_boundary]

    # Store this station's loop.
    curve_set[:, :, i] = curve

# --- Optional diagnostics / export (disabled) ---
# plot_curve_set(curve_structure, theta_structural_ports)
# z_max_all = curve_set[:, 2, :].max()
# print(f"Max z:", z_max_all - shroud_lip_distance_from_coil_plate)
# Shroud_solids = Solid_profile_generator_shroud(curve_set,
#     output_step="loft_output_piecewise_merged.step", merged=1)


# =====================================================================
# Restructure: split each closed loop into OUTER and INNER skins
# =====================================================================
# Each loop in curve_set runs: outer wall -> fillet -> inner wall (reversed).
# Walking the loop forward from index 0 traverses the OUTER skin;
# walking it backward from the last index traverses the INNER skin, and
# because the inner curve was stored reversed, reading it back-to-front
# restores its natural direction (boundary -> lip). The two halves meet
# at the fillet apex.
#
# Result: two point-matched surface grids with layout
#   curve_set_restructured[theta_index, xyz, point_index]
# where restructured1[k, :, i] and restructured2[k, :, i] are a pair of
# points directly across the wall thickness from each other.

# curve_set shape = (n_points, 3, n_theta)
n_points, n_dim, n_theta = curve_set.shape
n_half = n_points // 2      # points per skin (half of the closed loop)

curve_set_restructured1 = np.zeros((n_theta, 3, n_half), dtype=float)  # OUTER skin
curve_set_restructured2 = np.zeros((n_theta, 3, n_half), dtype=float)  # INNER skin

for i in range(n_half):
    for k in range(n_theta):
        Point1 = curve_set[i, :, k]                 # forward from start: outer wall
        Point2 = curve_set[n_points - 1 - i, :, k]  # backward from end: inner wall
        curve_set_restructured1[k, :, i] = Point1
        curve_set_restructured2[k, :, i] = Point2



plot_curve_set(curve_set, theta_rev)


Shroud_solids = loft_between_two_restructured_sets(
    curve_set_restructured1 * Unit_by_mm,
    curve_set_restructured2 * Unit_by_mm,
)


cq.exporters.export(Shroud_solids, "Shroud.step")

asdasd


# %% # ============================================================================
# Shroud Structure builder
# ============================================================================


from ShroudFanStructure_specific_helpers import *


# ============================================================================
# MAIN DIMENSIONS / PARAMETERS
# ============================================================================

Motor_mount_radius = 0.06348949
Motor_back_hole_radius = 0.05149949
Mount_screw_radius = 0.00305193
Plastic_thickness = 0.00254

Number_of_supporting_arms_inside_circle = 8

Screw_surrounding_region_radius = Motor_mount_radius - Motor_back_hole_radius  # 0.0125

Bottom_support_locations = np.array([-0.02125*1.5, -0.0113], dtype=float)
# Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness
Bottom_support_locations[1] = Bottom_support_locations[0]*-1 #- Plastic_thickness*0.95


Bottom_support_locations = np.array([-0.01124*1.5, -0.0113], dtype=float)
# Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness
Bottom_support_locations[1] = Bottom_support_locations[0]*-1 #- Plastic_thickness*0.95


Top_support_locations = np.array([-0.01124, 0 - Plastic_thickness / 2], dtype=float)
Top_support_locations[1] = -Top_support_locations[0]

offset_amount = Plastic_thickness

Screw_surrounding_region_radius_offset = Screw_surrounding_region_radius - offset_amount
Mount_screw_radius_offset = Mount_screw_radius + offset_amount


Structure_thickness = 0.031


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




# ============================================================================
# TOP BUILDER
# ============================================================================

# --------------------------------------------------------------------------
# Top main beam segments
# --------------------------------------------------------------------------
C = centers[1, :]
Pt01 = np.array([Top_support_locations[0], Boundary_corners[1, 1]*0.9995], dtype=float)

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

Pt02 = np.array([Top_support_locations[1], Boundary_corners[1, 1]*0.9995], dtype=float)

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
#     np.min(Point_truss_top[:, 1]) * 1,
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


# # Combine all into one
# Point_truss_segments_top_half = np.concatenate((Point_truss_segments_top_half, Mid_truss), axis=2)
    

# # 
# # Filling for stupid 0 thickness geometry


            
            
# ============================================================================
# BOTTOM BUILDER
# ============================================================================

# --------------------------------------------------------------------------
# Bottom main beam segments
# --------------------------------------------------------------------------



C = centers[2, :]
Pt1 = np.array([Bottom_support_locations[0], Boundary_corners[0, 1] * 0.99995], dtype=float)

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

Pt2 = np.array([Bottom_support_locations[1], Boundary_corners[0, 1]* 0.99995], dtype=float)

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

mask = (middle_2_bottom[:, 0] > 0) & (middle_2_bottom[:, 1] > -(intersection_point_fan_lip-Plastic_thickness/2))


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
    
n_seg = Point_truss_bottom.shape[0] // 4 -1

Mid_support_range = np.array([
    np.min(Point_truss_bottom[:, 1]) * 0.5,
    np.max(Point_truss_bottom[:, 1]) * 1.5
], dtype=float)

# maximum possible number of accepted segments = n_seg
Mid_truss = np.zeros((4, 3, n_seg), dtype=float)

c = 0
for k in range(n_seg):
    point0 = Point_truss_bottom[4*k-2, :]

    if point0[1] < Mid_support_range[1] and point0[1] > Mid_support_range[0] and point0[0]<0:
        pointmid = point0.copy()
        pointmid[0] = 0

        seg = np.array([
            point0,
            pointmid
        ], dtype=float)

        inner_segments = offset_curve_xy(seg,  offset_amount / 2)
        outer_segments = offset_curve_xy(seg, -offset_amount / 2)

        Mid_truss_band = np.vstack([
            inner_segments,
            outer_segments[::-1]
        ])

        Mid_truss[:, :, c] = Mid_truss_band
        c = c + 1

# keep only filled entries
Mid_truss = Mid_truss[:, :, :c]


# Combine all into one
Point_truss_segments_bottom_half = np.concatenate((Point_truss_segments_bottom_half, Mid_truss), axis=2)
    

    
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
# Make C cross section 
# ============================================================================       

Fillet_radius = intersection_point_fan_lip/10


middle_2_bottom_clipped_to_x0 = middle_2_bottom.copy()
middle_2_bottom_clipped_to_x0[middle_2_bottom_clipped_to_x0[:, 0] > 0, 0] = 0

mask = middle_2_bottom_clipped_to_x0[:, 1] > -(intersection_point_fan_lip + Fillet_radius)
middle_2_bottom_clipped_to_x0 = middle_2_bottom_clipped_to_x0[mask]
middle_1_bottom_clipped = middle_1_bottom[mask]

mask = middle_2_bottom_clipped_to_x0[:, 1] < -(Motor_back_hole_radius*1.5)
middle_2_bottom_clipped_to_x0 = middle_2_bottom_clipped_to_x0[mask]
middle_1_bottom_clipped = middle_1_bottom_clipped[mask]


Bottom_c_section = np.vstack([
    middle_1_bottom_clipped[::-1],
    middle_2_bottom_clipped_to_x0
])
    


# ============================================================================


middle_2_top_clipped_to_x0 = middle_2_top.copy()
middle_2_top_clipped_to_x0[middle_2_top_clipped_to_x0[:, 0] > 0, 0] = 0

mask = middle_2_top_clipped_to_x0[:, 1] < intersection_point_fan_lip + Fillet_radius
middle_2_top_clipped_to_x0 = middle_2_top_clipped_to_x0[mask]
middle_1_top_clipped = middle_1_top[mask]


mask = middle_2_top_clipped_to_x0[:, 1] > (Motor_back_hole_radius*1.5)
middle_2_top_clipped_to_x0 = middle_2_top_clipped_to_x0[mask]
middle_1_top_clipped = middle_1_top_clipped [mask]


Top_c_section = np.vstack([
    middle_1_top_clipped[::-1],
    middle_2_top_clipped_to_x0
])


# ============================================================================
# Arm on left 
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
    


#%%

# ============================================================================
# Plotting! 
# ============================================================================ 




plot_curve_set(curve_set, theta_rev)

plot_full_geometry(Connection_zone_Q1,Connection_zone_Q2,Connection_zone_Q3,Connection_zone_Q4,centers,
Screw_surrounding_region_radius,Screw_surrounding_region_radius_offset,Mount_screw_radius,Mount_screw_radius_offset,
Motor_back_hole_radius,Screw_region_from_inside_to_top,Screw_region_from_outside_to_top,Screw_region_from_inside_to_bottom,
Screw_region_from_outside_to_bottom,Filler_point_top,Filler_point_bottom,Point_truss_segments_top_half,Point_truss_segments_bottom_half)


while True:
    choice = input("Do you want to proceed? (Y/N): ").strip().lower()

    if choice == "y":
        print("Proceeding...")
        break
    elif choice == "n":
        print("Stopping...")
        raise SystemExit
    else:
        print("Please enter Y or N.")

# Shroud_solids = loft_between_two_restructured_sets(
#     curve_set_restructured1 * Unit_by_mm,
#     curve_set_restructured2 * Unit_by_mm,
# )


# cq.exporters.export(Shroud_solids, "bounded_loft.step")

# asd
# Shroud_solids = Solid_profile_generator_shroud(curve_set,output_step = "loft_output_piecewise_merged.step", merged = 1)

Shroud_solids = loft_between_two_restructured_sets(
    curve_set_restructured1 * Unit_by_mm,
    curve_set_restructured2 * Unit_by_mm,
)




Structure_solid = generate_structure_solid(
    Screw_region_from_outside_to_top * Unit_by_mm,
    Screw_region_from_inside_to_top * Unit_by_mm,
    Screw_region_from_outside_to_bottom * Unit_by_mm,
    Screw_region_from_inside_to_bottom * Unit_by_mm,

    Point_truss_segments_top_half * Unit_by_mm,
    Point_truss_segments_bottom_half * Unit_by_mm,

    Filler_point_top * Unit_by_mm,
    Filler_point_bottom * Unit_by_mm,

    Connection_zone_Q2 * Unit_by_mm,
    Connection_zone_Q3 * Unit_by_mm,

    centers * Unit_by_mm,

    Top_c_section * Unit_by_mm,
    Bottom_c_section * Unit_by_mm,

    Motor_back_hole_radius * Unit_by_mm,
    Screw_surrounding_region_radius * Unit_by_mm,
    Mount_screw_radius * Unit_by_mm,
    Plastic_thickness * Unit_by_mm,
    Structure_thickness * Unit_by_mm,
    intersection_point_fan_lip * Unit_by_mm,
    Fillet_radius * Unit_by_mm,
)



#%%
import cadquery as cq



# cq.exporters.export(Structure_solid, "structure.step")
# print("Exported shroud_and_structure.step")
# dsgfsdf

Fan_ass_from_shroud_lip = 0.05383001 + 0.000254

structure_translate = cq.Vector(0, 0, ((shroud_lip_distance_from_coil_plate-Plastic_thickness/2 + Fan_ass_from_shroud_lip) + Fillet_radius)* Unit_by_mm)

# Move each structure solid
structure_solids_moved = [
    s.translate(structure_translate)
    for s in Structure_solid.Solids()
]
#%%

def flatten_shapes(*items):
    """Accepts Shapes, lists/tuples of Shapes (nested ok), or Workplanes,
    and returns a flat list of Shape objects."""
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out.extend(flatten_shapes(*it))
        elif isinstance(it, cq.Workplane):
            out.extend(it.vals())          # unwrap Workplane -> its shapes
        elif isinstance(it, cq.Shape):
            out.append(it)                 # Solid, Compound, Shell, ... all fine
        else:
            raise TypeError(f"Can't put a {type(it).__name__} in a compound.")
    return out

unmerged_assembly = cq.Compound.makeCompound(
    flatten_shapes(Shroud_solids, structure_solids_moved)
)
cq.exporters.export(unmerged_assembly, "shroud_and_structure.step")
print("Exported shroud_and_structure.step")


# ddsadasd


# Cut each structure solid by the shroud
# structure_solids_cut = []



# for i, s in enumerate(structure_solids_moved):
#     print(f"Cutting structure solid {i+1} / {len(structure_solids_moved)}")

#     try:
        
        
        
#         cut_s = s.cut(Shroud_solids)

#         pieces = cut_s.Solids()

#         if len(pieces) == 0:
#             print(f"  Cut removed solid {i}; skipping.")
#             continue

#         # keep only the biggest remaining piece
#         volumes = [p.Volume() for p in pieces]
#         max_idx = np.argmax(volumes)

#         biggest_piece = pieces[max_idx]

#         print(f"  Pieces after cut: {len(pieces)}")
#         print(f"  Keeping biggest piece volume: {volumes[max_idx]}")

#         structure_solids_cut.append(biggest_piece)

#     except Exception as e:
#         print(f"  Cut failed for solid {i}: {e}. Keeping original.")
#         structure_solids_cut.append(s)   
        
        
# First circular/cylindrical cut
circle_cut_radius = (fan_radius + Plastic_thickness * 2) * Unit_by_mm
circle_cut_z = (shroud_lip_distance_from_coil_plate-Plastic_thickness/4) * Unit_by_mm
cutter_height = 10 * fan_radius * Unit_by_mm

# Create cylinder cutter as a Solid, not Workplane
circle_cutter = (
    cq.Workplane("XY")
    .circle(circle_cut_radius)
    .extrude(-cutter_height)
    .translate((0, 0, circle_cut_z))
    .val()
)

structure_solids_cut_circle = []

for i, s in enumerate(structure_solids_moved):
    print(f"Circle-cutting structure solid {i+1} / {len(structure_solids_moved)}")

    cut_s = s.cut(circle_cutter)

    pieces = cut_s.Solids()

    if len(pieces) == 0:
        print(f"  Circle cut removed solid {i}; skipping.")
        continue

    volumes = [p.Volume() for p in pieces]
    max_idx = np.argmax(volumes)

    biggest_piece = pieces[max_idx]

    print(f"  Pieces after circle cut: {len(pieces)}")
    print(f"  Keeping biggest piece volume: {volumes[max_idx]}")

    structure_solids_cut_circle.append(biggest_piece),
    

#%%

structure_solids_cut = []

# Then your existing shroud cut
for i, s in enumerate(structure_solids_cut_circle):
    print(f"Cutting structure solid {i+1} / {len(structure_solids_cut_circle)}")

    cut_s = s.cut(Shroud_solids)

    pieces = cut_s.Solids()

    if len(pieces) == 0:
        print(f"  Cut removed solid {i}; skipping.")
        continue

    volumes = [p.Volume() for p in pieces]
    max_idx = np.argmax(volumes)

    biggest_piece = pieces[max_idx]

    print(f"  Pieces after cut: {len(pieces)}")
    print(f"  Keeping biggest piece volume: {volumes[max_idx]}")

    structure_solids_cut.append(biggest_piece)

        
#%%


def flatten_shapes(*items):
    """Accepts Shapes, lists/tuples of Shapes (nested ok), or Workplanes,
    and returns a flat list of Shape objects."""
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out.extend(flatten_shapes(*it))
        elif isinstance(it, cq.Workplane):
            out.extend(it.vals())          # unwrap Workplane -> its shapes
        elif isinstance(it, cq.Shape):
            out.append(it)                 # Solid, Compound, Shell, ... all fine
        else:
            raise TypeError(f"Can't put a {type(it).__name__} in a compound.")
    return out

unmerged_assembly = cq.Compound.makeCompound(
    flatten_shapes(Shroud_solids, structure_solids_cut)
)
cq.exporters.export(unmerged_assembly, "shroud_and_structure.step")
print("Exported shroud_and_structure.step")




#%%

# # Keep shroud and cut structure unmerged
# unmerged_assembly = cq.Compound.makeCompound([
#     Shroud_solids,
#     cq.Compound.makeCompound(structure_solids_cut),
# ])

# cq.exporters.export(unmerged_assembly, "shroud_and_structure.step")
# print("Exported shroud_and_structure.step")

# Merge the two bodies
structure_body = cq.Compound.makeCompound(structure_solids_cut)
merged_assembly = Shroud_solids.fuse(structure_body)




cq.exporters.export(merged_assembly, "shroud_and_structure.step")
print("Exported shroud_and_structure.step")