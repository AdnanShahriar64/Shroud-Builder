# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 13:47:58 2026

@author: adnan.shahriar
"""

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

import Matplot

import numpy as np

from Fan_STL_Processor import Fan_STL_Processor
from Coil_STL_Processor import Coil_STL_Processor


from BoundaryRotationIntersection import intersection_finder
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *
from Plotter import *
from Shroud_four_tag_loft import loft_between_two_restructured_sets
from Structure_Solid_CAD_file_generator import *

# %% Shroud builder

# =====================================================================
# Tunable parameters
# =====================================================================
GenerateStepFile = 0                # 1 = export a STEP file, 0 = skip
output_step = "Test.step"           # Output filename for the STEP export
Revolution_resolution = 200        # Number of theta stations around the fan axis
Spline_resolution = 20             # Points per Hermite curve (per wall, per station)
plastic_thickness = 0.00254         # Shroud wall thickness [m] (0.1 in)
Unit_by_mm = 1000                   # Scale factor: meters -> millimeters for CAD export

def one_cycle_bump(theta, th_start, th_end, amp,n_turns=2):
    """One full sine cycle inside [th_start, th_end], smoothly
    faded to zero value AND zero slope at both edges (C1)."""
    if theta <= th_start or theta >= th_end:
        return 0.0
    t = (theta - th_start) / (th_end - th_start)   # 0..1 across the window
    envelope = np.sin(np.pi * t)**2                # Hann window
    return amp * np.sin(n_turns*np.pi * t) * envelope

# ---------------------------------------------------------------------
# Tangent-magnitude ("power") functions.
#
# These control the Hermite curve end tangents as a function of theta,
# i.e. how aggressively the shroud surface flares at the boundary end
# and at the fan-lip end. Making them theta-dependent lets the shroud
# behave differently on different sides (e.g. the bottom near the coil).
# ---------------------------------------------------------------------

def tangent_power_at_coil_boundary(theta,theta_corners):
    
    power = 0
    # if theta >= theta_corners[0] and theta <= theta_corners[1]:
    #     power = one_cycle_bump(theta, theta_corners[0], theta_corners[1], 0.1,n_turns=1)
    
    
    power = one_cycle_bump(theta, theta_corners[0], (theta_corners[1] + theta_corners[2])/2, 0.1,n_turns=1)
    
    
    
    power2 = one_cycle_bump(theta, theta_corners[1], (theta_corners[1] + theta_corners[2])/2, 0.1,n_turns=1)
    
    power3 = one_cycle_bump(theta, (theta_corners[1] + theta_corners[2])/2, theta_corners[2],  0.1,n_turns=1)
    
    
    return 0.1 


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
        
    Local2 = one_cycle_bump(theta, theta_corners[2], (theta_corners[1]+theta_corners[2])/2, amp*0.5)
    
    
    
    

    power = one_cycle_bump(theta, theta_corners[2], theta_corners[3], 0.1,n_turns=1)       
    
    if Local2>0:
        Local2 = Local2
        
    Local = np.minimum(amp * np.cos(2*theta), 0)  # keep only negative lobes
    # Local = amp * np.cos(2*theta)
    
    power2 = one_cycle_bump(theta, theta_corners[1], (theta_corners[1] + theta_corners[2])/2, 0.1,n_turns=1)
    
    power3 = one_cycle_bump(theta, (theta_corners[1] + theta_corners[2])/2, theta_corners[2],  0.1,n_turns=1)    
    
    
    power = base*2 + Local*0 +Local2*2*0
    
    return -0.25 #- power2 - power3

def tangent_power_at_coil_boundary_y(theta, theta_corners):

    """Add extra """
    
    power = one_cycle_bump(theta, (theta_corners[1] + theta_corners[2])/2, 2*np.pi, 0.1,n_turns=1) 
    
    power = one_cycle_bump(theta, theta_corners[1], theta_corners[2], 0.1,n_turns=1)  
    
    return 0



def tangent_power_at_lip_boundary_y(theta, theta_corners):

    """Add extra """
    
    power = one_cycle_bump(theta, theta_corners[2], theta_corners[3], 0.1,n_turns=1)   
    
    
    power = one_cycle_bump(theta, (theta_corners[1] + theta_corners[2])/2, 2*np.pi, 0.15,n_turns=1)   
    
    return -0.1 - power
 
    
    


# =====================================================================
# Fan parameters
# =====================================================================

Fan_Name = "Fan_reconfigured.STL"
Results = Fan_STL_Processor(Fan_Name)
Scaled_results = [value /Unit_by_mm for value in Results[:-1]]
(Fan_blade_max_radius,
 Fan_depth_from_lesding_edge_upto_sling_ring_included,
 Fan_depth_from_sling_ring_to_trailing_edge,
 Fan_depth,
 Sling_ring_radius,
 Sling_ring_length,
 fan_vertices) = Scaled_results
fan_mesh = Results[-1]


fan_radius = Fan_blade_max_radius # 0.16795                        # Fan blade-tip radius [m]


fan_minimum_clerance = 0.00254            # Radial gap between blade tip and lip [m]
shroud_lip_distance_from_coil_plate =  0.05

# --- Fan repositioning relative to the coil ---
Vertical_clerance_between_sling_ring_to_basepan =  -0.002815731224 #0.00254
Horizontal_fan_center_offset_from_coil_center = 0.075 - 50/1000
fan_angle_wrt_coil = -25*np.pi/180           # Tilt fan about y-axis [rad]


extra_y = np.sin(fan_angle_wrt_coil)*(Fan_blade_max_radius + fan_minimum_clerance + plastic_thickness*2)
shroud_lip_distance_from_coil_plate = shroud_lip_distance_from_coil_plate + np.abs(extra_y)

# Radius of the shroud inlet at the lip: fan tip + clearance.
# The Hermite curve at every theta terminates at this radius.
intersection_point_fan_lip = fan_radius + fan_minimum_clerance


# =====================================================================
# Boundary for the shroud's outer end (rectangle sized like the coil)
# =====================================================================

Coil_Name = "Outdoor_Coil.STL"
Coil_Results = Coil_STL_Processor(Coil_Name,shroud_lip_distance_from_coil_plate*Unit_by_mm)
Scaled_results = [value /Unit_by_mm for value in Coil_Results[:-1]]
(coil_length,
 coil_height,
 coil_outdoor_z_location,
 coil_vertices
 ) = Scaled_results
coil_mesh = Coil_Results[-1]

Additional_bottom = 0
if Vertical_clerance_between_sling_ring_to_basepan <0:
    Additional_bottom = Additional_bottom - Vertical_clerance_between_sling_ring_to_basepan


# Rectangle corners, grown by the plastic thickness in y, CCW ordering.
Boundary_corners = np.array([
    [ coil_length/2, -coil_height/2 - plastic_thickness - Additional_bottom,  0],
    [ coil_length/2,  coil_height/2 + plastic_thickness,  0],
    [-coil_length/2,  coil_height/2 + plastic_thickness,  0],
    [-coil_length/2, -coil_height/2 - plastic_thickness - Additional_bottom,  0]
], dtype=float)


# Edge connectivity of the rectangle (corner index pairs), used by the
# ray/edge intersection finder.
Connectivity = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0]
])




Boundary_corners_outer = Boundary_corners + [0,0,coil_outdoor_z_location]

# =====================================================================
# Frame of ref movement to adjust fan position w.r.t. coil calculation
# =====================================================================

# Work in the FAN's frame: translate boundary so the fan center is at
# the origin, then tilt it if the fan is not co-planar with the boundary.
Minimum_clerance_from_sling_ring_to_bottom = coil_height/2-Sling_ring_radius
y_movement = Minimum_clerance_from_sling_ring_to_bottom - Vertical_clerance_between_sling_ring_to_basepan
fan_center_offset_from_coil_center = [Horizontal_fan_center_offset_from_coil_center, y_movement, 0]


Boundary_corners = Boundary_corners + [fan_center_offset_from_coil_center]
Boundary_corners = clockwise_rotation_y(Boundary_corners, fan_angle_wrt_coil)


Boundary_corners_outer = Boundary_corners_outer + [fan_center_offset_from_coil_center]
Boundary_corners_outer = clockwise_rotation_y(Boundary_corners_outer, fan_angle_wrt_coil)


# Optional structural port locations on the boundary (none for now).
Structure_boundaries = np.array([])



# =====================================================================
# Calculation start
# =====================================================================


Vector1 = Boundary_corners[1] - Boundary_corners[0]
Vector2 = Boundary_corners[2] - Boundary_corners[0]
Normal_vector = np.cross(Vector1, Vector2)
# Normalize to unit length.
Normal_length = np.linalg.norm(Normal_vector)
Normal_vector = Normal_vector / Normal_length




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

Tag = np.zeros((theta_rev.shape[0],1), dtype = float)
# curve_structure = np.zeros((num_points*2+1, 3, theta_structural_ports.shape[0]), dtype=float)

kk = 0
for i, theta in enumerate(theta_rev):

    # Rotate the boundary so the current sweep ray aligns with +y.
    # All curve construction happens in this rotated frame.
    Boundary_corners_rotated = clockwise_rotation_z(Boundary_corners, theta)
    # Where does the +y ray hit the (rotated) rectangle edge?
    # This is the outer endpoint of this station's cross-section.
    intersection_point_boundary = intersection_finder(
        Boundary_corners_rotated,
        Connectivity
    )


    Boundary_corners_outer_rotated = clockwise_rotation_z(Boundary_corners_outer, theta)
    intersection_point_boundary_outer = intersection_finder(
        Boundary_corners_outer_rotated,
        Connectivity
    )



    # --- OUTER surface curve for this station ---
    # Hermite curve from the boundary hit point down to the fan lip:
    #   end point: [x=0, y=lip radius, z=lip height]
    #   start tangent: [0, radial power, axial power]  (theta-dependent)
    #   end tangent:   [0, 0, lip axial power]         (theta-dependent)
    
    p0 = intersection_point_boundary
    p1 = np.array([0, intersection_point_fan_lip, shroud_lip_distance_from_coil_plate])
    m0 = np.array([0, tangent_power_at_coil_boundary_y(theta,theta_corners), tangent_power_at_coil_boundary(theta,theta_corners)])
    m1 = np.array([0, tangent_power_at_lip_boundary_y(theta,theta_corners), shroud_lip_tangent_power(theta,theta_corners)])
    
    curve_rotated_outer = hermite_curve_3d(
        p0, p1, m0, m1,num_points
    )


    # Flatten the curve to morph into the coil domain 
    # (large tangents can make the Hermite curve bulge outside the rectangle).
    

    # Vector = intersection_point_boundary - intersection_point_boundary_outer
    # Vector = Vector / np.linalg.norm(Vector)
    
    # if abs(Vector[2]) < 1e-12:
    #     raise ValueError("The line must have a nonzero Z direction.")
    
    # for nn in range(curve_rotated_outer.shape[0]):
    
    #     Z = curve_rotated_outer[nn, 2]
    
    #     t = (Z - intersection_point_boundary[2]) / Vector[2]
    
    #     Y_on_line = intersection_point_boundary[1] + t * Vector[1]
    
    #     if curve_rotated_outer[nn, 1] > Y_on_line:
    #         curve_rotated_outer[nn, 1] = Y_on_line
    
    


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
    curve = counter_clockwise_rotation_z(complete_loop, theta)
    # curve = clockwise_rotation_y(curve, -fan_angle_wrt_coil) + [fan_center_offset_from_coil_center]

    
    if theta >= theta_corners[0] and theta < theta_corners[1]:
        Tag[i] = 1
        
    elif theta >= theta_corners[1] and theta < theta_corners[2]:
        Tag[i] = 2
        
    elif theta >= theta_corners[2] and theta < theta_corners[3]:
        Tag[i] = 3
        
    else:
        Tag[i] = 0

    
    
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

# i becomes z and k becomes theta basically
n_points, n_dim, n_theta = curve_set.shape
n_half = n_points // 2      # points per skin (half of the closed loop)

curve_set_restructured1 = np.zeros((n_theta, 3, n_half), dtype=float)  # OUTER skin
curve_set_restructured2 = np.zeros((n_theta, 3, n_half), dtype=float)  # INNER skin

theta_check = np.zeros((n_theta, 1), dtype=float)

Remove_indices = set()

for i in range(n_half):
    for k in range(n_theta):

        Point1 = curve_set[i, :, k]
        Point2 = curve_set[n_points - 1 - i, :, k]

        curve_set_restructured1[k, :, i] = Point1
        curve_set_restructured2[k, :, i] = Point2

        if i == 0:
            theta_check[k, 0] = np.mod(
                np.arctan2(Point1[0], Point1[1]),
                2 * np.pi
            )

    if i >= 2 and i < n_half - 1:

        for Skin in [
            curve_set_restructured1,
            curve_set_restructured2,
        ]:

            for k in range(n_theta):

                Previous_vector = (
                    Skin[k, :, i - 1] - Skin[k, :, i - 2]
                )

                Current_vector = (
                    Skin[k, :, i] - Skin[k, :, i - 1]
                )

                Previous_length = np.linalg.norm(Previous_vector)
                Current_length = np.linalg.norm(Current_vector)

                # Avoid division by zero for repeated points.
                if Previous_length == 0 or Current_length == 0:
                    continue

                Previous_vector = Previous_vector / Previous_length
                Current_vector = Current_vector / Current_length

                Dot_product = np.dot(Previous_vector, Current_vector)

                if Dot_product < -0.8:
                    Remove_indices.add(i)
                    break
                    
                    

# Remove each flagged theta station from both skins and Tag.
Remove_indices = sorted(Remove_indices)

curve_set_restructured1 = np.delete(
    curve_set_restructured1, Remove_indices, axis=0
)

curve_set_restructured2 = np.delete(
    curve_set_restructured2, Remove_indices, axis=0
)

Tag = np.delete(Tag, Remove_indices, axis=0)

theta_check = np.delete(theta_check, Remove_indices, axis=0)

n_theta = curve_set_restructured1.shape[0]

print("Removed theta indices:", Remove_indices)
                    
    

# plot_curve_set(curve_set, theta_rev)

Fan_moved = np.asarray(fan_vertices) + np.asarray(
        fan_center_offset_from_coil_center
    )



# Shroud_solids = loft_between_two_restructured_sets(
#     curve_set_restructured1 * Unit_by_mm,
#     curve_set_restructured2 * Unit_by_mm,
#     Tag=Tag,
#     extrude_distance=coil_outdoor_z_location * Unit_by_mm,
#     complete_loft=0,
#     output_step="Shroud.step"
# )

# cq.exporters.export(Shroud_solids, "Shroud.step")


plot_curve_set(curve_set, Fan_moved, point_step=2, curve_step=5)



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

# Bottom_support_locations = np.array([-0.02125*1.5, np.min(Boundary_corners[:,1])], dtype=float)
# # Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness
# Bottom_support_locations[1] = Bottom_support_locations[0]*-1 #- Plastic_thickness*0.95


# Bottom_support_locations = np.array([-0.01124*1.5, np.min(Boundary_corners[:,1])], dtype=float)
# # Bottom_support_locations[1] = Bottom_support_locations[0] + Screw_surrounding_region_radius + Plastic_thickness
# Bottom_support_locations[1] = Bottom_support_locations[0]*-1 #- Plastic_thickness*0.95


Bottom_support_locations = np.array([[-0.02, np.min(Boundary_corners[:,1])], 
                                     [-0.0089, np.min(Boundary_corners[:,1])]
                                     ],                                     
                                     dtype=float)

Top_support_locations = np.array([[-0.012, np.max(Boundary_corners[:,1])],
                                 [-0.012 ,np.max(Boundary_corners[:,1])]], dtype=float)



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

# Pt01 = np.array([Top_support_locations[0], Boundary_corners[1, 1]*0.9995], dtype=float)

Pt01 = Top_support_locations[0,:]

etw = Pt01 / np.linalg.norm(Pt01) *0.2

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
    end_tangent_weight_x=etw[0]*0,
    npts=50
)


Pt02 = Top_support_locations[1,:]

# np.array([Top_support_locations[1], Boundary_corners[1, 1]*0.9995], dtype=float)

(_, _, Screw_region_from_inside_to_top, middle_2_top, middle_tangent_2_top) = build_screw_region(
    C=C,
    Pt=Pt02,
    theta_deg=-45,
    radius=Screw_surrounding_region_radius - 2 * Plastic_thickness,
    plastic_thickness=-Plastic_thickness,
    offset_amount=offset_amount,
    start_tangent_sign=1.0,
    start_tangent_weight=0.15,
    end_tangent_weight_y=etw[1],
    end_tangent_weight_x=etw[0]*0,
    npts=50
)



# ============================================================================
# BOTTOM BUILDER
# ============================================================================

# --------------------------------------------------------------------------
# Bottom main beam segments
# --------------------------------------------------------------------------

C = centers[2, :]
# Pt1 = np.array([Bottom_support_locations[0], Boundary_corners[0, 1] * 0.99995], dtype=float)
Pt1 = Bottom_support_locations[0,:]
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
    end_tangent_weight_x=etw[0]*0,
    npts=50
)

# Pt2 = np.array([Bottom_support_locations[1], Boundary_corners[0, 1]* 0.99995], dtype=float)

Pt2 = Bottom_support_locations[1,:]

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
    end_tangent_weight_x=-etw[0]*0,
    npts=50
)




# ============================================================================
# Make connecting circle
# ============================================================================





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







Connecting_arm = np.array([
    [centers[1,0] - Screw_surrounding_region_radius, centers[1,1]],
    [centers[2,0] - Screw_surrounding_region_radius, centers[2,1]],
    [centers[2,0] - Screw_surrounding_region_radius + Plastic_thickness , centers[2,1]],    
    [centers[1,0] - Screw_surrounding_region_radius + Plastic_thickness, centers[1,1]],
    ], dtype = float)


#%%

# ============================================================================
# Plotting! 
# ============================================================================ 




# plot_curve_set(curve_set, theta_rev)


plot_full_geometry(Connection_zone_Q1,Connection_zone_Q2,Connection_zone_Q3,Connection_zone_Q4,centers,
Screw_surrounding_region_radius,Screw_surrounding_region_radius_offset,Mount_screw_radius,Mount_screw_radius_offset,
Motor_back_hole_radius,Screw_region_from_inside_to_top,Screw_region_from_outside_to_top,Screw_region_from_inside_to_bottom,
Screw_region_from_outside_to_bottom)







# while True:
#     choice = input("Do you want to proceed? (Y/N): ").strip().lower()

#     if choice == "y":
#         print("Proceeding...")
#         break
#     elif choice == "n":
#         print("Stopping...")
#         raise SystemExit
#     else:
#         print("Please enter Y or N.")

# Shroud_solids = loft_between_two_restructured_sets(
#     curve_set_restructured1 * Unit_by_mm,
#     curve_set_restructured2 * Unit_by_mm,
# )


# cq.exporters.export(Shroud_solids, "bounded_loft.step")

# asd
# Shroud_solids = Solid_profile_generator_shroud(curve_set,output_step = "loft_output_piecewise_merged.step", merged = 1)

#%%

# Shroud_solids = loft_between_two_restructured_sets(
#     curve_set_restructured1 * Unit_by_mm,
#     curve_set_restructured2 * Unit_by_mm,
#     Tag=Tag,
#     extrude_distance=coil_outdoor_z_location * Unit_by_mm,
#     complete_loft=0,
#     output_step="Shroud.step"
# )


Shroud_solids = loft_between_two_restructured_sets(
    curve_set_restructured1 * Unit_by_mm,
    curve_set_restructured2 * Unit_by_mm,
    complete_loft=0,
    Tag=Tag,
    output_step="Shroud.step",
)

#%%



s = Unit_by_mm

# Structure_solid = generate_structure_solid(
#     Screw_region_from_outside_to_top    = Screw_region_from_outside_to_top * s,
#     Screw_region_from_inside_to_top     = Screw_region_from_inside_to_top * s,
#     Screw_region_from_outside_to_bottom = Screw_region_from_outside_to_bottom * s,
#     Screw_region_from_inside_to_bottom  = Screw_region_from_inside_to_bottom * s,
#     Point_truss_segments_top_half=None,
#     Point_truss_segments_bottom_half=None,
#     Filler_point_top=None,
#     Filler_point_bottom=None,
#     Connection_zone_Q2 = Connection_zone_Q2 * s,
#     Connection_zone_Q3 = Connection_zone_Q3 * s,
#     centers=None,
#     Top_c_section=None,
#     Bottom_c_section=None,
#     Motor_back_hole_radius          = Motor_back_hole_radius * s,
#     Screw_surrounding_region_radius = Screw_surrounding_region_radius * s,
#     Mount_screw_radius              = Mount_screw_radius * s,
#     Plastic_thickness   = Plastic_thickness * s,
#     Structure_thickness = Structure_thickness * s,
#     intersection_point_fan_lip = intersection_point_fan_lip * s,
#     Fillet_radius=Fillet_radius,
#     Merge=1,
# )


Structure_solid = generate_structure_solid(
    Screw_region_from_outside_to_top    = Screw_region_from_outside_to_top * s,
    Screw_region_from_inside_to_top     = Screw_region_from_inside_to_top * s,
    Screw_region_from_outside_to_bottom = Screw_region_from_outside_to_bottom * s,
    Screw_region_from_inside_to_bottom  = Screw_region_from_inside_to_bottom * s,
    Connecting_arm = Connecting_arm * s,
    Connection_zone_Q2 = Connection_zone_Q2 * s,
    Connection_zone_Q3 = Connection_zone_Q3 * s,
    centers = centers * s,
    Motor_back_hole_radius          = Motor_back_hole_radius * s,
    Screw_surrounding_region_radius = Screw_surrounding_region_radius * s,
    Mount_screw_radius              = Mount_screw_radius * s,
    Plastic_thickness   = Plastic_thickness * s,
    Structure_thickness = Structure_thickness * s,
    intersection_point_fan_lip = intersection_point_fan_lip * s,
    Merge = True
)






#%%



# cq.exporters.export(Structure_solid, "structure.step")
# print("Exported shroud_and_structure.step")
# dsgfsdf

Fan_ass_from_shroud_lip = 0.072275977876 #   0.05383001 + 0.000254 


print("Translating ...")
structure_translate = cq.Vector(0, 0, ((shroud_lip_distance_from_coil_plate-Plastic_thickness/2 + Fan_ass_from_shroud_lip) + Fillet_radius)* Unit_by_mm)

# Move each structure solid
structure_solids_moved = [
    s.translate(structure_translate)
    for s in Structure_solid.Solids()
]
print("Done")


print("Cutting upto the lip ...")
# Use the vertices of the model that defines the cutting radius.
Model_vertices = fan_vertices

Radius = np.max(
    np.sqrt(Model_vertices[:, 0]**2 + Model_vertices[:, 1]**2)
)

# Set the upper Z limit of the cut.
a = 1  # Use the same units as your CAD solids.

# Start below all structures to represent "-infinity".
MinZ = min(solid.BoundingBox().zmin for solid in structure_solids_moved)
MaxZ = max(solid.BoundingBox().zmax for solid in structure_solids_moved)

Margin = max(Radius, MaxZ - MinZ, 1.0)
StartZ = MinZ - Margin


Cutting_cylinder = (
        cq.Workplane("XY", origin=(0, 0, StartZ))
        .circle(Radius*2* Unit_by_mm )
        .extrude(a - StartZ)
        .val()
    )

Cut_structures = []

for solid in structure_solids_moved:
        Cut_solid = solid.cut(Cutting_cylinder).clean()
        Cut_structures.extend(Cut_solid.Solids())

structure_solids_moved = Cut_structures

print("Done")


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



import os
import sys
import subprocess
import tempfile
import cadquery as cq

# Preserve the original bodies for the fallback.
Original_structures = flatten_shapes(structure_solids_moved)
Original_shrouds = flatten_shapes(Shroud_solids)

Worker_code = """
import sys
import cadquery as cq

folder = sys.argv[1]

shroud = cq.Shape.importBrep(folder + "/shroud.brep")
structures = cq.Shape.importBrep(folder + "/structures.brep")

print("Cutting shroud from structure...", flush=True)

bodies = []

for solid in structures.Solids():
    result = solid.cut(shroud).clean()
    bodies.extend(result.Solids())

if not bodies:
    raise RuntimeError("Cutting removed all structure bodies.")

largest = max(bodies, key=lambda body: body.Volume())

print("Merging bodies...", flush=True)

merged = shroud.fuse(largest).clean()

if not largest.isValid() or not merged.isValid():
    raise RuntimeError("CAD operation produced an invalid shape.")

largest.exportBrep(folder + "/structure_result.brep")
merged.exportBrep(folder + "/merged_result.brep")

print("Cutting and merging completed.", flush=True)
"""

with tempfile.TemporaryDirectory() as Folder:

    cq.Compound.makeCompound(Original_shrouds).exportBrep(
        os.path.join(Folder, "shroud.brep")
    )

    cq.Compound.makeCompound(Original_structures).exportBrep(
        os.path.join(Folder, "structures.brep")
    )

    Success = False

    try:
        print("Starting cutting and merging: 60-second limit.")

        subprocess.run(
            [sys.executable, "-c", Worker_code, Folder],
            timeout=60,
            check=True
        )

        Processed_structure = cq.Shape.importBrep(
            os.path.join(Folder, "structure_result.brep")
        )

        merged_assembly = cq.Shape.importBrep(
            os.path.join(Folder, "merged_result.brep")
        )

        Success = True

    except subprocess.TimeoutExpired:
        print("Time limit reached. Exporting original bodies as a compound.")

    except subprocess.CalledProcessError:
        print("CAD processing failed. Exporting original bodies as a compound.")

    if Success:
        structure_solids_moved = [Processed_structure]
        Structure_output = Processed_structure

    else:
        structure_solids_moved = Original_structures

        Structure_output = cq.Compound.makeCompound(
            Original_structures
        )

        merged_assembly = cq.Compound.makeCompound(
            Original_shrouds + Original_structures
        )

# Export either the processed results or the original fallback bodies.
cq.exporters.export(Structure_output, "Structure.step")
cq.exporters.export(merged_assembly, "shroud_and_structure.step")

print("Exported Structure.step")
print("Exported shroud_and_structure.step")


