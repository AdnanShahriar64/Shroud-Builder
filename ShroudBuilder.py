# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 10:58:12 2026

@author: adnan.shahriar
"""

import numpy as np
from BoundaryRotationIntersection import intersection_finder
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *

from Plotter import *
from CadQuery_CAD_File_generator import*


"""
Tunable parameters

"""

GenerateStepFile = 0
output_step = "Test.step"


Revolution_resolution = 500
Spline_resolution = 100

plastic_thickness = 0.00254
Unit_by_mm = 1000



def boundary_tangent_power(theta):
    # boundary_tangent_power = 0.5/2/2
    
    base = 0.25/2/1.5

    amp = base * 2
    
    # if theta > np.pi - 14*np.pi/180 and theta < np.pi - 7*np.pi/180: # Bottom side
    #     amp  = amp * 10
        
    # if theta > np.pi + 7*np.pi/180 and theta < np.pi + 14*np.pi/180: # Bottom side
    #     amp  = amp * 10       
        
    
    Local = amp * np.cos(2*theta)#np.maximum(amp * np.sin(2*theta), 0)
    
    Local = np.maximum(Local,0)
    
    return base + Local


def shroud_lip_tangent_power(theta):
    base = -0.25/2/1.25
    
    amp = base
    
    # if theta > - 7*np.pi/180 and theta < 7*np.pi/180: # Bottom side
    #     amp  = amp * 10   
    
        
    Local = np.minimum(amp * np.cos(2*theta), 0)
    
    return base + Local


def boundary_tangent_power_y(theta):
    
    base = 0.25/2/1.5
    
    if theta >  np.pi - 45*np.pi/180 and theta < np.pi + 45*np.pi/180: # Bottom side
        amp  = base * 1
    else:
        amp = base * 0 # Top side
        
    Local = amp * np.cos(2*theta) # np.maximum(amp * np.sin(2*theta), 0)
    
    Local = np.maximum(Local,0)
    
    return Local









# zmax_assigned = shroud_lip_distance_from_boundary + 0.072






"""
Fan parameters

"""

fan_radius = 0.16795
fan_minimum_clerance = 0.00254/2


shroud_lip_distance_from_boundary = 0.06227097 #0.0254
Fan_minimum_distance_from_lip = 0.2830743 # Not used, but as reference


# Fan repositing
# Fan center shift
fan_center_offset_from_boundary = np.array([0, 0, 0]) 
# Fan angle shift
fan_angle_wrt_boundary = -0*np.pi/180

# Shroud inlet minimum radius
intersection_point_fan_lip = fan_radius + fan_minimum_clerance

"""
Boundary for shroud end: Similar to coil

"""

coil_length = 0.5334
coil_height = 0.381

Coil_offset = 0.00798477


Boundary_corners = np.array([
    [ coil_length/2, -coil_height/2 - plastic_thickness,  0],
    [ coil_length/2,  coil_height/2 + plastic_thickness,  0],
    [-coil_length/2,  coil_height/2 + plastic_thickness, -0],
    [-coil_length/2, -coil_height/2 - plastic_thickness,  0]
], dtype=float)


Boundary_corners[:,1] = Boundary_corners[:,1] + Coil_offset

Connectivity = np.array([
    [0,1],[1,2],[2,3],[3,0]
])

Boundary_corners = Boundary_corners-[fan_center_offset_from_boundary]

# Rotate boundary if fan is not co-planar
Boundary_corners = clockwise_rotation_y(Boundary_corners,fan_angle_wrt_boundary)




    
    
Structure_boundaries = np.array([])


"""
Calculation start

"""

xmin, ymin, zmin = Boundary_corners.min(axis=0)
xmax, ymax, zmax = Boundary_corners.max(axis=0)


# base theta distribution
theta_rev = np.linspace(0, 2*np.pi, Revolution_resolution, endpoint=False)

# # angle of each corner in xy-plane
theta_corners = np.pi/2 - np.arctan2(Boundary_corners[:, 1], Boundary_corners[:, 0])


if Structure_boundaries.shape[0] > 0:
    theta_structural_ports = np.pi/2 - np.arctan2(Structure_boundaries[:, 1], Structure_boundaries[:, 0])
else:
    theta_structural_ports = np.array([])

# # wrap to [0, 2pi)
theta_corners = np.mod(theta_corners, 2*np.pi)

# # merge and sort
theta_rev = np.sort(np.unique(np.concatenate([theta_rev, theta_corners, theta_structural_ports])))



# theta_rev = theta_rev[0:-1]

num_points = Spline_resolution
 

extra_points = 10
curve_set = np.zeros((num_points*2+extra_points,3,theta_rev.shape[0]),dtype = float)

# curve_structure = np.zeros((num_points*2+1,3,theta_structural_ports.shape[0]),dtype = float)

kk = 0
            
for i, theta in enumerate(theta_rev):

    Boundary_corners_rotated = counter_clockwise_rotation_z(Boundary_corners, theta)    
    
    intersection_point_boundary = intersection_finder(
        Boundary_corners_rotated, Connectivity
    )
    
    curve_rotated_outer = hermite_curve_3d(
        intersection_point_boundary,
        [0, intersection_point_fan_lip, shroud_lip_distance_from_boundary],
        [0, boundary_tangent_power_y(theta), boundary_tangent_power(theta)],
        [0, 0, shroud_lip_tangent_power(theta)],
        num_points
    )
    
    # Clip upto boundary
    for nn in range(curve_rotated_outer.shape[0]):
        if curve_rotated_outer[nn, 1] > intersection_point_boundary[1]:
            curve_rotated_outer[nn, 1] = intersection_point_boundary[1]
            
        if curve_rotated_outer[nn, 0] > intersection_point_boundary[0]:            
            curve_rotated_outer[nn, 0] = intersection_point_boundary[0]
    
    
    curve_rotated_inner = offset_curve_yz(curve_rotated_outer, plastic_thickness)
    curve_rotated_inner[0,2] = curve_rotated_outer[0,2]
    curve_rotated_inner[-1,2] = curve_rotated_outer[-1,2]
    
    
    fillet_radius = plastic_thickness / 2
    
    fillet_pts = circular_fillet_yz(
        curve_rotated_outer[-1],
        curve_rotated_inner[-1],
        radius=fillet_radius,
        npts=extra_points+2
    )
    
    complete_loop = np.vstack([
        curve_rotated_outer,
        fillet_pts[1:-1],          # avoid duplicating end points
        curve_rotated_inner[::-1],
    ])
    
    
    # Rotation to original coordinate
    curve = clockwise_rotation_z(complete_loop, theta)
    curve = clockwise_rotation_y(curve, -fan_angle_wrt_boundary) + [fan_center_offset_from_boundary]


    curve_set[:, :, i] = curve
    
    
    # if theta in theta_structural_ports:
    #     adjusted_for_structure = curve_rotated_outer.copy()
    #     adjusted_for_structure[:,2] = Distance_from_lip
        
    #     #curve_rotated_outer[:,2]=0
        
    #     Total_structure = np.vstack([
    #         curve_rotated_outer,
    #         adjusted_for_structure[::-1],
    #         curve_rotated_outer[0:1]
    #         ])
        
        
    #     Total_structure_rr = clockwise_rotation_z(Total_structure, theta)
    #     Total_structure_rr = clockwise_rotation_y(Total_structure_rr, -fan_angle_wrt_boundary) + [fan_center_offset_from_boundary]
        
    #     curve_structure[:,:,kk] = Total_structure_rr

    #     kk=kk+1    
    


# plot_curve_set(curve_set, theta_rev)

# plot_curve_set(curve_structure, theta_structural_ports)

z_max_all = curve_set[:, 2, :].max()

print(f"Max z:",z_max_all-shroud_lip_distance_from_boundary)



# curve_set shape = (n_points, 3, n_theta)
n_points, n_dim, n_theta = curve_set.shape

n_half = n_points // 2

curve_set_restructured1 = np.zeros((n_theta, 3, n_half), dtype=float)
curve_set_restructured2 = np.zeros((n_theta, 3, n_half), dtype=float)

for i in range(n_half):
    for k in range(n_theta):

        Point1 = curve_set[i, :, k]
        Point2 = curve_set[n_points - 1 - i, :, k]

        curve_set_restructured1[k, :, i] = Point1
        curve_set_restructured2[k, :, i] = Point2


import cadquery as cq
import numpy as np


def make_closed_spline_wire(pts, tol=1e-9):
    """
    pts shape: (N, 3)
    Creates one closed periodic spline wire.
    """
    pts = np.asarray(pts, dtype=float)

    # remove duplicate last point if already closed
    if np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]

    vectors = [cq.Vector(float(p[0]), float(p[1]), float(p[2])) for p in pts]

    edge = cq.Edge.makeSpline(vectors, periodic=True)
    wire = cq.Wire.assembleEdges([edge])

    return wire


def loft_between_two_restructured_sets(
    curve_set_restructured1,
    curve_set_restructured2,
):
    """
    Creates a solid/shell bounded by:
      - curve_set_restructured1 closed loops
      - curve_set_restructured2 closed loops

    Array shape expected:
      (n_theta, 3, n_sections)
    """

    c1 = np.asarray(curve_set_restructured1, dtype=float)
    c2 = np.asarray(curve_set_restructured2, dtype=float)

    if c1.shape != c2.shape:
        raise ValueError("curve_set_restructured1 and curve_set_restructured2 must have same shape.")

    n_theta, n_dim, n_sections = c1.shape

    if n_dim != 3:
        raise ValueError("Second dimension must be 3 for x, y, z.")

    # ------------------------------------------------------------
    # Build closed wires for each section
    # ------------------------------------------------------------
    wires1 = []
    wires2 = []

    for i in range(n_sections):
        wires1.append(make_closed_spline_wire(c1[:, :, i]))
        wires2.append(make_closed_spline_wire(c2[:, :, i]))

    # ------------------------------------------------------------
    # Build side faces through section direction
    # ------------------------------------------------------------
    faces = []

    for i in range(n_sections - 1):
        print(f"Lofting side section {i} -> {i+1}")

        # surface along boundary 1
        face1 = cq.Face.makeRuledSurface(wires1[i], wires1[i + 1])
        faces.append(face1)

        # surface along boundary 2
        face2 = cq.Face.makeRuledSurface(wires2[i], wires2[i + 1])
        faces.append(face2)

    # ------------------------------------------------------------
    # Cap first and last section between boundary 1 and boundary 2
    # ------------------------------------------------------------
    print("Creating end caps")

    cap_start = cq.Face.makeRuledSurface(wires1[0], wires2[0])
    cap_end = cq.Face.makeRuledSurface(wires1[-1], wires2[-1])

    faces.append(cap_start)
    faces.append(cap_end)

    # ------------------------------------------------------------
    # Make shell, then try to convert to solid
    # ------------------------------------------------------------
    shell = cq.Shell.makeShell(faces)

    try:
        result = cq.Solid.makeSolid(shell)
        print("Shell closed successfully: Solid created.")
    except Exception as e:
        result = shell
        print(f"Could not make solid. Exporting shell instead. Reason: {e}")

    # cq.exporters.export(result, output_step)
    # print(f"Exported: {output_step}")

    return result


# bounded_solid = loft_between_two_restructured_sets(
#     curve_set_restructured1,
#     curve_set_restructured2,
# )



bounded_solid = loft_between_two_restructured_sets(
    curve_set_restructured1,
    curve_set_restructured2,
)

cq.exporters.export(bounded_solid, "bounded_loft.step")


# n_chunks = 4
# n_sections = curve_set_restructured1.shape[2]

# edges = np.linspace(0, n_sections, n_chunks + 1, dtype=int)

# bounded_solids = []

# for i in range(n_chunks):
#     i0 = edges[i]
#     i1 = edges[i + 1]

#     print(f"Lofting chunk {i}: {i0}:{i1}")

#     bounded_solid = loft_between_two_restructured_sets(
#         curve_set_restructured1[:, :, i0:i1],
#         curve_set_restructured2[:, :, i0:i1],
#     )

#     bounded_solids.append(bounded_solid)

# # Export all chunks together without fuse
# result = cq.Compound.makeCompound(bounded_solids)

# cq.exporters.export(result, "bounded_loft_chunked_compound.step")
# print("Exported bounded_loft_chunked_compound.step")



# merged_bounded_solid = bounded_solids[0]

# for i, solid in enumerate(bounded_solids[1:], start=1):
#     print(f"Merging bounded solid {i+1} / {len(bounded_solids)}")
#     merged_bounded_solid = merged_bounded_solid.fuse(solid)
# sdas
# cq.exporters.export(merged_bounded_solid, "bounded_loft_chunked_merged.step")
# print("Exported bounded_loft_chunked_merged.step")


#  Shroud_solids = Solid_profile_generator_shroud(curve_set,output_step = "loft_output_piecewise_merged.step", merged = 1)


# if GenerateStepFile == 1:
    
#     curve_set = curve_set * Unit_by_mm
    
#     Step_file_generator(curve_set,output_step = "loft_output_piecewise_merged.step")
    