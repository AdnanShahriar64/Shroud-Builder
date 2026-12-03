# -*- coding: utf-8 -*-
"""
Created on Mon Apr 13 10:16:19 2026

@author: adnan.shahriar
"""

import numpy as np
import matplotlib.pyplot as plt






def plot_curve_set(curve_set, fan_vertices,
                   point_step=5, curve_step=3):

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection="3d")

    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Select fewer points, keeping the final point
    Point_indices = list(range(0, curve_set.shape[0], point_step))

    if Point_indices[-1] != curve_set.shape[0] - 1:
        Point_indices.append(curve_set.shape[0] - 1)

    Surface = curve_set[Point_indices, :, :]
    Surface = Surface[:, :, ::curve_step]

    # Close the full circumference
    Surface = np.concatenate(
        (Surface, Surface[:, :, 0:1]),
        axis=2
    )

    ax.plot_surface(
        Surface[:, 0, :],
        Surface[:, 1, :],
        Surface[:, 2, :],
        color="steelblue",
        edgecolor="none",
        linewidth=0,
        antialiased=False,
        shade=True,
        rstride=1,
        cstride=1
    )

    set_axes_equal(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Shroud Surface")

    ax.view_init(elev=25, azim=120)
    
    
    # Fan stays in its current position
    # ax.scatter(
    #     fan_vertices[:, 0],
    #     fan_vertices[:, 1],
    #     fan_vertices[:, 2],
    #     s=1,
    #     color="orange",
    #     label="Fan"
    # )
    
    # Collect all shroud points into an (N, 3) array
    Shroud_points = np.column_stack((
        curve_set[:, 0, :].ravel(),
        curve_set[:, 1, :].ravel(),
        curve_set[:, 2, :].ravel()
    ))
    
    MinX = np.min(Shroud_points[:, 0])
    MaxX = np.max(Shroud_points[:, 0])
    MinY = np.min(Shroud_points[:, 1])
    MaxY = np.max(Shroud_points[:, 1])
    MinZ = np.min(Shroud_points[:, 2])
    
    Fan_min_y = np.min(fan_vertices[:, 1])
    
    Shroud_height = MaxY - MinY
    Shroud_length = MaxX - MinX
    
    # Your requested signed difference
    Vertical_clerance_between_sling_ring_to_basepan = MinY - Fan_min_y
    
    # Find points closest to the Y = 0 plane
    Distance_to_y_zero = np.abs(Shroud_points[:, 1])
    Closest_y_distance = np.min(Distance_to_y_zero)
    
    Tolerance = 1e-6 * max(Shroud_length, Shroud_height)
    
    Shroud_radius = np.inf
    Radius_point = None
    
    for Point in Shroud_points:
    
        if abs(Point[1]) <= Closest_y_distance + Tolerance:
    
            Radius = np.sqrt(Point[0]**2 + Point[1]**2)
    
            if Radius < Shroud_radius:
                Shroud_radius = Radius
                Radius_point = Point.copy()
    
    # Helper to draw a measurement line and its label
    def Draw_dimension(Start, End, Name, Value, Color):
    
        ax.plot(
            [Start[0], End[0]],
            [Start[1], End[1]],
            [Start[2], End[2]],
            color=Color,
            linewidth=2,
            marker="o",
            markersize=4
        )
    
        ax.text(
            (Start[0] + End[0]) / 2,
            (Start[1] + End[1]) / 2,
            (Start[2] + End[2]) / 2,
            f"  {Name}: {Value:.4g}",
            color=Color
        )
    
    Gap = 0.1 * max(Shroud_length, Shroud_height)
    
    # Shroud length along X
    Draw_dimension(
        [MinX, MinY - Gap, MinZ],
        [MaxX, MinY - Gap, MinZ],
        "Shroud length", Shroud_length, "blue"
    )
    
    # Shroud height along Y
    Draw_dimension(
        [MaxX + Gap, MinY, MinZ],
        [MaxX + Gap, MaxY, MinZ],
        "Shroud height", Shroud_height, "green"
    )
    
    # Vertical clearance along Y
    Draw_dimension(
        [MinX - Gap, Fan_min_y, MinZ],
        [MinX - Gap, MinY, MinZ],
        "Vertical clearance",
        Vertical_clerance_between_sling_ring_to_basepan,
        "red"
    )
    
    # Radius in an XY plane at the selected point's Z
    Draw_dimension(
        [0, 0, Radius_point[2]],
        Radius_point,
        "Shroud radius", Shroud_radius, "purple"
    )
    
    
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Shroud dimensions")

    # Equal scale per coordinate unit, including dimension lines
    X_limits = ax.get_xlim3d()
    Y_limits = ax.get_ylim3d()
    Z_limits = ax.get_zlim3d()   
    
    ax.set_box_aspect([
        X_limits[1] - X_limits[0],
        Y_limits[1] - Y_limits[0],
        Z_limits[1] - Z_limits[0]
    ])    
    
    plt.tight_layout()
    plt.show()






















def plot_curve_set_basic(curve_set, fan_vertices,
                   point_step=5, curve_step=3):

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Select fewer points, keeping the final point
    Point_indices = list(range(0, curve_set.shape[0], point_step))

    if Point_indices[-1] != curve_set.shape[0] - 1:
        Point_indices.append(curve_set.shape[0] - 1)

    Surface = curve_set[Point_indices, :, :]
    Surface = Surface[:, :, ::curve_step]

    # Close the full circumference
    Surface = np.concatenate(
        (Surface, Surface[:, :, 0:1]),
        axis=2
    )

    ax.plot_surface(
        Surface[:, 0, :],
        Surface[:, 1, :],
        Surface[:, 2, :],
        color="steelblue",
        edgecolor="none",
        linewidth=0,
        antialiased=False,
        shade=True,
        rstride=1,
        cstride=1
    )

    set_axes_equal(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Shroud Surface")

    ax.view_init(elev=25, azim=120)
    
    
    # Fan stays in its current position
    ax.scatter(
        fan_vertices[:, 0],
        fan_vertices[:, 1],
        fan_vertices[:, 2],
        s=1,
        color="orange",
        label="Fan"
    )
    
    
    
    plt.show()


def set_axes_equal(ax):
    """Make axes equal scale (critical for geometry visualization)"""

    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    max_range = max([x_range, y_range, z_range])

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
    ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
    ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])
    
    
    
    

def plot_two_curves(curve1, curve2):

    curve1 = np.asarray(curve1, dtype=float)
    curve2 = np.asarray(curve2, dtype=float)

    # ensure (n,3)
    if curve1.shape[1] != 3:
        curve1 = curve1.T
    if curve2.shape[1] != 3:
        curve2 = curve2.T

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # --- curve 1
    ax.plot(curve1[:, 0], curve1[:, 1], curve1[:, 2],
            label="Curve 1", linewidth=2)

    # --- curve 2
    ax.plot(curve2[:, 0], curve2[:, 1], curve2[:, 2],
            label="Curve 2", linestyle='--', linewidth=2)

    # --- start points
    ax.scatter(*curve1[0], s=50)
    ax.scatter(*curve2[0], s=50)

    # --- equal axis scaling
    set_axes_equal(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()

    plt.show()


def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    max_range = max([x_range, y_range, z_range])

    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)

    ax.set_xlim3d([x_mid - max_range/2.5, x_mid + max_range/2.5])
    ax.set_ylim3d([y_mid - max_range/2.5, y_mid + max_range/2.5])
    ax.set_zlim3d([z_mid - max_range/2.5, z_mid + max_range/2.5])   
    
    
    
    
    
# import numpy as np
# import matplotlib.pyplot as plt


import numpy as np
import matplotlib.pyplot as plt


def plot_full_geometry(
    Connection_zone_Q1=None,
    Connection_zone_Q2=None,
    Connection_zone_Q3=None,
    Connection_zone_Q4=None,
    centers=None,
    Screw_surrounding_region_radius=None,
    Screw_surrounding_region_radius_offset=None,
    Mount_screw_radius=None,
    Mount_screw_radius_offset=None,
    Motor_back_hole_radius=None,
    Screw_region_from_inside_to_top=None,
    Screw_region_from_outside_to_top=None,
    Screw_region_from_inside_to_bottom=None,
    Screw_region_from_outside_to_bottom=None,
    Filler_point_top=None,
    Filler_point_bottom=None,
    Point_truss_segments_top_half=None,
    Point_truss_segments_bottom_half=None,
    figsize=(8, 8),
    show_legend=False
):
    """
    Plot full 2D geometry in x-y plane.
    Every geometry input is optional: anything left as None is simply skipped.
    """

    # ============================================================
    # Helper functions (each one does nothing if its data is None)
    # ============================================================
    def close_curve(arr):
        return np.vstack([arr, arr[0]])

    def plot_closed(ax, arr, color=None, linestyle='-', marker='o',
                    linewidth=1.2, markersize=2.5, mirror_x=False):
        if arr is None:
            return
        closed = close_curve(np.asarray(arr))

        ax.plot(closed[:, 0], closed[:, 1],
                linestyle=linestyle, marker=marker, linewidth=linewidth,
                markersize=markersize, color=color)

        if mirror_x:
            ax.plot(-closed[:, 0], closed[:, 1],
                    linestyle=linestyle, marker=marker, linewidth=linewidth,
                    markersize=markersize, color=color)

    def plot_curve_array(ax, arr3d, color=None, linestyle='-', marker='o',
                         linewidth=1.2, markersize=2.5, mirror_x=False):
        if arr3d is None:
            return
        arr3d = np.asarray(arr3d)
        for k in range(arr3d.shape[2]):
            plot_closed(ax, arr3d[:, :, k], color=color, linestyle=linestyle,
                        marker=marker, linewidth=linewidth,
                        markersize=markersize, mirror_x=mirror_x)

    def plot_circle(ax, center, radius, color=None, linestyle='-', ntheta=400):
        if center is None or radius is None:
            return
        theta = np.linspace(0, 2 * np.pi, ntheta)
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        ax.plot(x, y, linestyle=linestyle, color=color)

    def plot_segments(ax, seg3d, color=None, linestyle='-', marker='o',
                      linewidth=1.2, markersize=2.5, mirror_x=False):
        if seg3d is None:
            return
        seg3d = np.asarray(seg3d)
        for k in range(seg3d.shape[2]):
            seg = seg3d[:, :, k]

            ax.plot(seg[:, 0], seg[:, 1],
                    linestyle=linestyle, marker=marker, linewidth=linewidth,
                    markersize=markersize, color=color)

            if mirror_x:
                ax.plot(-seg[:, 0], seg[:, 1],
                        linestyle=linestyle, marker=marker, linewidth=linewidth,
                        markersize=markersize, color=color)

    # ============================================================
    # Plot setup
    # ============================================================
    fig, ax = plt.subplots(figsize=figsize)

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

    origin = np.array([0.0, 0.0])

    # ============================================================
    # 1) Connection zones
    # ============================================================
    plot_curve_array(ax, Connection_zone_Q1, color=color_q1)
    plot_curve_array(ax, Connection_zone_Q2, color=color_q2)
    plot_curve_array(ax, Connection_zone_Q3, color=color_q3)
    plot_curve_array(ax, Connection_zone_Q4, color=color_q4)

    # ============================================================
    # 2) Circles / annuli
    # ============================================================
    plot_circle(ax, origin, Screw_surrounding_region_radius,
                color=color_annulus_1, linestyle='--')
    plot_circle(ax, origin, Screw_surrounding_region_radius_offset,
                color=color_annulus_1, linestyle='--')

    plot_circle(ax, origin, Mount_screw_radius_offset,
                color=color_annulus_2, linestyle=':')
    plot_circle(ax, origin, Mount_screw_radius,
                color=color_annulus_2, linestyle=':')

    plot_circle(ax, origin, Motor_back_hole_radius,
                color=color_motor, linestyle='-')

    if centers is not None:
        plot_circle(ax, centers[1, :], Screw_surrounding_region_radius,
                    color=color_annulus_1, linestyle='--')
        plot_circle(ax, centers[2, :], Screw_surrounding_region_radius,
                    color=color_annulus_1, linestyle='--')

    # ============================================================
    # 3) Screw regions
    # ============================================================
    plot_closed(ax, Screw_region_from_inside_to_top,
                color=color_screw_top, mirror_x=True)
    plot_closed(ax, Screw_region_from_outside_to_top,
                color=color_screw_top, mirror_x=True)

    plot_closed(ax, Screw_region_from_outside_to_bottom,
                color=color_screw_bottom, mirror_x=True)
    plot_closed(ax, Screw_region_from_inside_to_bottom,
                color=color_screw_bottom, mirror_x=True)

    # ============================================================
    # 4) Filler regions
    # ============================================================
    plot_closed(ax, Filler_point_top,
                color=color_filler_top, mirror_x=True)
    plot_closed(ax, Filler_point_bottom,
                color=color_filler_bottom, mirror_x=True)

    # ============================================================
    # 5) Truss segments
    # ============================================================
    plot_segments(ax, Point_truss_segments_top_half,
                  color=color_truss_top, mirror_x=True)
    plot_segments(ax, Point_truss_segments_bottom_half,
                  color=color_truss_bottom, mirror_x=True)

    # ============================================================
    # Formatting
    # ============================================================
    ax.set_aspect('equal')
    ax.grid(True)

    if show_legend and ax.get_legend_handles_labels()[0]:
        ax.legend()

    plt.show()

    return fig, ax