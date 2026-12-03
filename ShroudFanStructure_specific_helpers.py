# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:55:28 2026

@author: adnan.shahriar
"""

import numpy as np
from HermitePolynomialGenerator import hermite_curve_3d
from RotationForAll import *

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