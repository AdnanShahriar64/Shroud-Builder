# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 13:20:59 2026

@author: adnan.shahriar
"""

import numpy as np
from scipy.optimize import minimize

def fit_poly2d_max(x_data, y_data, z_data):
    """
    Fit:
    z = a + bx + cy + dxy + ex^2 + fy^2 + gx^2y + hxy^2 + ix^2y^2

    Returns
    -------
    coeffs : ndarray
        [a, b, c, d, e, f, g, h, i]
    f : function
        Callable function f(x, y)
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)
    z_data = np.asarray(z_data, dtype=float)

    A = np.column_stack([
        np.ones_like(x_data),     # a
        x_data,                   # b*x
        y_data,                   # c*y
        x_data * y_data,          # d*x*y
        x_data**2,                # e*x^2
        y_data**2,                # f*y^2
        x_data**2 * y_data,       # g*x^2*y
        x_data * y_data**2,       # h*x*y^2
        x_data**2 * y_data**2     # i*x^2*y^2
    ])

    coeffs, residuals, rank, s = np.linalg.lstsq(A, z_data, rcond=None)

    def f(x, y):
        a, b, c, d, e, f_, g, h, i = coeffs
        x = np.asarray(x)
        y = np.asarray(y)
        return (a
                + b*x
                + c*y
                + d*x*y
                + e*x**2
                + f_*y**2
                + g*x**2*y
                + h*x*y**2
                + i*x**2*y**2)

    return coeffs, f


def find_maximum_2d(f, x_bounds, y_bounds, n_grid=100):
    """
    Find maximum of f(x,y) within rectangular bounds.

    Parameters
    ----------
    f : callable
        Function f(x, y)
    x_bounds : tuple
        (xmin, xmax)
    y_bounds : tuple
        (ymin, ymax)
    n_grid : int
        Grid size for initial guess search

    Returns
    -------
    x_max, y_max, z_max
    """
    xmin, xmax = x_bounds
    ymin, ymax = y_bounds

    # coarse grid search for a good initial guess
    xg = np.linspace(xmin, xmax, n_grid)
    yg = np.linspace(ymin, ymax, n_grid)
    X, Y = np.meshgrid(xg, yg)
    Z = f(X, Y)

    idx = np.argmax(Z)
    x0 = X.ravel()[idx]
    y0 = Y.ravel()[idx]

    # maximize by minimizing negative
    def objective(v):
        return -f(v[0], v[1])

    result = minimize(
        objective,
        x0=np.array([x0, y0]),
        bounds=[x_bounds, y_bounds],
        method="L-BFGS-B"
    )

    x_max, y_max = result.x
    z_max = f(x_max, y_max)

    return x_max, y_max, z_max


# =========================
# Example with your data
# =========================

boundary_tangent_power = np.array([0.5, 0.5, 0.5,
                                   0.25, 0.25, 0.25,
                                   0.125, 0.125, 0.125])

shroud_lip_tangent_power = np.array([-0.25, -0.125, -0.0625,
                                     -0.25, -0.125, -0.0625,
                                     -0.25, -0.125, -0.0625])

Max_CFM = np.array([0.466428, 0.463116, 0.462706,
                    0.466658, 0.469017, 0.468009,
                    0.470548, 0.466087, 0.471782])

coeffs, f = fit_poly2d_max(
    boundary_tangent_power,
    shroud_lip_tangent_power,
    Max_CFM
)

# find maximum inside chosen bounds
x_bounds = (boundary_tangent_power.min(), boundary_tangent_power.max())
y_bounds = (shroud_lip_tangent_power.min(), shroud_lip_tangent_power.max())

x_max, y_max, z_max = find_maximum_2d(f, x_bounds, y_bounds)

print("\nMaximum in bounds:")
print("x_max =", x_max)
print("y_max =", y_max)
print("z_max =", z_max)





DeltaP = np.array([1.72, 1.69, 1.68, 1.71, 1.72, 1.72, 1.74, 1.71, 1.69])

coeffs, f = fit_poly2d_max(
    boundary_tangent_power,
    shroud_lip_tangent_power,
    DeltaP
)

# find maximum inside chosen bounds
x_bounds = (boundary_tangent_power.min(), boundary_tangent_power.max())
y_bounds = (shroud_lip_tangent_power.min(), shroud_lip_tangent_power.max())

x_max, y_max, z_max = find_maximum_2d(f, x_bounds, y_bounds)

print("\nMaximum in bounds:")
print("x_max =", x_max)
print("y_max =", y_max)
print("z_max =", z_max)




Uniformity = np.array([0.8364186, 0.8303395, 0.8370622, 0.8400182, 0.8482411, 0.8515958, 0.8478104, 0.8446329, 0.8455529])

coeffs, f = fit_poly2d_max(
    boundary_tangent_power,
    shroud_lip_tangent_power,
    Uniformity
)

# find maximum inside chosen bounds
x_bounds = (boundary_tangent_power.min(), boundary_tangent_power.max())
y_bounds = (shroud_lip_tangent_power.min(), shroud_lip_tangent_power.max())

x_max, y_max, z_max = find_maximum_2d(f, x_bounds, y_bounds)

print("\nMaximum in bounds:")
print("x_max =", x_max)
print("y_max =", y_max)
print("z_max =", z_max)

