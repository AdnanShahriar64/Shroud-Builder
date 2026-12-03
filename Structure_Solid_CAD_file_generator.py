import numpy as np
import cadquery as cq


# ============================================================
# Helpers
# ============================================================

def clean_pts(pts, tol=1e-9):
    """Return Nx3 points with consecutive duplicates and a repeated closing point removed."""
    pts = np.asarray(pts, dtype=float)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])

    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)
    pts = pts[keep]

    if np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]
    return pts


def polygon_wire(pts):
    """Closed straight-line wire through the points."""
    pts = clean_pts(pts)
    pts = np.vstack([pts, pts[0]])
    return cq.Wire.makePolygon([cq.Vector(*p) for p in pts])


def screw_region_wire(pts):
    """Spline - line - spline - line closed wire (for the screw regions)."""
    pts = clean_pts(pts)
    i_mid = (len(pts) - 1) // 2

    return cq.Wire.assembleEdges([
        cq.Edge.makeSpline([cq.Vector(*p) for p in pts[:i_mid + 1]]),
        cq.Edge.makeLine(cq.Vector(*pts[i_mid]), cq.Vector(*pts[i_mid + 1])),
        cq.Edge.makeSpline([cq.Vector(*p) for p in pts[i_mid + 1:]]),
        cq.Edge.makeLine(cq.Vector(*pts[-1]), cq.Vector(*pts[0])),
    ])


def extrude_wire(wire, height):
    face = cq.Face.makeFromWires(wire)
    return cq.Solid.extrudeLinear(face, cq.Vector(0, 0, height))


def annular_sector(r_in, r_out, angle1_deg, angle2_deg, height):
    """Extruded annular sector centred at the origin."""
    a1, a2 = np.deg2rad(angle1_deg), np.deg2rad(angle2_deg)
    am = 0.5 * (a1 + a2)

    def p(r, a):
        return cq.Vector(r * np.cos(a), r * np.sin(a), 0)

    wire = cq.Wire.assembleEdges([
        cq.Edge.makeLine(p(r_in, a1), p(r_out, a1)),
        cq.Edge.makeThreePointArc(p(r_out, a1), p(r_out, am), p(r_out, a2)),
        cq.Edge.makeLine(p(r_out, a2), p(r_in, a2)),
        cq.Edge.makeThreePointArc(p(r_in, a2), p(r_in, am), p(r_in, a1)),
    ])
    return extrude_wire(wire, height)


def ring(center, r_outer, r_inner, height):
    """Extruded ring (annulus) at a 2-D center."""
    return (
        cq.Workplane("XY")
        .center(float(center[0]), float(center[1]))
        .circle(r_outer)
        .circle(r_inner)
        .extrude(height)
    ).val()


# ============================================================
# 2-D geometry helpers (plain numpy, call these before the main function)
# ============================================================

def make_connecting_arm(region_top, region_bottom, width):
    """
    Straight arm (4 x 2 array) joining two regions.

    It runs between the closest pair of points of the two regions,
    has the given width, and extends width/2 into each region so the
    pieces overlap.
    """
    A_all = np.asarray(region_top, dtype=float)[:, :2]
    B_all = np.asarray(region_bottom, dtype=float)[:, :2]

    d2 = ((A_all[:, None, :] - B_all[None, :, :]) ** 2).sum(axis=2)
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    A, B = A_all[i], B_all[j]

    d = (B - A) / np.linalg.norm(B - A)     # along the arm
    n = np.array([-d[1], d[0]])             # across the arm
    A = A - d * width / 2
    B = B + d * width / 2
    h = n * width / 2

    return np.array([A + h, B + h, B - h, A - h])


def domain_outline(regions, n_samples=500):
    """
    Outline of the domain x from min(x) to 0 at every y, where min(x) is taken
    over the given closed regions (each an N x 2 or N x 3 point array).

    Returns an M x 2 closed polygon (left edge bottom -> top, then x = 0 back down).
    Plot it to check:  plt.plot(out[:, 0], out[:, 1])
    """
    polys = [np.asarray(r, dtype=float)[:, :2] for r in regions]
    all_y = np.concatenate([p[:, 1] for p in polys])
    ys = np.linspace(all_y.min(), all_y.max(), n_samples)

    xmin = np.full(n_samples, np.nan)
    for p in polys:
        q = np.vstack([p, p[:1]])
        for (x0, y0), (x1, y1) in zip(q[:-1], q[1:]):
            lo, hi = min(y0, y1), max(y0, y1)
            m = (ys >= lo) & (ys <= hi)
            if not m.any():
                continue
            if y1 == y0:
                xs = np.full(m.sum(), min(x0, x1))
            else:
                xs = x0 + (ys[m] - y0) * (x1 - x0) / (y1 - y0)
            xmin[m] = np.fmin(xmin[m], xs)

    ok = ~np.isnan(xmin)
    if not ok.all():
        print(f"domain_outline: {np.sum(~ok)} y-samples had no region (gap); interpolated.")
        xmin = np.interp(ys, ys[ok], xmin[ok])

    left = np.column_stack([xmin, ys])
    return np.vstack([left, [[0.0, ys[-1]], [0.0, ys[0]]]])


# ============================================================
# Main
# ============================================================

def generate_structure_solid(
    Screw_region_from_outside_to_top,
    Screw_region_from_inside_to_top,
    Screw_region_from_outside_to_bottom,
    Screw_region_from_inside_to_bottom,
    Connecting_arm,
    Connection_zone_Q2,
    Connection_zone_Q3,
    centers,
    Motor_back_hole_radius,
    Screw_surrounding_region_radius,
    Mount_screw_radius,
    Plastic_thickness,
    Structure_thickness,
    intersection_point_fan_lip,
    Merge=False,
):
    """
    1) Extrude all half-structure profiles (x <= 0 side), incl. Connecting_arm.
    2) Capped revolve of radius R + t (wall below z = 0, cap from z = 0 to t).
    3) Outside region = everything beyond x = min(x) at each y
       (from outside_to_top, outside_to_bottom and the arm), both sides of x = 0.
    4) Cut the outside region from the capped revolve.
    5) Cut everything with the fan-lip cylinder (radius R, below z = 0).
    6) Cut everything with a through-all cylinder of radius Motor_back_hole_radius.
    Half-structure is mirrored about YZ.
    Merge=False -> returns a compound of separate solids.
    Merge=True  -> fuses everything into one body.
    """
    z_move = -0.5 * 1000
    height = Structure_thickness - z_move
    t = Plastic_thickness
    R = intersection_point_fan_lip
    R2 = R + t

    solids = []

    # ---- 1) Half-structure profiles --------------------------------------
    for pts in [Screw_region_from_outside_to_top,
                Screw_region_from_inside_to_top,
                Screw_region_from_outside_to_bottom,
                Screw_region_from_inside_to_bottom]:
        solids.append(extrude_wire(screw_region_wire(pts), height))

    solids.append(extrude_wire(polygon_wire(Connecting_arm), height))

    solids.append(annular_sector(Motor_back_hole_radius, Motor_back_hole_radius + t,
                                 90, 225, height))

    for c in centers[1:3]:
        solids.append(ring(c, Screw_surrounding_region_radius,
                           Screw_surrounding_region_radius - t, height))
        solids.append(ring(c, Mount_screw_radius + t, Mount_screw_radius, height))

    for zone in [Connection_zone_Q2, Connection_zone_Q3]:
        for k in range(zone.shape[2]):
            solids.append(extrude_wire(polygon_wire(zone[:, :, k]), height))

    # ---- Merge the half-structure right away, one solid at a time --------
    #      (one body -> the later cuts run once instead of once per piece)
    half_structure = solids[0]
    for i, s in enumerate(solids[1:], start=2):
        print(f"Merging half-structure solid {i} / {len(solids)}")
        half_structure = half_structure.fuse(s)
        
    half_structure = half_structure.clean()        

    half_structure = half_structure.translate(cq.Vector(0, 0, z_move))

    # ---- 2) Capped revolve: radius R2, from z = z_move up to z = t -------
    profile = cq.Wire.makePolygon([
        cq.Vector(0,  0, z_move),
        cq.Vector(R2, 0, z_move),
        cq.Vector(R2, 0, t),
        cq.Vector(0,  0, t),
        cq.Vector(0,  0, z_move),
    ])
    capped_revolve = cq.Solid.revolve(cq.Face.makeFromWires(profile), 360,
                                      cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))

    # ---- 3) Outside region (both sides, since the revolve is full 360) ---
    outline = domain_outline([Screw_region_from_outside_to_top,
                              Screw_region_from_outside_to_bottom,
                              Connecting_arm])
    left = outline[:-2]  + Plastic_thickness/2                              # (min x, y), bottom -> top
    full = np.vstack([left, (left * [-1, 1])[::-1]])   # left edge up, mirrored edge down

    z0, z1 = z_move - 1, t + 1
    domain = extrude_wire(polygon_wire(np.column_stack([full, np.full(len(full), z0)])),
                          z1 - z0)
    L = 4 * max(R2, np.abs(full).max())
    big_box = cq.Solid.makeBox(2 * L, 2 * L, z1 - z0, cq.Vector(-L, -L, z0))
    outside_region = big_box.cut(domain)

    # ---- 4) Cut outside region from the capped revolve -------------------
    capped_revolve = capped_revolve.cut(outside_region)

    # ---- 5) Cut everything with the fan-lip cylinder ---------------------
    cutter = cq.Solid.makeCylinder(R, 100 * R, cq.Vector(0, 0, -100 * R))

    # ---- 6) Motor-hole cut: cylinder of radius Motor_back_hole_radius ----
    #         through the full height (z_move - 1 to Structure_thickness + t + 1)
    zh0 = z_move - 1
    zh1 = max(Structure_thickness, t) + 1
    motor_cutter = cq.Solid.makeCylinder(Motor_back_hole_radius, zh1 - zh0,
                                         cq.Vector(0, 0, zh0))

    print("Cutting half structure")
    half_structure = half_structure.cut(cutter).cut(motor_cutter)

    print("Cutting capped revolve")
    lip = capped_revolve.cut(cutter).cut(motor_cutter)

    # ---- Mirror half-structure; revolve is already symmetric -------------
    if not Merge:
        return cq.Compound.makeCompound([half_structure,
                                         half_structure.mirror("YZ"),
                                         lip])

    print("Merging mirrored half")
    merged = half_structure.fuse(half_structure.mirror("YZ"))

    print("Merging capped revolve")
    merged = merged.fuse(lip)

    # Remove redundant edges between compatible faces
    merged = merged.clean()

    print("Number of solid bodies:", len(merged.Solids()))

    return merged
