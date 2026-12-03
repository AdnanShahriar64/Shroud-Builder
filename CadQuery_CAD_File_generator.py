# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:22:53 2026

@author: adnan.shahriar
"""

import cadquery as cq
import numpy as np
import ezdxf
import numpy as np




def Step_file_generator(curve_set,output_step = "loft_output_piecewise_merged"):

    n, m, l = curve_set.shape
    
    wires = []
    
    #for i in range(l):
    #    pts_3d = curve_set[:, :, i]
    #    wires.append(cq.Wire.makePolygon([cq.Vector(*p) for p in pts_3d]))
        
        

    for i in range(l):
        pts_3d = np.asarray(curve_set[:, :, i], dtype=float)
    
        e1 = cq.Edge.makeSpline([cq.Vector(*p) for p in pts_3d])
        e2 = cq.Edge.makeLine(cq.Vector(*pts_3d[-1]), cq.Vector(*pts_3d[0]))
    
        wire = cq.Wire.assembleEdges([e1, e2])
        wires.append(wire)    
        
    
    loft_pieces = []
    piece_kinds = []
    
    for i in range(l):
        print(f"Lofting segment {i} with {(i + 1) % l}")
    
        piece = cq.Solid.makeLoft([wires[i], wires[(i + 1) % l]], ruled=False)
        loft_pieces.append(piece)
    
        # detect what came back
        if piece.ShapeType() == "Solid":
            kind = "Solid"
        elif piece.ShapeType() == "Shell":
            kind = "Shell"
        elif piece.ShapeType() == "Face":
            kind = "Face"
        else:
            kind = piece.ShapeType()
    
        piece_kinds.append(kind)
        print(f"  -> piece type: {kind}")
    
    all_solids = all(k == "Solid" for k in piece_kinds)
    
    if all_solids:
        print("All loft pieces are solids. Starting fuse merge...")
        merged = loft_pieces[0]
    
        for i, piece in enumerate(loft_pieces[1:], start=1):
            print(f"Merging solid piece no: {i}")
            merged = merged.fuse(piece)
    
        result = merged
        print("Solid merge complete.")
    
    else:
        print("Not all loft pieces are solids.")
        print("Creating compound instead of fuse merge...")
        result = cq.Compound.makeCompound(loft_pieces)
    
    
    cq.exporters.export(result, output_step)
    print(f"Exported", output_step)
    
    
    
    
def Solid_profile_generator_shroud(curve_set,output_step = "loft_output_piecewise_merged.step", merged = 1):

    n, m, l = curve_set.shape
    
    wires = []
    
    #for i in range(l):
    #    pts_3d = curve_set[:, :, i]
    #    wires.append(cq.Wire.makePolygon([cq.Vector(*p) for p in pts_3d]))
        
        

    for i in range(l):
        pts_3d = np.asarray(curve_set[:, :, i], dtype=float)
    
        e1 = cq.Edge.makeSpline([cq.Vector(*p) for p in pts_3d])
        e2 = cq.Edge.makeLine(cq.Vector(*pts_3d[-1]), cq.Vector(*pts_3d[0]))
    
        wire = cq.Wire.assembleEdges([e1, e2])
        wires.append(wire)    
        
    
    loft_pieces = []
    piece_kinds = []
    
    for i in range(l):
        print(f"Lofting segment {i} with {(i + 1) % l}")
    
        piece = cq.Solid.makeLoft([wires[i], wires[(i + 1) % l]], ruled=False)
        loft_pieces.append(piece)
    
        # detect what came back
        if piece.ShapeType() == "Solid":
            kind = "Solid"
        elif piece.ShapeType() == "Shell":
            kind = "Shell"
        elif piece.ShapeType() == "Face":
            kind = "Face"
        else:
            kind = piece.ShapeType()
    
        piece_kinds.append(kind)
        print(f"  -> piece type: {kind}")
    
    all_solids = all(k == "Solid" for k in piece_kinds)
    
    if all_solids and merged == 1:
        print("All loft pieces are solids. Starting fuse merge...")
        merged = loft_pieces[0]
    
        for i, piece in enumerate(loft_pieces[1:], start=1):
            print(f"Merging solid piece no: {i}")
            merged = merged.fuse(piece)
    
        result = merged
        print("Solid merge complete.")
    
    else:
        print("Not all loft pieces are solids.")
        print("Creating compound instead of fuse merge...")
        result = cq.Compound.makeCompound(loft_pieces)
        
        
    return result
    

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


# def loft_between_two_restructured_sets(
#     curve_set_restructured1,
#     curve_set_restructured2,
# ):
#     """
#     Creates a solid/shell bounded by:
#       - curve_set_restructured1 closed loops
#       - curve_set_restructured2 closed loops

#     Array shape expected:
#       (n_theta, 3, n_sections)
#     """

#     c1 = np.asarray(curve_set_restructured1, dtype=float)
#     c2 = np.asarray(curve_set_restructured2, dtype=float)

#     if c1.shape != c2.shape:
#         raise ValueError("curve_set_restructured1 and curve_set_restructured2 must have same shape.")

#     n_theta, n_dim, n_sections = c1.shape

#     if n_dim != 3:
#         raise ValueError("Second dimension must be 3 for x, y, z.")

#     # ------------------------------------------------------------
#     # Build closed wires for each section
#     # ------------------------------------------------------------
#     wires1 = []
#     wires2 = []

#     for i in range(n_sections):
#         wires1.append(make_closed_spline_wire(c1[:, :, i]))
#         wires2.append(make_closed_spline_wire(c2[:, :, i]))

#     # ------------------------------------------------------------
#     # Build side faces through section direction
#     # ------------------------------------------------------------
#     faces = []

#     for i in range(n_sections - 1):
#         print(f"Lofting side section {i} -> {i+1}")

#         # surface along boundary 1
#         face1 = cq.Face.makeRuledSurface(wires1[i], wires1[i + 1])
#         faces.append(face1)

#         # surface along boundary 2
#         face2 = cq.Face.makeRuledSurface(wires2[i], wires2[i + 1])
#         faces.append(face2)

#     # ------------------------------------------------------------
#     # Cap first and last section between boundary 1 and boundary 2
#     # ------------------------------------------------------------
#     print("Creating end caps")

#     cap_start = cq.Face.makeRuledSurface(wires1[0], wires2[0])
#     cap_end = cq.Face.makeRuledSurface(wires1[-1], wires2[-1])

#     faces.append(cap_start)
#     faces.append(cap_end)

#     # ------------------------------------------------------------
#     # Make shell, then try to convert to solid
#     # ------------------------------------------------------------
#     shell = cq.Shell.makeShell(faces)

#     try:
#         result = cq.Solid.makeSolid(shell)
#         print("Shell closed successfully: Solid created.")
#     except Exception as e:
#         result = shell
#         print(f"Could not make solid. Exporting shell instead. Reason: {e}")

#     # cq.exporters.export(result, output_step)
#     # print(f"Exported: {output_step}")

#     return result

      
# Alternative


"""
Loft two point-matched skins (outer + inner shroud walls) into a single
watertight SOLID by ruling faces between consecutive section rings and
then SEWING everything into one shell before making the solid.

Key difference from the old version:
  cq.Shell.makeShell() does NOT merge coincident edges -> shell is never
  topologically closed -> makeSolid fails -> STEP contains surface bodies.
  BRepBuilderAPI_Sewing DOES merge them, which is what actually closes
  the shell.
"""

import numpy as np
import cadquery as cq

from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.ShapeFix import ShapeFix_Solid
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SHELL, TopAbs_FACE
from OCP.TopoDS import TopoDS


def make_rectangle_wire(points):

    points = np.asarray(points, dtype=float)

    MinX = np.min(points[:, 0])
    MaxX = np.max(points[:, 0])
    MinY = np.min(points[:, 1])
    MaxY = np.max(points[:, 1])

    Z = np.mean(points[:, 2])

    Corners = [
        cq.Vector(MinX, MinY, Z),
        cq.Vector(MaxX, MinY, Z),
        cq.Vector(MaxX, MaxY, Z),
        cq.Vector(MinX, MaxY, Z),
    ]

    return cq.Wire.makePolygon(Corners, close=True)


def make_closed_spline_wire(points):
    """Periodic (closed) spline wire through an (N, 3) point ring."""
    pts = [cq.Vector(*p) for p in np.asarray(points, dtype=float)]
    edge = cq.Edge.makeSpline(pts, periodic=True)
    return cq.Wire.assembleEdges([edge])


def sew_faces_to_solid(faces, tol=1e-6, verbose=True):
    """
    Sew a list of cq.Face into one closed shell, then build an
    outward-oriented cq.Solid from it.

    tol : sewing tolerance in MODEL UNITS (meters if your points are in
          meters). Must be larger than the worst gap between adjacent
          face edges, but smaller than the smallest real feature
          (e.g. well below the fillet chord length).
    """
    sewer = BRepBuilderAPI_Sewing(tol)
    for f in faces:
        sewer.Add(f.wrapped)
    sewer.Perform()

    if verbose:
        print(f"Sewing done: {sewer.NbFreeEdges()} free edges, "
              f"{sewer.NbMultipleEdges()} multiple edges")

    sewn = sewer.SewedShape()

    # Collect the shell(s) out of the sewn result
    shells = []
    exp = TopExp_Explorer(sewn, TopAbs_SHELL)
    while exp.More():
        shells.append(TopoDS.Shell_s(exp.Current()))
        exp.Next()

    if not shells:
        raise RuntimeError(
            "Sewing produced no shell - faces are too far apart for the "
            "given tolerance. Try increasing tol."
        )
    if len(shells) > 1 and verbose:
        print(f"WARNING: sewing produced {len(shells)} shells; using the "
              f"first one. Gaps likely remain (increase tol?).")

    # Shell -> Solid with automatic orientation fixing
    fixer = ShapeFix_Solid()
    solid_shape = fixer.SolidFromShell(shells[0])
    solid = cq.Solid(solid_shape)

    # Sanity check: a properly oriented closed solid has positive volume
    vol = solid.Volume()
    if vol < 0:
        solid = cq.Solid(solid.wrapped.Reversed())
        vol = solid.Volume()
    if verbose:
        print(f"Solid volume: {vol:.6e} (model units^3)")

    return solid


def loft_wires_to_faces(wires, ruled=False, tol=1e-6):
    """
    ONE loft through the whole list of closed wires -> list of cq.Face.
 
    ruled=False : smooth B-spline surface through all sections.
    ruled=True  : straight segments between sections (same look as the
                  old piecewise version, but still a single operation).
    """
    loft = BRepOffsetAPI_ThruSections(False, ruled, tol)  # isSolid=False
    # Our wires are index-matched around theta with identical start points,
    # so skip OCC's origin/orientation re-matching (prevents seam shifts).        
    loft.CheckCompatibility(True)
    
    for w in wires:
        loft.AddWire(w.wrapped)
    loft.Build()
    if not loft.IsDone():
        raise RuntimeError("ThruSections loft failed.")
 
    faces = []
    exp = TopExp_Explorer(loft.Shape(), TopAbs_FACE)
    while exp.More():
        faces.append(cq.Face(TopoDS.Face_s(exp.Current())))
        exp.Next()
    return faces
 
 
def sew_faces_to_solid(faces, tol=1e-6, verbose=True):
    """Sew cq.Faces into one closed shell, return an outward cq.Solid."""
    sewer = BRepBuilderAPI_Sewing(tol)
    for f in faces:
        sewer.Add(f.wrapped)
    sewer.Perform()
 
    if verbose:
        print(f"Sewing done: {sewer.NbFreeEdges()} free edges, "
              f"{sewer.NbMultipleEdges()} multiple edges")
 
    shells = []
    exp = TopExp_Explorer(sewer.SewedShape(), TopAbs_SHELL)
    while exp.More():
        shells.append(TopoDS.Shell_s(exp.Current()))
        exp.Next()
 
    if not shells:
        raise RuntimeError("Sewing produced no shell - increase tol.")
    if len(shells) > 1 and verbose:
        print(f"WARNING: {len(shells)} shells produced; gaps remain "
              f"(increase tol?). Using the first.")
 
    fixer = ShapeFix_Solid()
    solid = cq.Solid(fixer.SolidFromShell(shells[0]))
 
    if solid.Volume() < 0:
        solid = cq.Solid(solid.wrapped.Reversed())
    if verbose:
        print(f"Solid volume: {solid.Volume():.6e} (model units^3)")
    return solid



def loft_between_two_restructured_sets(
    curve_set_restructured1,
    curve_set_restructured2,
    extrude_distance = 0,
    complete_loft = 0,
    sew_tol=1e-6,
    output_step=None,
    unit_scale=1.0,
):
    """
    Build a watertight solid from two point-matched skins.

    Expected array shape: (n_theta, 3, n_sections)
      - axis 0: points around the fan axis (each section is a CLOSED ring)
      - axis 2: sections marching along the wall from boundary end to lip

    curve_set_restructured1 : outer skin rings
    curve_set_restructured2 : inner skin rings
    sew_tol     : sewing tolerance in model units (meters -> ~1e-6..1e-5)
    output_step : optional path; if given, exports the solid
    unit_scale  : e.g. 1000 to export mm when points are in meters
    """
    c1 = np.asarray(curve_set_restructured1, dtype=float)
    c2 = np.asarray(curve_set_restructured2, dtype=float)
    if c1.shape != c2.shape:
        raise ValueError("Both skins must have the same shape.")
    n_theta, n_dim, n_sections = c1.shape
    if n_dim != 3:
        raise ValueError("Second dimension must be 3 (x, y, z).")


     # Copies prevent modifying your original arrays
    c1 = c1.copy()
    c2 = c2.copy()

    Lip_z = np.mean(c1[:, 2, -1])

    c1[:, 2, -1] = Lip_z
    c2[:, 2, -1] = Lip_z



    # Rectangular boundary at section 0
    wires1 = [make_rectangle_wire(c1[:, :, 0])]
    wires2 = [make_rectangle_wire(c2[:, :, 0])]

    # Keep the remaining rings smooth
    for i in range(1, n_sections):
        wires1.append(make_closed_spline_wire(c1[:, :, i]))
        wires2.append(make_closed_spline_wire(c2[:, :, i]))

    faces = []

    if complete_loft == 0:
        # Connect consecutive outer and inner rings
        for i in range(n_sections - 1):
    
            Outer_faces = loft_wires_to_faces(
                [wires1[i], wires1[i + 1]],
                ruled=True,
                tol=sew_tol
            )
            faces.extend(Outer_faces)
    
            Inner_faces = loft_wires_to_faces(
                [wires2[i], wires2[i + 1]],
                ruled=True,
                tol=sew_tol
            )
            faces.extend(Inner_faces)
    else:
        
        faces = []
    
        # One smooth loft through all outer sections
        Outer_faces = loft_wires_to_faces(
            wires1,
            ruled=False,
            tol=sew_tol
        )
        faces.extend(Outer_faces)
    
        # One smooth loft through all inner sections
        Inner_faces = loft_wires_to_faces(
            wires2,
            ruled=False,
            tol=sew_tol
        )
        faces.extend(Inner_faces)        
        
        

    # Flat rectangular end face with an inner opening
    Boundary_face = cq.Face.makeFromWires(
        wires1[0],
        [wires2[0]]
    )
    faces.append(Boundary_face)

    # # Connect outer and inner skins at the fan lip
    # Lip_faces = loft_wires_to_faces(
    #     [wires1[-1], wires2[-1]],
    #     ruled=True,
    #     tol=sew_tol
    # )
    # faces.extend(Lip_faces)
    
    Lip_face = cq.Face.makeFromWires(wires1[-1], [wires2[-1]])
    faces.append(Lip_face)


    # # ---- One wire per section ring, per skin ------------------------
    # wires1 = [make_closed_spline_wire(c1[:, :, i]) for i in range(n_sections)]
    # wires2 = [make_closed_spline_wire(c2[:, :, i]) for i in range(n_sections)]

    # # ---- Ruled faces between consecutive rings on each skin ---------
    # faces = []
    # for i in range(n_sections - 1):
    #     faces.append(cq.Face.makeRuledSurface(wires1[i], wires1[i + 1]))
    #     faces.append(cq.Face.makeRuledSurface(wires2[i], wires2[i + 1]))

    # # ---- Caps: connect the two skins at both open ends --------------
    # faces.append(cq.Face.makeRuledSurface(wires1[0], wires2[0]))    # boundary edge
    # faces.append(cq.Face.makeRuledSurface(wires1[-1], wires2[-1]))  # lip edge

    # ---- Sew everything into one shell, then make the solid ---------
    solid = sew_faces_to_solid(faces, tol=sew_tol)
    
    
    if extrude_distance != 0:

        Extension = cq.Solid.extrudeLinear(
            wires1[0],                       # Outer rectangle
            [wires2[0]],                      # Inner opening
            cq.Vector(0, 0, extrude_distance)
        )

        solid = solid.fuse(Extension).clean()

        if not solid.isValid():
            raise RuntimeError("Extrusion produced invalid geometry.")    
    
    

    if output_step is not None:
        out = solid
        if unit_scale != 1.0:
            out = solid.scale(unit_scale)
        cq.exporters.export(out, output_step)
        print(f"Exported solid: {output_step}")

    return solid




def loft_between_two_restructured_sets_single(
    curve_set_restructured1,
    curve_set_restructured2,
    ruled=False,
    sew_tol=1e-5,
    output_step=None,
    unit_scale=1.0,
):
    """
    Build a watertight solid from two point-matched skins using ONE loft
    per skin (instead of piecewise ruled faces).
 
    Expected array shape: (n_theta, 3, n_sections)
      axis 0 : points around the fan axis (each section is a CLOSED ring)
      axis 2 : sections marching from the boundary end to the lip
 
    ruled=False -> smooth loft (recommended; light, clean B-rep)
    ruled=True  -> straight between sections (matches old piecewise look)
    """
    c1 = np.asarray(curve_set_restructured1, dtype=float)
    c2 = np.asarray(curve_set_restructured2, dtype=float)
    if c1.shape != c2.shape:
        raise ValueError("Both skins must have the same shape.")
    n_theta, n_dim, n_sections = c1.shape
    if n_dim != 3:
        raise ValueError("Second dimension must be 3 (x, y, z).")
 
    # One wire per section ring, per skin
    wires1 = [make_closed_spline_wire(c1[:, :, i]) for i in range(n_sections)]
    wires2 = [make_closed_spline_wire(c2[:, :, i]) for i in range(n_sections)]
 
    # ONE loft per skin through all rings
    print("Lofting outer skin (single loft)...")
    faces = loft_wires_to_faces(wires1, ruled=ruled)
    print("Lofting inner skin (single loft)...")
    faces += loft_wires_to_faces(wires2, ruled=ruled)
 
    # Caps joining the two skins at both open ends
    faces.append(cq.Face.makeRuledSurface(wires1[0], wires2[0]))    # boundary edge
    faces.append(cq.Face.makeRuledSurface(wires1[-1], wires2[-1]))  # lip edge
 
    solid = sew_faces_to_solid(faces, tol=sew_tol)
 
    if output_step is not None:
        out = solid if unit_scale == 1.0 else solid.scale(unit_scale)
        cq.exporters.export(out, output_step)
        print(f"Exported solid: {output_step}")
 
    return solid


# ============================================================    
# Structure section
# ============================================================    
    

import numpy as np
import cadquery as cq


# ============================================================
# Wire / extrusion helpers
# ============================================================

def clean_pts3d(pts, tol=1e-9):
    """
    Remove consecutive duplicate points and remove duplicate closing point.
    """
    pts = np.asarray(pts, dtype=float)

    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:
            keep.append(i)

    pts = pts[keep]

    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < tol:
        pts = pts[:-1]

    return pts


def special_region_wire_from_pts3d(pts, tol=1e-9):
    """
    Build a closed wire with special treatment:
      1) spline from 0 to (n-1)//2
      2) line from (n-1)//2 to (n-1)//2 + 1
      3) spline from (n-1)//2 + 1 to n-1
      4) line from n-1 to 0
    """
    pts = clean_pts3d(pts, tol=tol)

    npts = pts.shape[0]
    if npts < 4:
        raise ValueError(f"Need at least 4 distinct points, got {npts}")

    i_mid = (npts - 1) // 2
    i_next = i_mid + 1

    e1 = cq.Edge.makeSpline([cq.Vector(*p) for p in pts[0:i_mid + 1]])
    e2 = cq.Edge.makeLine(cq.Vector(*pts[i_mid]), cq.Vector(*pts[i_next]))
    e3 = cq.Edge.makeSpline([cq.Vector(*p) for p in pts[i_next:]])
    e4 = cq.Edge.makeLine(cq.Vector(*pts[-1]), cq.Vector(*pts[0]))

    return cq.Wire.assembleEdges([e1, e2, e3, e4])


def normal_closed_wire_from_pts3d(pts, tol=1e-9):
    """
    Build normal closed polygon wire from 3D points.
    """
    pts = clean_pts3d(pts, tol=tol)

    if len(pts) < 3:
        raise ValueError(f"Not enough distinct points to form a wire: {len(pts)}")

    pts = np.vstack([pts, pts[0]])

    return cq.Wire.makePolygon([cq.Vector(*p) for p in pts])


def extrude_profile_pts3d(pts, height, special=False):
    """
    Extrude a closed profile from 3D points.
    """
    if special:
        wire = special_region_wire_from_pts3d(pts)
    else:
        wire = normal_closed_wire_from_pts3d(pts)

    face = cq.Face.makeFromWires(wire)
    solid = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, height))

    return solid


def extrude_profile_pts2d(pts2d, height):
    """
    Extrude a closed profile from 2D points.
    """
    pts2d = np.asarray(pts2d, dtype=float)
    pts3d = np.column_stack([pts2d, np.zeros(pts2d.shape[0])])

    return extrude_profile_pts3d(pts3d, height, special=False)


def make_annular_sector(
    r_in,
    r_out,
    angle1_deg,
    angle2_deg,
    height,
    center=(0.0, 0.0)
):
    """
    Create an extruded annular sector in the XY plane.
    """
    cx, cy = center

    a1 = np.deg2rad(angle1_deg)
    a2 = np.deg2rad(angle2_deg)
    amid = 0.5 * (a1 + a2)

    p1_out = (cx + r_out * np.cos(a1), cy + r_out * np.sin(a1))
    p2_out = (cx + r_out * np.cos(a2), cy + r_out * np.sin(a2))
    pm_out = (cx + r_out * np.cos(amid), cy + r_out * np.sin(amid))

    p1_in = (cx + r_in * np.cos(a1), cy + r_in * np.sin(a1))
    p2_in = (cx + r_in * np.cos(a2), cy + r_in * np.sin(a2))
    pm_in = (cx + r_in * np.cos(amid), cy + r_in * np.sin(amid))

    outer_arc = cq.Edge.makeThreePointArc(
        cq.Vector(*p1_out, 0),
        cq.Vector(*pm_out, 0),
        cq.Vector(*p2_out, 0)
    )

    inner_arc = cq.Edge.makeThreePointArc(
        cq.Vector(*p2_in, 0),
        cq.Vector(*pm_in, 0),
        cq.Vector(*p1_in, 0)
    )

    side1 = cq.Edge.makeLine(cq.Vector(*p1_in, 0), cq.Vector(*p1_out, 0))
    side2 = cq.Edge.makeLine(cq.Vector(*p2_out, 0), cq.Vector(*p2_in, 0))

    wire = cq.Wire.assembleEdges([side1, outer_arc, side2, inner_arc])
    face = cq.Face.makeFromWires(wire)

    return cq.Solid.extrudeLinear(face, cq.Vector(0, 0, height))


def fuse_all_solids(solids):
    """
    Fuse list of solids into one body.
    """
    if len(solids) == 0:
        raise ValueError("No solids to fuse.")

    result = solids[0]

    for i, s in enumerate(solids[1:], start=1):
        print(f"Fusing solid {i + 1} / {len(solids)}")
        result = result.fuse(s)

    return result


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

    for sid in sorted(set(segment_id)):
        group = [solid for solid, this_id in zip(cut_solids, segment_id) if this_id == sid]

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
# Main STEP generator
# ============================================================

def generate_structure_solid(
    Screw_region_from_outside_to_top=None,
    Screw_region_from_inside_to_top=None,
    Screw_region_from_outside_to_bottom=None,
    Screw_region_from_inside_to_bottom=None,
    Point_truss_segments_top_half=None,
    Point_truss_segments_bottom_half=None,
    Filler_point_top=None,
    Filler_point_bottom=None,
    Connection_zone_Q2=None,
    Connection_zone_Q3=None,
    centers=None,
    Top_c_section=None,
    Bottom_c_section=None,
    Motor_back_hole_radius=None,
    Screw_surrounding_region_radius=None,
    Mount_screw_radius=None,
    Plastic_thickness=None,
    Structure_thickness=None,
    intersection_point_fan_lip=None,
    Fillet_radius=None,
    Merge=1,
):
    """
    Build the structure solid.

    Every input is optional: any part whose data is None is skipped.
    Only Structure_thickness is required (it sets the extrude height).

    What each part needs (all listed inputs must be given, otherwise it is skipped):
      - screw regions, truss segments, fillers,
        Q2/Q3 zones, C-sections           : their own point array
      - early hole cuts in truss           : centers, Screw_surrounding_region_radius
      - central annulus                    : Motor_back_hole_radius, Plastic_thickness
      - screw-surrounding rings            : centers, Screw_surrounding_region_radius, Plastic_thickness
      - mount-screw rings                  : centers, Mount_screw_radius, Plastic_thickness
      - main revolve cut                   : intersection_point_fan_lip, Fillet_radius
      - extra C-section revolve cut        : same as above + Plastic_thickness

    Merge : 1 -> fuse everything (original + mirror) into one body
            0 -> return a compound of separate solids (original + mirror)
    """

    if Structure_thickness is None:
        raise ValueError("Structure_thickness is required.")

    z_move = -0.5 * 1000

    extrude_height = Structure_thickness - z_move

    c_section_height = (Plastic_thickness if Plastic_thickness is not None else 0.0) - z_move

    have_centers = centers is not None
    have_plastic = Plastic_thickness is not None

    # ------------------------------------------------------------
    # Revolved cutters (only if fan-lip geometry is given)
    # ------------------------------------------------------------
    revolve_cutter = None
    revolve_cutter_for_c_section = None

    if intersection_point_fan_lip is not None and Fillet_radius is not None:
        R = intersection_point_fan_lip
        rf = Fillet_radius
        z_bottom = -100 * R

        pts = np.array([
            [0, 0, 0],
            [0, R - rf, 0],
            [0, R, -rf],
            [0, R, z_bottom],
            [0, 0, z_bottom],
            [0, 0, 0],   # close loop
        ], dtype=float)

        # Quarter circle from p1 to p2, center at [R-rf, -rf], midpoint at 45 degrees
        arc_mid = cq.Vector(
            0,
            (R - rf) + rf * np.sin(np.pi / 4),
            -rf + rf * np.cos(np.pi / 4)
        )

        edges = [
            cq.Edge.makeLine(cq.Vector(*pts[0, :]), cq.Vector(*pts[1, :])),
            cq.Edge.makeThreePointArc(cq.Vector(*pts[1, :]), arc_mid, cq.Vector(*pts[2, :])),
            cq.Edge.makeLine(cq.Vector(*pts[2, :]), cq.Vector(*pts[3, :])),
            cq.Edge.makeLine(cq.Vector(*pts[3, :]), cq.Vector(*pts[4, :])),
            cq.Edge.makeLine(cq.Vector(*pts[4, :]), cq.Vector(*pts[0, :])),
        ]

        face = cq.Face.makeFromWires(cq.Wire.assembleEdges(edges))
        revolve_cutter = cq.Solid.revolve(face, 360, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))

        # -----------------------------------
        if have_plastic:
            rf2 = rf + Plastic_thickness
            R2 = R + Plastic_thickness

            pts = np.array([
                [0, 0,         Plastic_thickness],
                [0, R2 - rf2,  Plastic_thickness],
                [0, R2,        -rf2],
                [0, R2,        z_bottom],
                [0, -z_bottom, -z_bottom * 2],
                [0, 0,         -z_bottom * 2],
                [0, 0,         Plastic_thickness],   # close loop
            ], dtype=float)

            arc_mid = cq.Vector(
                0,
                (R2 - rf2) + rf2 * np.sin(np.pi / 4),
                -rf2 + rf2 * np.cos(np.pi / 4)
            )

            edges = [
                cq.Edge.makeLine(cq.Vector(*pts[0, :]), cq.Vector(*pts[1, :])),
                cq.Edge.makeThreePointArc(cq.Vector(*pts[1, :]), arc_mid, cq.Vector(*pts[2, :])),
                cq.Edge.makeLine(cq.Vector(*pts[2, :]), cq.Vector(*pts[3, :])),
                cq.Edge.makeLine(cq.Vector(*pts[3, :]), cq.Vector(*pts[4, :])),
                cq.Edge.makeLine(cq.Vector(*pts[4, :]), cq.Vector(*pts[5, :])),
                cq.Edge.makeLine(cq.Vector(*pts[5, :]), cq.Vector(*pts[0, :])),
            ]

            face = cq.Face.makeFromWires(cq.Wire.assembleEdges(edges))
            revolve_cutter_for_c_section = cq.Solid.revolve(
                face, 360, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1)
            )

    # ============================================================
    # Collect solids
    # ============================================================
    solids = []
    segment_id = []

    def add_segments(arr3d, sid, is_2d=False):
        """Extrude every profile arr3d[:, :, k]; skip if arr3d is None."""
        if arr3d is None:
            return
        arr3d = np.asarray(arr3d, dtype=float)
        for k in range(arr3d.shape[2]):
            prof = arr3d[:, :, k]
            if is_2d:
                solids.append(extrude_profile_pts2d(prof, extrude_height))
            else:
                solids.append(extrude_profile_pts3d(prof, extrude_height))
            segment_id.append(sid)

    def add_profile(pts, sid, height, special=False):
        """Extrude one closed profile; skip if pts is None."""
        if pts is None:
            return
        solids.append(extrude_profile_pts3d(pts, height, special=special))
        segment_id.append(sid)

    # ------------------------------------------------------------
    # 2) + 3) Top and bottom truss segments
    # ------------------------------------------------------------
    add_segments(Point_truss_segments_top_half, 1.3)
    add_segments(Point_truss_segments_bottom_half, 2.3)

    # ============================================================
    # Cut holes early (applies to all solids collected so far)
    # ============================================================
    if have_centers and Screw_surrounding_region_radius is not None and solids:
        for idx in [1, 2]:
            cx, cy = centers[idx, 0], centers[idx, 1]

            cut_cyl = (
                cq.Workplane("XY")
                .center(float(cx), float(cy))
                .circle(Screw_surrounding_region_radius)
                .extrude(extrude_height)
            ).val()

            new_solids = []
            new_segment_id = []

            for s_id, (solid, sid) in enumerate(zip(solids, segment_id)):
                print(f"Cutting solid {s_id} for screw region {idx}")

                try:
                    cut_solid = solid.cut(cut_cyl)
                    volume = cut_solid.Volume()

                    if volume < 1e-8:
                        print(f"  Removed solid {s_id}: volume too small = {volume}")
                        continue

                    new_solids.append(cut_solid)
                    new_segment_id.append(sid)

                except Exception as e:
                    print(f"  Cut failed for solid {s_id}: {e}. Keeping original.")
                    new_solids.append(solid)
                    new_segment_id.append(sid)

            solids = new_solids
            segment_id = new_segment_id

    # ------------------------------------------------------------
    # 1) The 4 screw regions with special wire treatment
    # ------------------------------------------------------------
    add_profile(Screw_region_from_outside_to_top,    1.1, extrude_height, special=True)
    add_profile(Screw_region_from_inside_to_top,     1.1, extrude_height, special=True)
    add_profile(Screw_region_from_outside_to_bottom, 2.1, extrude_height, special=True)
    add_profile(Screw_region_from_inside_to_bottom,  2.1, extrude_height, special=True)

    # ------------------------------------------------------------
    # 4.1) Central thin annulus at origin
    # ------------------------------------------------------------
    if Motor_back_hole_radius is not None and have_plastic:
        a1 = np.deg2rad(90)
        a2 = np.deg2rad(225)

        r_in = Motor_back_hole_radius
        r_out = Motor_back_hole_radius + Plastic_thickness

        p1_out = (r_out * np.cos(a1), r_out * np.sin(a1))
        p2_out = (r_out * np.cos(a2), r_out * np.sin(a2))
        p1_in = (r_in * np.cos(a1), r_in * np.sin(a1))
        p2_in = (r_in * np.cos(a2), r_in * np.sin(a2))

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
        solids.append(cq.Solid.extrudeLinear(face, cq.Vector(0, 0, extrude_height)))
        segment_id.append(3)

    # ------------------------------------------------------------
    # 4.2) Filler regions
    # ------------------------------------------------------------
    add_profile(Filler_point_top,    1.1, extrude_height)
    add_profile(Filler_point_bottom, 2.1, extrude_height)

    # ------------------------------------------------------------
    # 5) Two screw-surrounding thin annuli at centers[1] and centers[2]
    # ------------------------------------------------------------
    if have_centers and Screw_surrounding_region_radius is not None and have_plastic:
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
            segment_id.append(1.5 if idx == 1 else 2.5)

    # ------------------------------------------------------------
    # 6) Two mount-screw thin annuli at centers[1] and centers[2]
    # ------------------------------------------------------------
    if have_centers and Mount_screw_radius is not None and have_plastic:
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
            segment_id.append(1.5 if idx == 1 else 2.5)

    # ------------------------------------------------------------
    # 7) + 8) Connection zones in Q2 and Q3 (2-D profiles)
    # ------------------------------------------------------------
    add_segments(Connection_zone_Q2, 1.5, is_2d=True)
    add_segments(Connection_zone_Q3, 2.5, is_2d=True)

    # ------------------------------------------------------------
    # Top and bottom C-sections
    # ------------------------------------------------------------
    add_profile(Top_c_section,    1.7, c_section_height)
    add_profile(Bottom_c_section, 2.7, c_section_height)

    if len(solids) == 0:
        raise ValueError("Nothing to build: all geometry inputs are None.")

    # ============================================================
    # Move solids along z
    # ============================================================
    moved_solids = [s.translate(cq.Vector(0, 0, z_move)) for s in solids]

    # ============================================================
    # Cut each moved solid with main revolve_cutter,
    # then cut only C-section solids with revolve_cutter_for_c_section
    # (skipped if the cutters were not built)
    # ============================================================
    cut_solids = []
    cut_segment_id = []

    for i, (s, sid) in enumerate(zip(moved_solids, segment_id)):
        if revolve_cutter is None:
            cut_solids.append(s)
            cut_segment_id.append(sid)
            continue

        print(f"Cutting solid {i+1} / {len(moved_solids)}")

        try:
            cut_s = s.cut(revolve_cutter)

            if sid in (1.7, 2.7) and revolve_cutter_for_c_section is not None:
                print(f"  Extra C-section cut for segment_id = {sid}")
                cut_s = cut_s.cut(revolve_cutter_for_c_section)

            if len(cut_s.Solids()) == 0:
                print(f"  Solid {i} fully removed; skipping.")
                continue

            vol = cut_s.Volume()
            if vol < 1e-10:
                print(f"  Solid {i} volume too small after cut: {vol}; skipping.")
                continue

            cut_solids.append(cut_s)
            cut_segment_id.append(sid)

        except Exception as e:
            print(f"  Cut failed for solid {i}: {e}")
            cut_solids.append(s)
            cut_segment_id.append(sid)

    if len(cut_solids) == 0:
        raise RuntimeError("All solids were removed by the cuts.")

    # ============================================================
    # Mirror and (optionally) merge
    # ============================================================
    if Merge == 1:
        # Everything in one group (set IDs to 0).
        # For per-group merging use e.g. np.floor(cut_segment_id) instead.
        merge_ids = [0 for _ in cut_segment_id]

        merged_solids, _ = merge_solids_by_segment_id(cut_solids, merge_ids)

        result = cq.Compound.makeCompound(merged_solids)
        mirrored = result.mirror("YZ")
        result = cq.Compound.makeCompound([result, mirrored])

        all_solids = result.Solids()
        if len(all_solids) == 0:
            raise RuntimeError("No solids found to merge.")

        merged = all_solids[0]
        for i, solid in enumerate(all_solids[1:], start=1):
            print(f"Merging solid {i+1} / {len(all_solids)}")
            merged = merged.fuse(solid)

        result = merged

    else:
        result = cq.Compound.makeCompound(cut_solids)
        mirror_unmerged = result.mirror("YZ")
        result = cq.Compound.makeCompound([result, mirror_unmerged])

    return result
    





# =====================================================================
# Self-test with synthetic data shaped exactly like the real arrays:
# a flared trumpet wall (outer skin) offset inward (inner skin).
# =====================================================================
if __name__ == "__main__":
    n_theta, n_sections = 60, 40
    t = 0.0025                                    # wall thickness [m]
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    s = np.linspace(0, 1, n_sections)             # 0 = boundary end, 1 = lip

    # outer skin: radius shrinks from 0.30 to 0.17, z rises 0 -> 0.06
    R = 0.30 - 0.13 * (3 * s**2 - 2 * s**3)
    Z = 0.06 * s

    c1 = np.zeros((n_theta, 3, n_sections))
    c2 = np.zeros((n_theta, 3, n_sections))
    for i in range(n_sections):
        c1[:, 0, i] = R[i] * np.cos(theta)
        c1[:, 1, i] = R[i] * np.sin(theta)
        c1[:, 2, i] = Z[i]
        c2[:, 0, i] = (R[i] - t) * np.cos(theta)
        c2[:, 1, i] = (R[i] - t) * np.sin(theta)
        c2[:, 2, i] = Z[i]

    solid = loft_between_two_restructured_sets(
        c1, c2, sew_tol=1e-6, output_step="test_solid.step", unit_scale=1000
    )
    print("isValid:", solid.isValid())
    print("ShapeType:", solid.ShapeType())





import cadquery as cq
import trimesh


def Mesh_to_CAD(Mesh):

    # Include every disconnected component
    Components = Mesh.split(only_watertight=False)
    Solids = []

    for Component in Components:

        if not Component.is_volume:
            raise ValueError(
                "Each STL component must be closed with correctly oriented faces."
            )

        Faces = []

        # Convert each mesh triangle into a CAD face
        for Triangle in Component.triangles:

            Points = []

            for Point in Triangle:
                Points.append(
                    cq.Vector(
                        float(Point[0]),
                        float(Point[1]),
                        float(Point[2])
                    )
                )

            Wire = cq.Wire.makePolygon(Points, close=True)
            Face = cq.Face.makeFromWires(Wire)
            Faces.append(Face)

        Shell = cq.Shell.makeShell(Faces)
        Solid = cq.Solid.makeSolid(Shell)

        if not Solid.isValid():
            raise ValueError("Mesh conversion produced an invalid CAD solid.")

        Solids.append(Solid)

    if len(Solids) == 0:
        raise ValueError("The mesh contains no components.")

    # Group bodies without merging them
    return cq.Compound.makeCompound(Solids)
