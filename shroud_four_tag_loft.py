"""Four open wires per ring; loft along the wall, then sew one solid.

Replace the uploaded helper block with this module (or import its main function).
Pass Tag=Tag from the theta-generation loop. Stations must be in cyclic order,
with each tag occupying one contiguous sector, including tag 0 across the seam.
All geometry and extrude_distance use input units. unit_scale affects export only.
Section 0 is rectangular and the final section is the planar, curved lip.
"""
import numpy as np
import cadquery as cq
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
from OCP.TopoDS import TopoDS
from OCP.ShapeFix import ShapeFix_Solid
from OCP.Approx import Approx_IsoParametric


def get_tag_indices(Tag, n_theta):
    """Include the next sector's first station as a shared endpoint."""
    tags = np.asarray(Tag).reshape(-1)
    if len(tags) != n_theta or set(tags.tolist()) != {0, 1, 2, 3}:
        raise ValueError('Tag must contain one value per station and tags 0, 1, 2, 3.')
    groups = {}
    starts = {}
    for tag in range(4):
        start_candidates = []
        for k in range(n_theta):
            if tags[k] == tag and tags[(k - 1) % n_theta] != tag:
                start_candidates.append(k)
        if len(start_candidates) != 1:
            raise ValueError(f'Tag {tag} must occupy one contiguous cyclic sector.')
        start = start_candidates[0]
        starts[tag] = start
        indices = []
        k = start
        while tags[k] == tag:
            indices.append(k)
            k = (k + 1) % n_theta
        indices.append(k)
        groups[tag] = indices
    return groups, starts


def rectangle_corners(points, starts):
    """Match shared corner stations to an axis-aligned bounding rectangle."""
    xmin, ymin = np.min(points[:, :2], axis=0)
    xmax, ymax = np.max(points[:, :2], axis=0)
    z = float(np.mean(points[:, 2]))
    corners = np.array([[xmin, ymin, z], [xmax, ymin, z],
                        [xmax, ymax, z], [xmin, ymax, z]])
    result = {}
    used = []
    for index in starts.values():
        distances = np.linalg.norm(corners[:, :2] - points[index, :2], axis=1)
        corner = int(np.argmin(distances))
        result[index] = corners[corner]
        used.append(corner)
    if len(set(used)) != 4:
        raise ValueError('Tag transitions must coincide with the four rectangle corners.')
    return result


def make_open_wire(points, straight=False):
    vectors = [cq.Vector(*map(float, p)) for p in points]
    if straight or len(vectors) == 2:
        edge = cq.Edge.makeLine(vectors[0], vectors[-1])
    else:
        edge = cq.Edge.makeSpline(vectors, periodic=False)
    return cq.Wire.assembleEdges([edge])


def loft_wires_to_faces(wires, ruled=False, tol=1e-6):
    loft = BRepOffsetAPI_ThruSections(False, ruled, tol)
    # Every open wire has one edge, directed from the same tag start to end.
    loft.CheckCompatibility(False)
    # Uniform section parameterization helps adjacent patches share boundaries.
    loft.SetParType(Approx_IsoParametric)
    for wire in wires:
        loft.AddWire(wire.wrapped)
    loft.Build()
    if not loft.IsDone():
        raise RuntimeError('Open-wire loft failed.')
    faces = []
    explorer = TopExp_Explorer(loft.Shape(), TopAbs_FACE)
    while explorer.More():
        faces.append(cq.Face(TopoDS.Face_s(explorer.Current())))
        explorer.Next()
    if not faces:
        raise RuntimeError('Loft produced no faces.')
    return faces


def sew_faces_to_solid(faces, tol=1e-6, verbose=True):
    sewer = BRepBuilderAPI_Sewing(tol)
    for face in faces:
        sewer.Add(face.wrapped)
    sewer.Perform()
    free = sewer.NbFreeEdges()
    multiple = sewer.NbMultipleEdges()
    if verbose:
        print(f'Sewing: {free} free edges, {multiple} multiple edges')
    if free or multiple:
        raise RuntimeError('Patches did not sew into a closed manifold shell.')
    shells = []
    explorer = TopExp_Explorer(sewer.SewedShape(), TopAbs_SHELL)
    while explorer.More():
        shells.append(TopoDS.Shell_s(explorer.Current()))
        explorer.Next()
    if len(shells) != 1:
        raise RuntimeError(f'Expected one shell, found {len(shells)}.')
    solid = cq.Solid(ShapeFix_Solid().SolidFromShell(shells[0]))
    if solid.Volume() < 0:
        solid = cq.Solid(solid.wrapped.Reversed())
    if not solid.isValid() or solid.Volume() <= 0:
        raise RuntimeError('Sewn solid is invalid or has no positive volume.')
    if verbose:
        print(f'Solid volume: {solid.Volume():.6e}')
    return solid


def join_ring(wires_by_tag, section):
    edges = []
    # Perimeter order for the user's tag convention.
    for tag in [1, 2, 3, 0]:
        edges.extend(wires_by_tag[tag][section].Edges())
    return cq.Wire.assembleEdges(edges)


def loft_between_two_restructured_sets_working(
    curve_set_restructured1,
    curve_set_restructured2,
    extrude_distance=0,
    complete_loft=0,
    sew_tol=1e-6,
    output_step=None,
    unit_scale=1.0,
    Tag=None,
):
    """
    Four open wires per section.

    Outer and inner boundary corners retain their original XYZ positions.
    They do not need to share a plane.

    Extrusion follows the outer boundary's fitted plane normal.
    Negative distance extends away from the lip.

    Assumes tag transitions identify the desired rectangular corners.
    The lip remains planar in XY, as in the original code.
    """

    c1 = np.array(curve_set_restructured1, dtype=float, copy=True)
    c2 = np.array(curve_set_restructured2, dtype=float, copy=True)

    if c1.shape != c2.shape or c1.ndim != 3 or c1.shape[1] != 3:
        raise ValueError(
            "Both skins must have shape (n_theta, 3, n_sections)."
        )

    n_theta, _, n_sections = c1.shape

    if n_sections < 2:
        raise ValueError("At least two sections are required.")

    if not np.isfinite(c1).all() or not np.isfinite(c2).all():
        raise ValueError("Coordinates must be finite.")

    if Tag is None:
        raise ValueError("Pass Tag=Tag from your theta-generation loop.")

    groups, starts = get_tag_indices(Tag, n_theta)

    # Preserve actual boundary corner coordinates.
    # Do not flatten either boundary or force them onto a common plane.
    outer_corners = {}
    inner_corners = {}

    for Index in starts.values():
        outer_corners[Index] = c1[Index, :, 0].copy()
        inner_corners[Index] = c2[Index, :, 0].copy()

    # Keep the curved lip planar.
    Lip_z = float(np.mean(c1[:, 2, -1]))

    c1[:, 2, -1] = Lip_z
    c2[:, 2, -1] = Lip_z

    # Determine extrusion direction from the OUTER boundary only.
    Extrusion_vector = None

    if extrude_distance != 0:

        Outer_points = np.array(list(outer_corners.values()))
        Plane_origin = np.mean(Outer_points, axis=0)

        _, Singular_values, Directions = np.linalg.svd(
            Outer_points - Plane_origin,
            full_matrices=False
        )

        if Singular_values[1] <= sew_tol:
            raise ValueError(
                "Outer boundary corners do not define a plane."
            )

        Plane_normal = Directions[-1].copy()

        # Orient toward the lip.
        Toward_lip = np.mean(c1[:, :, -1], axis=0) - Plane_origin

        if np.dot(Plane_normal, Toward_lip) < 0:
            Plane_normal = -Plane_normal

        Movement = Plane_normal * extrude_distance

        Extrusion_vector = cq.Vector(
            float(Movement[0]),
            float(Movement[1]),
            float(Movement[2])
        )

    # Create four open wires per section, for each skin.
    outer_wires = {}
    inner_wires = {}

    for tag in range(4):

        indices = groups[tag]

        outer_wires[tag] = []
        inner_wires[tag] = []

        for section in range(n_sections):

            if section == 0:

                # Straight sides between actual boundary corners.
                outer_points = [
                    outer_corners[indices[0]],
                    outer_corners[indices[-1]]
                ]

                inner_points = [
                    inner_corners[indices[0]],
                    inner_corners[indices[-1]]
                ]

            else:
                outer_points = c1[indices, :, section]
                inner_points = c2[indices, :, section]

            outer_wires[tag].append(
                make_open_wire(
                    outer_points,
                    straight=(section == 0)
                )
            )

            inner_wires[tag].append(
                make_open_wire(
                    inner_points,
                    straight=(section == 0)
                )
            )

    # Loft the main shroud surfaces.
    faces = []

    for tag in range(4):

        for wires in [outer_wires[tag], inner_wires[tag]]:

            if complete_loft == 0:

                for section in range(n_sections - 1):

                    faces.extend(
                        loft_wires_to_faces(
                            [wires[section], wires[section + 1]],
                            ruled=True,
                            tol=sew_tol
                        )
                    )

            else:

                faces.extend(
                    loft_wires_to_faces(
                        wires,
                        ruled=False,
                        tol=sew_tol
                    )
                )

    # Build extension walls and connect outer/inner end boundaries.
    # No common boundary plane is required.
    for tag in range(4):

        Outer_start = outer_wires[tag][0]
        Inner_start = inner_wires[tag][0]

        if extrude_distance != 0:

            Outer_end = Outer_start.translate(Extrusion_vector)
            Inner_end = Inner_start.translate(Extrusion_vector)

            faces.extend(
                loft_wires_to_faces(
                    [Outer_start, Outer_end],
                    ruled=True,
                    tol=sew_tol
                )
            )

            faces.extend(
                loft_wires_to_faces(
                    [Inner_start, Inner_end],
                    ruled=True,
                    tol=sew_tol
                )
            )

        else:
            Outer_end = Outer_start
            Inner_end = Inner_start

        # End closure: four connecting surfaces instead of one planar cap.
        faces.extend(
            loft_wires_to_faces(
                [Outer_end, Inner_end],
                ruled=True,
                tol=sew_tol
            )
        )

    # Planar curved lip cap.
    outer_lip = join_ring(outer_wires, -1)
    inner_lip = join_ring(inner_wires, -1)

    faces.append(
        cq.Face.makeFromWires(
            outer_lip,
            [inner_lip]
        )
    )

    # Sew the complete shroud and extension into one solid.
    solid = sew_faces_to_solid(faces, tol=sew_tol)

    if output_step is not None:

        out = solid

        if unit_scale != 1.0:
            out = solid.scale(unit_scale)

        cq.exporters.export(out, output_step)
        print(f"Exported solid: {output_step}")

    return solid


def loft_between_two_restructured_sets(
    curve_set_restructured1,
    curve_set_restructured2,
    complete_loft=0,
    sew_tol=1e-6,
    output_step=None,
    unit_scale=1.0,
    Tag=None,
):
    """
    Loft four quadrants and sew them into one solid.

    complete_loft=0: piecewise ruled lofts.
    complete_loft=1: one smooth loft per quadrant per skin.

    Boundary corners retain their original XYZ coordinates.
    Outer and inner boundaries do not need to share a plane.
    The curved lip is kept planar in XY.
    """

    c1 = np.array(curve_set_restructured1, dtype=float, copy=True)
    c2 = np.array(curve_set_restructured2, dtype=float, copy=True)

    if c1.shape != c2.shape or c1.ndim != 3 or c1.shape[1] != 3:
        raise ValueError(
            "Both skins must have shape (n_theta, 3, n_sections)."
        )

    n_theta, _, n_sections = c1.shape

    if n_sections < 2:
        raise ValueError("At least two sections are required.")

    if not np.isfinite(c1).all() or not np.isfinite(c2).all():
        raise ValueError("Coordinates must be finite.")

    if Tag is None:
        raise ValueError("Pass Tag=Tag from your theta-generation loop.")

    groups, _ = get_tag_indices(Tag, n_theta)

    # Keep both lip rings on the same horizontal plane.
    Lip_z = float(np.mean(c1[:, 2, -1]))
    c1[:, 2, -1] = Lip_z
    c2[:, 2, -1] = Lip_z

    outer_wires = {}
    inner_wires = {}

    # Create four open wires for each section.
    for tag in range(4):

        indices = groups[tag]

        outer_wires[tag] = []
        inner_wires[tag] = []

        for section in range(n_sections):

            if section == 0:
                # Straight boundary sides between shared corners.
                First = indices[0]
                Last = indices[-1]

                outer_points = [
                    c1[First, :, 0],
                    c1[Last, :, 0],
                ]

                inner_points = [
                    c2[First, :, 0],
                    c2[Last, :, 0],
                ]

            else:
                outer_points = c1[indices, :, section]
                inner_points = c2[indices, :, section]

            outer_wires[tag].append(
                make_open_wire(outer_points, straight=(section == 0))
            )

            inner_wires[tag].append(
                make_open_wire(inner_points, straight=(section == 0))
            )

    faces = []

    # Loft the outer and inner surfaces of each quadrant.
    for tag in range(4):

        for wires in [outer_wires[tag], inner_wires[tag]]:

            if complete_loft == 0:

                for section in range(n_sections - 1):
                    faces.extend(
                        loft_wires_to_faces(
                            [wires[section], wires[section + 1]],
                            ruled=True,
                            tol=sew_tol,
                        )
                    )

            else:
                faces.extend(
                    loft_wires_to_faces(
                        wires,
                        ruled=False,
                        tol=sew_tol,
                    )
                )

        # Close the boundary end of this quadrant.
        faces.extend(
            loft_wires_to_faces(
                [outer_wires[tag][0], inner_wires[tag][0]],
                ruled=True,
                tol=sew_tol,
            )
        )

    # Close the lip with a planar face containing an inner opening.
    outer_lip = join_ring(outer_wires, -1)
    inner_lip = join_ring(inner_wires, -1)

    faces.append(
        cq.Face.makeFromWires(outer_lip, [inner_lip])
    )

    # Join all quadrant surfaces into one solid.
    solid = sew_faces_to_solid(faces, tol=sew_tol).clean()

    if output_step is not None:
        out = solid

        if unit_scale != 1.0:
            out = solid.scale(unit_scale)

        cq.exporters.export(out, output_step)
        print(f"Exported solid: {output_step}")

    return solid