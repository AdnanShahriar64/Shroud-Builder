import numpy as np
import trimesh
import matplotlib.pyplot as plt








def Plotter(Vertices_from_STL, Fan_blade_max_radius,
        Fan_depth_from_lesding_edge_upto_sling_ring_included,
        Fan_depth_from_sling_ring_to_trailing_edge,
        Fan_depth,
        Sling_ring_radius,
        Sling_ring_length,
        vertices,
        mesh):


    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        Vertices_from_STL[:, 0],
        Vertices_from_STL[:, 1],
        Vertices_from_STL[:, 2],
        s=1,
        color="gray",
        alpha=0.25
    )

    # Reference positions along Z
    Leading_edge_z = np.min(Vertices_from_STL[:, 2])
    Trailing_edge_z = np.max(Vertices_from_STL[:, 2])

    Ring_start_z = 0
    Ring_end_z = Sling_ring_length

    # Helper: draw and label a dimension parallel to Z
    def Plot_z_dimension(x, y, z_start, z_end, label, value, color):

        ax.plot(
            [x, x],
            [y, y],
            [z_start, z_end],
            color=color,
            marker="|",
            markersize=12,
            linewidth=2
        )

        ax.text(
            x, y, (z_start + z_end) / 2,
            f"  {label}: {value:.4g}",
            color=color
        )

    # Put depth dimensions beside the fan
    Offset = 1.25 * Sling_ring_radius

    Plot_z_dimension(
        Offset, 0,
        Leading_edge_z, Trailing_edge_z,
        "Total depth", Fan_depth, "black"
    )

    Plot_z_dimension(
        0, Offset,
        Leading_edge_z, Ring_end_z,
        "Leading edge through ring",
        Fan_depth_from_lesding_edge_upto_sling_ring_included,
        "blue"
    )

    # Assumes this depth is measured from the END of the ring
    Plot_z_dimension(
        -Offset, 0,
        Ring_end_z, Trailing_edge_z,
        "Ring to trailing edge",
        Fan_depth_from_sling_ring_to_trailing_edge,
        "green"
    )

    Plot_z_dimension(
        0, -Offset,
        Ring_start_z, Ring_end_z,
        "Ring length", Sling_ring_length, "red"
    )

    # Sling ring radius: along X, in the ring's middle XY plane
    Ring_middle_z = (Ring_start_z + Ring_end_z) / 2

    ax.plot(
        [0, Sling_ring_radius],
        [0, 0],
        [Ring_middle_z, Ring_middle_z],
        color="red",
        marker="o",
        linewidth=2
    )

    ax.text(
        Sling_ring_radius / 2, 0, Ring_middle_z,
        f"  Ring radius: {Sling_ring_radius:.4g}",
        color="red"
    )

    # Blade radius: along Y, in an XY reference plane
    Blade_reference_z = Leading_edge_z

    ax.plot(
        [0, 0],
        [0, Fan_blade_max_radius],
        [Blade_reference_z, Blade_reference_z],
        color="purple",
        marker="o",
        linewidth=2
    )

    ax.text(
        0, Fan_blade_max_radius / 2, Blade_reference_z,
        f"  Blade radius: {Fan_blade_max_radius:.4g}",
        color="purple"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Fan dimensions")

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






def Fan_STL_Processor(File_name, Radius_tolerance = 0.1, Plot=1):

    mesh = trimesh.load_mesh(File_name)

    if not mesh.is_volume:
        raise ValueError(
            "STL must be watertight with consistently oriented faces."
        )

    # Move volume centroid to the origin
    centroid = mesh.center_mass.copy()
    mesh.apply_translation(-centroid)

    # Sort vertices by Z coordinate
    Vertices = mesh.vertices
    VerticesSorted = Vertices[np.argsort(Vertices[:, 2])]

    # Calculate distance from the Z-axis
    Radius = np.zeros(len(VerticesSorted))

    for i in range(len(VerticesSorted)):
        x = VerticesSorted[i, 0]
        y = VerticesSorted[i, 1]

        Radius[i] = np.sqrt(x**2 + y**2)

    Fan_max_radius = max(Radius)

    # Find points close to the maximum radius
    Get_z_cut = []

    for i in range(len(Radius)):
        if abs(Radius[i] - Fan_max_radius) < Radius_tolerance:
            Get_z_cut.append(i)

    if len(Get_z_cut) == 0:
        raise ValueError("No points matched. Check Radius_tolerance.")

    First_cut = min(Get_z_cut)
    Last_cut = max(Get_z_cut)

    # Find radii outside the selected interval
    Remaining_radius = []

    for i in range(len(Radius)):
        if i < First_cut or i > Last_cut:
            Remaining_radius.append(Radius[i])

    if len(Remaining_radius) == 0:
        raise ValueError(
            "No points remain outside the selected interval. "
            "Check the tolerance and ring location."
        )

    Fan_blade_max_radius = max(Remaining_radius)
    Sling_ring_radius = Fan_max_radius

    Ring_start_z = VerticesSorted[First_cut, 2]
    Ring_end_z = VerticesSorted[Last_cut, 2]

    Sling_ring_length = Ring_end_z - Ring_start_z
    
    
    Fan_depth = np.abs(VerticesSorted[0, 2]-VerticesSorted[-1, 2])

    
    # Move the beginning of the ring to Z = 0
    mesh.apply_translation([0, 0, -np.max([Ring_start_z, Ring_end_z])])
    
    vertices = mesh.vertices
    
    Fan_depth_from_lesding_edge_upto_sling_ring_included = abs(min(vertices[:,2]))
    
    Fan_depth_from_sling_ring_to_trailing_edge = abs(max(vertices[:,2]))
    
    print("--------------------Fan STL file output---------------------")
    print("Units should be in mm")
    print("------------------------------------------------------------")
    print("Fan blade maximum radius:", Fan_blade_max_radius)
    print("Fan depth from leading edge through sling ring:",
          Fan_depth_from_lesding_edge_upto_sling_ring_included)
    print("Fan depth from sling ring to trailing edge:",
          Fan_depth_from_sling_ring_to_trailing_edge)
    print("Fan total depth:", Fan_depth)
    print("Sling ring radius:", Sling_ring_radius)
    print("Sling ring length:", Sling_ring_length)
    print("------------------------------------------------------------")


    
    
    if Plot == 1:
        Plotter(mesh.vertices.copy(), Fan_blade_max_radius,
            Fan_depth_from_lesding_edge_upto_sling_ring_included,
            Fan_depth_from_sling_ring_to_trailing_edge,
            Fan_depth,
            Sling_ring_radius,
            Sling_ring_length,
            vertices,
            mesh)
    

    return (
        Fan_blade_max_radius,
        Fan_depth_from_lesding_edge_upto_sling_ring_included,
        Fan_depth_from_sling_ring_to_trailing_edge,
        Fan_depth,
        Sling_ring_radius,
        Sling_ring_length,
        vertices,
        mesh
    )


def main():

    Name = "Fan_reconfigured.STL"

    # Example only: choose based on the STL's coordinate units
    Radius_tolerance = 0.1

    (
        Fan_blade_max_radius,
        Fan_depth_from_lesding_edge_upto_sling_ring_included,
        Fan_depth_from_sling_ring_to_trailing_edge,
        Fan_depth,
        Sling_ring_radius,
        Sling_ring_length,
        vertices,
        mesh
    ) = Fan_STL_Processor(Name, Radius_tolerance)
    

    # mesh.export("Fan_repositioned.stl")


if __name__ == "__main__":
    main()