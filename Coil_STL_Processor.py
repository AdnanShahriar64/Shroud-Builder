# -*- coding: utf-8 -*-
"""
Created on Mon Sep 21 11:47:01 2026

@author: adnan.shahriar
"""
import numpy as np
import trimesh
import matplotlib.pyplot as plt


def Coil_STL_Processor(File_name,shroud_lip_distance_from_coil_plate,Plot=1):

    # File_name = "Outdoor_Coil.STL"

    mesh = trimesh.load_mesh(File_name)
    
    Vertices = mesh.vertices
    
    MinZ = np.min(Vertices[:, 2])
    MaxZ = np.max(Vertices[:, 2])
    
    Tolerance = 1e-6
    MaxZ_indices = np.where(
            np.abs(Vertices[:, 2] - MaxZ) <= Tolerance
    )[0]       
    
    
    MinY = np.min(Vertices[:, 1])
    MaxY = np.max(Vertices[:, 1])
    Y_t = (MinY + MaxY) / 2
        
     
            
    X_selected = Vertices[MaxZ_indices,0]
    
    MinX = np.min(X_selected)
    MaxX = np.max(X_selected)    
    X_t = (MinX+MaxX)/2
    
    coil_length = MaxX - MinX
    coil_height = MaxY - MinY
    
    
    
    # Move volume centroid to the origin
    mesh.apply_translation(-np.array([X_t,Y_t,MaxZ + shroud_lip_distance_from_coil_plate]))       
    Vertices = mesh.vertices.copy()
   
    coil_outdoor_z_location = min(Vertices[:,2])
    
    Vertices_from_STL = Vertices
    
    
    if Plot == 1:

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(
            Vertices[:, 0],
            Vertices[:, 1],
            Vertices[:, 2],
            s=1,
            color="gray",
            alpha=0.3
        )
        
             
        
        
        # Bounds after translation
        MinX = -X_t
        MaxX = X_t
        MinY = np.min(Vertices[:, 1])
        MaxY = np.max(Vertices[:, 1])
        MinZ = np.min(Vertices[:, 2])

        Gap = 0.1 * max(coil_length, coil_height)

        # Coil length: line parallel to X
        ax.plot(
            [MinX, MaxX],
            [MinY - Gap, MinY - Gap],
            [MinZ, MinZ],
            color="blue", marker="o", linewidth=2
        )

        ax.text(
            (MinX + MaxX) / 2, MinY - Gap, MinZ,
            f"  Coil length = {coil_length:.4g}",
            color="blue"
        )

        # Coil height: line parallel to Y
        ax.plot(
            [MaxX + Gap, MaxX + Gap],
            [MinY, MaxY],
            [MinZ, MinZ],
            color="green", marker="o", linewidth=2
        )

        ax.text(
            MaxX + Gap, (MinY + MaxY) / 2, MinZ,
            f"  Coil height = {coil_height:.4g}",
            color="green"
        )

        # Outdoor Z location: measured from Z = 0
        ax.plot(
            [MinX - Gap, MinX - Gap],
            [MaxY + Gap, MaxY + Gap],
            [0, coil_outdoor_z_location],
            color="red", marker="o", linewidth=2
        )

        ax.text(
            MinX - Gap, MaxY + Gap,
            coil_outdoor_z_location / 2,
            f"  Outdoor Z = {coil_outdoor_z_location:.4g}",
            color="red"
        )

        ax.text(
            MinX - Gap, MaxY + Gap, 0,
            "  Z = 0",
            color="red"
        )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Coil dimensions")

        # Preserve proportions, including dimension lines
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
        
        
    
    
    print("--------------------Coil STL file output---------------------")
    print("Units should be in mm")
    print("------------------------------------------------------------")
    print("Coil length:", coil_length)
    print("Coil height:", coil_height)
    print("Coil outdoor z location:", coil_outdoor_z_location)
    print("------------------------------------------------------------")   
    
    
    return (
        coil_length,
        coil_height,
        coil_outdoor_z_location,
        Vertices,
        mesh
    )



def main():

    Coil_Name = "Outdoor_Coil.STL"

    # Set your desired distance, in the same units as the STL
    shroud_lip_distance_from_coil_plate = 0.0

    (
        coil_length,
        coil_height,
        coil_outdoor_z_location,
        coil_vertices,
        coil_mesh
    ) = Coil_STL_Processor(
        Coil_Name,
        shroud_lip_distance_from_coil_plate,
        Plot=1
    )

    return  coil_length, coil_height, coil_outdoor_z_location, coil_vertices, coil_mesh

if __name__ == "__main__":
    coil_length, coil_height, coil_outdoor_z_location, coil_vertices, coil_mesh = main()
