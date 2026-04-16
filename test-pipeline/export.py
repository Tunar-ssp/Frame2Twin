import open3d as o3d
import logging
import os
import numpy as np

logger = logging.getLogger("3D-Recon")

def export_point_cloud(pcd, path):
    """Save point cloud as PLY."""
    if pcd.is_empty():
        logger.warning("Attempted to export empty point cloud.")
        return False
    o3d.io.write_point_cloud(path, pcd)
    logger.info(f"Point cloud saved: {path}")
    return True

def export_mesh(mesh, path):
    """
    Save mesh as PLY or GLB.
    To save as GLB, we use trimesh as a bridge for better compatibility.
    """
    if len(mesh.triangles) == 0:
        logger.warning("Attempted to export empty mesh.")
        return False

    # Standard PLY export
    if path.lower().endswith(".ply"):
        o3d.io.write_triangle_mesh(path, mesh)
        logger.info(f"Mesh PLY saved: {path}")
        return True

    # GLB export via trimesh
    if path.lower().endswith(".glb"):
        try:
            import trimesh
            
            # Convert Open3D mesh to Trimesh
            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.triangles)
            colors = None
            if mesh.has_vertex_colors():
                colors = np.asarray(mesh.vertex_colors)
                if colors.max() <= 1.0:
                    colors = (colors * 255).astype(np.uint8)
            
            tmesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)
            tmesh.export(path, file_type="glb")
            logger.info(f"Mesh GLB saved: {path}")
            return True
        except ImportError:
            logger.error("trimesh not installed. Cannot export GLB. Saving PLY instead.")
            ply_path = path.replace(".glb", ".ply")
            o3d.io.write_triangle_mesh(ply_path, mesh)
            return False
        except Exception as e:
            logger.error(f"GLB export failed: {e}")
            return False

    return False
