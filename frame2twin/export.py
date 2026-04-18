"""
3D Model Export — PLY, GLB, and other formats.

Uses Open3D for PLY and optionally Trimesh for GLB.
"""

import os
import numpy as np
import open3d as o3d

from .logger import log


def export_point_cloud(pcd, path):
    """Save point cloud as PLY."""
    if pcd.is_empty():
        log.warning("[Export] Attempted to export empty point cloud.")
        return False

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    o3d.io.write_point_cloud(path, pcd)
    file_size = os.path.getsize(path) / (1024 * 1024)
    log.info(f"[Export] Point cloud saved: {path} ({file_size:.1f} MB, {len(pcd.points):,} points)")
    return True


def export_mesh(mesh, path):
    """
    Save mesh as PLY or GLB.
    Falls back to PLY if GLB export fails.
    """
    if len(mesh.triangles) == 0:
        log.warning("[Export] Attempted to export empty mesh.")
        return False

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Standard PLY export
    if path.lower().endswith(".ply"):
        o3d.io.write_triangle_mesh(path, mesh)
        file_size = os.path.getsize(path) / (1024 * 1024)
        log.info(f"[Export] Mesh PLY saved: {path} ({file_size:.1f} MB)")
        return True

    # GLB export via trimesh
    if path.lower().endswith(".glb"):
        try:
            import trimesh

            vertices = np.asarray(mesh.vertices)
            faces = np.asarray(mesh.triangles)
            colors = None
            if mesh.has_vertex_colors():
                colors = np.asarray(mesh.vertex_colors)
                if colors.max() <= 1.0:
                    colors = (colors * 255).astype(np.uint8)

            tmesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)
            tmesh.export(path, file_type="glb")
            file_size = os.path.getsize(path) / (1024 * 1024)
            log.info(f"[Export] Mesh GLB saved: {path} ({file_size:.1f} MB)")
            return True
        except ImportError:
            log.warning("[Export] trimesh not installed. Cannot export GLB. Saving PLY instead.")
            ply_path = path.replace(".glb", ".ply")
            o3d.io.write_triangle_mesh(ply_path, mesh)
            return False
        except Exception as e:
            log.error(f"[Export] GLB export failed: {e}")
            return False

    log.error(f"[Export] Unsupported format: {path}")
    return False
